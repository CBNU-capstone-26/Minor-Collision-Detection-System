"""분석 요청, 태스크 상태, 이벤트와 클립 조회 라우터입니다."""
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db_connection import get_db
from app import db_models, api_schemas
from app.auth_guard import get_current_user, get_media_user
from app.settings import settings
from app.routers.videos import to_event_out, _get_owned_video, raw_clip_path

router = APIRouter(prefix="/api", tags=["analysis"])


# 대기 중이거나 진행 중으로 보는 상태
ACTIVE_STATUSES = ("PENDING", "PROCESSING")

# 분석 대기열(Redis)에 접속되지 않을 때 화면에 보여 줄 문구
QUEUE_DOWN_MSG = "분석 대기열에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요."


def _queue_reachable(timeout_sec: float = 2.0) -> bool:
    """분석 대기열(Redis)에 timeout_sec 안에 접속되는지 돌려줍니다."""
    import redis
    try:
        client = redis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=timeout_sec,
                                      socket_timeout=timeout_sec)
        try:
            return bool(client.ping())
        finally:
            client.close()
    except Exception:  # noqa: BLE001
        return False


def _get_owned_task(task_id: int, db: Session, user: db_models.User):
    """다른 사용자의 작업은 조회하거나 취소할 수 없습니다(없는 것처럼 404)."""
    task = db.get(db_models.AnalysisTask, task_id)
    if task is None or task.video is None or task.video.user_id != user.id:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    return task


def _active_task_for_video(video_id: int, db: Session):
    return (db.query(db_models.AnalysisTask)
            .filter(db_models.AnalysisTask.video_id == video_id,
                    db_models.AnalysisTask.status.in_(ACTIVE_STATUSES))
            .order_by(db_models.AnalysisTask.id).first())


def _progress(task: db_models.AnalysisTask) -> dict:
    """처리 중이면 Celery 상태(Redis)에서 진행 정보를 읽어 옵니다. 진행률 %(소수 첫째 자리), 지금 단계,
    그 단계의 개수와 순번(의심 구간, 클립), 단계의 남은 시간(초)이며, 모르면 비워 둡니다.
    """
    empty = {"progress": None, "eta_sec": None, "eta_is_min": False, "stage": None,
             "stage_count": None, "stage_index": None}
    if task.status != "PROCESSING" or not task.celery_task_id:
        return empty
    from app.worker import celery_app
    res = celery_app.AsyncResult(task.celery_task_id)
    if res.state == "PROGRESS" and isinstance(res.info, dict):
        i = res.info
        return {"progress": i.get("percent"), "eta_sec": i.get("eta"), "eta_is_min": bool(i.get("eta_min")),
                "stage": i.get("stage"), "stage_count": i.get("count"), "stage_index": i.get("index")}
    return empty


def _enqueue(video_id: int, bbox: dict, db: Session) -> api_schemas.AnalyzeResponse:
    """분석 작업을 만들어 Celery 큐에 넣습니다. 같은 영상에 대기 중이거나 진행 중인 분석이 있으면
    새로 만들지 않고 그 작업을 돌려줍니다. 워커가 하나라 중복 요청은 앞 작업이 끝날 때까지 기다리기만 하기 때문입니다.
    """
    existing = _active_task_for_video(video_id, db)
    if existing is not None:
        return api_schemas.AnalyzeResponse(
            task_id=existing.id, celery_task_id=existing.celery_task_id,
            status=existing.status, already_running=True)

    # 대기열에 접속되지 않으면 .delay가 실패하기까지 20초 가까이 걸리므로, 작업을 만들기 전에 먼저 짧게 확인합니다.
    if not _queue_reachable():
        raise HTTPException(status_code=503, detail=QUEUE_DOWN_MSG)

    task = db_models.AnalysisTask(video_id=video_id, status="PENDING", **bbox)
    db.add(task)
    db.commit()
    db.refresh(task)

    # Celery 큐에 넣습니다. torch가 없는 웹 프로세스에서도 .delay는 동작합니다.
    from app.prediction_job import run_prediction_task
    try:
        async_result = run_prediction_task.delay(task.id)
    except Exception as exc:  # noqa: BLE001
        # 넣지 못한 작업이 '대기'로 남으면 같은 영상의 새 분석이 '이미 분석 중'으로 막히므로 실패로 기록합니다.
        task.status = "FAILURE"
        task.error_message = "분석 대기열에 연결하지 못해 분석을 시작하지 못했습니다. 잠시 뒤 다시 실행해 주세요."
        task.finished_at = datetime.utcnow()
        db.commit()
        print(f"[analyze] 작업 {task.id}를 대기열에 넣지 못했습니다: {exc!r}", flush=True)
        raise HTTPException(status_code=503, detail=QUEUE_DOWN_MSG) from exc
    task.celery_task_id = async_result.id
    db.commit()

    return api_schemas.AnalyzeResponse(
        task_id=task.id, celery_task_id=task.celery_task_id, status=task.status)


@router.post("/videos/{video_id}/analyze",
             response_model=api_schemas.AnalyzeResponse)
def analyze_video(
    video_id: int,
    req: api_schemas.AnalyzeRequest,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    video = _get_owned_video(video_id, db, user)
    return _enqueue(video.id, req.model_dump(), db)


# /tasks/{task_id}보다 먼저 등록해야 'active'가 task_id로 잡히지 않습니다.
@router.get("/tasks/active", response_model=list[api_schemas.ActiveTaskOut])
def list_active_tasks(
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    """로그인한 사용자의 대기 중이거나 진행 중인 분석입니다. 화면을 새로 열 때 이것으로 진행 상황을 복원합니다."""
    tasks = (db.query(db_models.AnalysisTask)
             .join(db_models.Video, db_models.AnalysisTask.video_id == db_models.Video.id)
             .filter(db_models.Video.user_id == user.id,
                     db_models.AnalysisTask.status.in_(ACTIVE_STATUSES))
             .order_by(db_models.AnalysisTask.id).all())
    out = []
    for t in tasks:
        out.append(api_schemas.ActiveTaskOut(
            task_id=t.id, video_id=t.video_id, video_name=t.video.video_name,
            recording_date=t.video.recording_date,
            camera_location=t.video.camera_location or "주차장",
            status=t.status, created_at=t.created_at, **_progress(t)))
    return out


@router.get("/tasks/{task_id}", response_model=api_schemas.TaskStatusOut)
def get_task_status(
    task_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    task = _get_owned_task(task_id, db, user)
    events = db.query(db_models.CrashEvent).filter(
        db_models.CrashEvent.task_id == task.id).all()
    return api_schemas.TaskStatusOut(
        task_id=task.id,
        status=task.status,
        **_progress(task),
        error_message=task.error_message,
        events=[to_event_out(e) for e in events],
    )


@router.post("/tasks/{task_id}/cancel", response_model=api_schemas.TaskStatusOut)
def cancel_task(
    task_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    task = _get_owned_task(task_id, db, user)
    if task.status in ACTIVE_STATUSES:
        task.status = "CANCELLED"
        task.error_message = "사용자가 작업을 취소함"
        task.finished_at = datetime.utcnow()
        if task.celery_task_id:
            try:
                from app.worker import celery_app
                celery_app.control.revoke(task.celery_task_id, terminate=True)
            except Exception:
                pass
        db.commit()
    events = db.query(db_models.CrashEvent).filter(
        db_models.CrashEvent.task_id == task.id).all()
    return api_schemas.TaskStatusOut(
        task_id=task.id,
        status=task.status,
        progress=None,
        error_message=task.error_message,
        events=[to_event_out(e) for e in events],
    )


@router.post("/tasks/{task_id}/retry", response_model=api_schemas.AnalyzeResponse)
def retry_task(
    task_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    """실패하거나 취소된 분석을 같은 영상, 같은 차량 박스로 다시 실행합니다."""
    task = _get_owned_task(task_id, db, user)
    if task.status in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="이미 대기·진행 중인 작업입니다.")
    bbox = dict(bbox_xmin=task.bbox_xmin, bbox_ymin=task.bbox_ymin,
                bbox_xmax=task.bbox_xmax, bbox_ymax=task.bbox_ymax)
    return _enqueue(task.video_id, bbox, db)



@router.get("/videos/{video_id}/events",
            response_model=list[api_schemas.EventOut])
def list_events(
    video_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_current_user),
):
    _get_owned_video(video_id, db, user)
    events = db.query(db_models.CrashEvent).filter(
        db_models.CrashEvent.video_id == video_id).order_by(
        db_models.CrashEvent.timestamp_sec).all()
    return [to_event_out(e) for e in events]


def _get_owned_event(event_id: int, db: Session, user: db_models.User):
    """본인 영상의 사고 구간만 돌려줍니다. 남의 것이면 없는 것처럼 404를 냅니다."""
    event = db.get(db_models.CrashEvent, event_id)
    if event is None or event.video is None or event.video.user_id != user.id:
        raise HTTPException(status_code=404, detail="클립을 찾을 수 없습니다.")
    return event


@router.get("/events/{event_id}/clip/raw")
def download_raw_clip(
    event_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_media_user),
):
    """합성(박스, 상태 띠)이 전혀 없는 원본 사고 클립을 내려받습니다.
    <a href download>는 헤더를 실을 수 없어서 영상 쿠키로 확인합니다(auth_guard).
    """
    event = _get_owned_event(event_id, db, user)
    path = raw_clip_path(event)
    if path is None or not path.exists():
        raise HTTPException(status_code=404,
                            detail="원본 클립이 없습니다. 영상을 다시 분석하면 만들어집니다.")
    t = event.timestamp_sec or 0.0
    stem = Path(event.video.video_name).stem if event.video else "video"
    name = f"{stem}_{int(t // 60):02d}분{int(t % 60):02d}초_원본사고클립.mp4"
    return FileResponse(str(path), media_type="video/mp4", filename=name)


@router.get("/events/{event_id}/clip")
def get_event_clip(
    event_id: int,
    db: Session = Depends(get_db),
    user: db_models.User = Depends(get_media_user),
):
    # <video src>용이라 영상 쿠키로 확인합니다.
    event = _get_owned_event(event_id, db, user)
    if not event.clip_path:
        raise HTTPException(status_code=404, detail="클립을 찾을 수 없습니다.")
    path = settings.abs_path(event.clip_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="클립 파일이 없습니다.")
    media_type = "video/webm" if str(path).endswith(".webm") else "video/mp4"
    return FileResponse(str(path), media_type=media_type)
