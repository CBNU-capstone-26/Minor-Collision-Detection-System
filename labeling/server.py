"""라벨 확인·수정용 로컬 웹 도구 (서비스와 완전 분리).

목적: data/ 아래 영상의 '실제 충돌 프레임'을 눈으로 확인하고 A 라벨을 다듬는다.
HTML5 <video>의 currentTime seek은 코덱에 따라 프레임이 어긋날 수 있어,
**OpenCV로 정확한 인덱스의 프레임을 뽑아 JPEG로 서빙**한다(프레임 단위 정확).

실행:
    venv311/bin/python -m uvicorn labeling.server:app --port 8010
    → http://localhost:8010
"""
from __future__ import annotations

import csv
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent

# 목록 = data/ 아래 폴더 구조 그대로(2026-11-06). 폴더를 옮기거나 새로 만들어도 코드를 고칠
# 필요가 없다. 점으로 시작하는 숨김 폴더(.clip_cache 등)만 뺀다.
#   data/raw_video : 새로 구한 원본 영상 — 잘라서 학습용으로 만들 것
#   data/edited    : 학습·검증·평가 영상을 자른 결과(아래 '영상 자르기')
DATA_ROOT = "data"

# 자르기 결과를 원본 옆에 두면 안 되는 폴더 — 학습 코드가 이 안의 mp4 를 txt 가 없어도
# 전부 정상(S) 영상(박스 = 화면 왼쪽 위 224칸)으로 읽어, 자른 사본이 바로 학습·검증에 섞인다.
DATASET_DIRS = ("data/train", "data/val", "data/eval", "data/excluded_lowfps")
EDITED_DIR = "data/edited"
TRIM_TMP = HERE / ".trim_tmp"          # 쓰는 중인 파일 — 다 쓰고 확인한 뒤에만 제자리로 옮긴다
TRIM_LOG = HERE / "trim_log.csv"       # 어느 영상의 몇~몇 프레임을 잘랐는지

app = FastAPI(title="Hit-and-run 라벨 확인 도구")


# ──────────────────────────── 라벨 입출력 ────────────────────────────
def label_path(video_rel: str) -> Path:
    return ROOT / (os.path.splitext(video_rel)[0] + ".txt")


def parse_label(video_rel: str) -> dict:
    """txt → {'boxes': {id: [x1,y1,x2,y2]}, 'cls': 'A'|'S'|None,
              'target_id': int, 'start_f': int, 'end_f': int}"""
    p = label_path(video_rel)
    out = {"boxes": {}, "cls": None, "target_id": 0,
           "start_f": None, "end_f": None, "exists": p.exists()}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [t.strip() for t in line.strip().split(",")]
        if len(parts) < 2:
            continue
        if parts[0] == "car" and len(parts) >= 6:
            try:
                out["boxes"][int(parts[1])] = [int(float(v)) for v in parts[2:6]]
            except ValueError:
                pass
        elif parts[0] in ("A", "S"):
            out["cls"] = parts[0]
            try:
                out["target_id"] = int(float(parts[1]))
                if len(parts) > 2:
                    out["start_f"] = int(float(parts[2]))
                if len(parts) > 3:
                    out["end_f"] = int(float(parts[3]))
            except ValueError:
                pass
    return out


def write_label(video_rel: str, data: dict) -> None:
    """라벨 저장(txt를 그대로 덮어쓴다)."""
    label_path(video_rel).write_text(_label_text(data), encoding="utf-8")


def _label_text(data: dict) -> str:
    lines = []
    for bid in sorted(data["boxes"]):
        x1, y1, x2, y2 = data["boxes"][bid]
        lines.append(f"car,{bid},{x1},{y1},{x2},{y2}")
    # 기존 데이터 규약: 충돌만 'A,...' 한 줄을 붙이고, 비충돌은 아무 줄도 없다.
    # (dataset.py도 A 라인이 없으면 class 'S'로 처리) → S일 땐 라인을 쓰지 않는다.
    if data.get("cls") == "A" and data.get("start_f") is not None:
        end_f = data.get("end_f")
        end_f = data["start_f"] if end_f is None else end_f
        lines.append(f"A,{data['target_id']},{data['start_f']},{end_f}")
    return "\n".join(lines) + "\n"


# ──────────────────────────── 프레임 서빙 ────────────────────────────
# VideoCapture를 영상별로 캐시하고, 순차 재생일 때는 seek 없이 read만 해서
# 프레임 정확도와 속도를 동시에 얻는다(코덱 seek 부정확 회피).
#
# ⚠️ FastAPI는 동기 엔드포인트를 스레드풀에서 '병렬'로 실행한다. 하나의
#    VideoCapture를 여러 스레드가 동시에 만지면 libavcodec이 죽는다
#    ("Assertion fctx->async_lock failed at pthread_frame.c"). 스크러빙처럼
#    요청이 몰릴 때 실제로 크래시했으므로, 디코딩 전체를 락으로 직렬화한다.
#    (프레임 1장 ~10ms라 단일 사용자 로컬 도구에선 직렬화로 충분하다.)
#
# 뒤로 한 프레임 가는 요청은 매번 키프레임부터 다시 디코딩해야 해서 1080p에서
# 150~270ms가 걸렸다(앞으로는 8ms). ◀1을 연달아 누르면 화면이 한참 늦게 따라와
# '넘겨도 안 넘어가는' 것처럼 보였다 → 뒤로 갈 땐 앞쪽 90프레임을 디코딩해 JPEG로
# 캐시해 두고, 이후 ◀1은 캐시에서 바로 준다. 90장을 한꺼번에 하면 첫 ◀1이 1080p에서
# 1.1초 걸려서, 가까운 30장만 응답 전에 하고 나머지 60장은 응답 뒤 백그라운드로 채운다.
# 계속 뒤로 넘기면 준비분이 60장 아래로 남을 때 그 앞을 미리 채운다. 채우는 중인 프레임을
# 요청받으면 같은 구간을 또 디코딩하지 않고 기다린다(같이 디코딩하면 서로 CPU를 뺏어
# ◀1 연타 중 1~2초씩 멈췄다).
_caps: dict[str, dict] = {}
_cap_lock = threading.Lock()      # 공유 VideoCapture 디코딩용
_cache_lock = threading.Lock()    # JPEG 캐시 접근용 — 디코딩 중에도 캐시는 바로 꺼낸다
_cache_cv = threading.Condition(_cache_lock)   # 캐시에 프레임이 들어오면 기다리던 요청을 깨운다
_MAX_CACHED_CAPS = 4          # 열어둔 파일 핸들 상한
_jpegs: "OrderedDict[tuple, tuple[bytes, bool | None]]" = OrderedDict()
_MAX_JPEGS = 300              # 1080p 기준 장당 ~450KB → 최대 ~135MB
_BACK_SYNC = 30               # 뒤로 갈 때 응답 전에 준비하는 프레임 수
_BACK_PREFETCH = 90           # 뒤로 갈 때 준비해 두는 전체 프레임 수(나머지는 백그라운드)
_BACK_LEAD = 60               # 준비분이 이만큼 아래로 남으면 그 앞을 미리 채운다
_FWD_READ = 60                # 이만큼 앞까지는 seek 대신 순차 read
_bg_jobs: set = set()         # 진행 중인 백그라운드 준비 (영상, 표식, 시작, 끝)


def _file_sig(path: Path) -> tuple:
    """파일이 교체·재인코딩됐는지 알아보는 표식. 열어둔 VideoCapture는 지워진
    옛 파일을 계속 읽으므로(실제로 잘라낸 영상의 정지 화면이 옛 영상으로 나왔다)
    이 값이 바뀌면 새로 연다."""
    st = path.stat()
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _same_as_prev(prev_gray, frame):
    """직전 프레임과 화면이 같은지(원본에 같은 프레임이 반복 저장된 경우).
    프레임 넘기기로 봤을 때 '안 넘어간다'로 오해하지 않게 화면에 알려준다.
    12 이상 바뀐 픽셀이 하나도 없으면 같은 화면으로 본다(압축 잡음은 그 아래)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if prev_gray is None:
        return None, gray
    _, moved = cv2.threshold(cv2.absdiff(gray, prev_gray), 12, 255, cv2.THRESH_BINARY)
    return cv2.countNonZero(moved) == 0, gray


def _encode(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "인코딩 실패")
    return buf.tobytes()


def _cache_get(key):
    with _cache_lock:
        item = _jpegs.get(key)
        if item is not None:
            _jpegs.move_to_end(key)
        return item


def _cache_put(key, item) -> None:
    with _cache_cv:
        _jpegs[key] = item
        _jpegs.move_to_end(key)
        while len(_jpegs) > _MAX_JPEGS:
            _jpegs.popitem(last=False)
        _cache_cv.notify_all()


def _wait_inflight(video_rel: str, sig: tuple, idx: int, timeout: float = 5.0):
    """idx를 채우는 중인 백그라운드 준비가 있으면 끝날 때까지 기다려 그 결과를 준다.
    없거나(또는 실패해서) 못 채우면 None — 그땐 직접 디코딩한다."""
    deadline = time.monotonic() + timeout
    with _cache_cv:
        while True:
            item = _jpegs.get((video_rel, sig, idx))
            if item is not None:
                _jpegs.move_to_end((video_rel, sig, idx))
                return item
            if not any(v == video_rel and s == sig and a <= idx < b for v, s, a, b in _bg_jobs):
                return None
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            _cache_cv.wait(left)


def _schedule_prefetch(video_rel: str, abs_path: Path, sig: tuple,
                       start: int, end: int, need: int) -> None:
    """need 프레임을 채울 백그라운드 준비가 없으면 [start, end)를 준비하러 보낸다."""
    if end <= start:
        return
    with _cache_lock:
        if any(v == video_rel and s == sig and a <= need < b for v, s, a, b in _bg_jobs):
            return
        job = (video_rel, sig, start, end)
        _bg_jobs.add(job)
    threading.Thread(target=_prefetch_back, args=(job, abs_path), daemon=True).start()


def _prefetch_back(job: tuple, abs_path: Path) -> None:
    """job=(영상, 표식, start, end)의 [start, end) 프레임을 미리 JPEG로 만들어 캐시에
    넣는다(백그라운드). 자기 VideoCapture를 따로 열어 쓰므로 공유 VideoCapture 락이
    필요 없고, 그동안 들어오는 요청을 막지 않는다."""
    video_rel, sig, start, end = job
    cap = None
    try:
        cap = cv2.VideoCapture(str(abs_path))
        first = max(0, start - 1)              # 바로 앞 1장도 읽어 '같은 화면' 여부를 안다
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        prev = None
        for i in range(first, end):
            ok, frame = cap.read()
            if not ok:
                break
            same, prev = _same_as_prev(prev, frame)
            if i >= start and _cache_get((video_rel, sig, i)) is None:
                _cache_put((video_rel, sig, i), (_encode(frame), same))
    except Exception:                          # 미리 준비는 실패해도 요청 처리에 영향 없다
        pass
    finally:
        if cap is not None:
            cap.release()
        with _cache_cv:
            _bg_jobs.discard(job)
            _cache_cv.notify_all()          # 못 채운 채 끝났어도 기다리던 요청이 직접 하게


def get_frame_jpeg(video_rel: str, idx: int) -> tuple[bytes, bool | None]:
    """정확한 idx 프레임의 JPEG와 '직전 프레임과 같은 화면' 여부(모르면 None)."""
    abs_path = ROOT / video_rel
    if not abs_path.exists():
        raise HTTPException(404, f"영상 없음: {video_rel}")
    sig = _file_sig(abs_path)
    hit = _cache_get((video_rel, sig, idx)) or _wait_inflight(video_rel, sig, idx)
    if hit is not None:
        # 뒤로 넘기다 준비분이 _BACK_LEAD장 아래로 남으면 그 앞을 미리 채워 둔다
        # → 계속 ◀1을 눌러도 준비분이 끝나는 지점에서 멈추지 않는다.
        need = idx - _BACK_LEAD
        if need > 0 and _cache_get((video_rel, sig, need)) is None:
            _schedule_prefetch(video_rel, abs_path, sig,
                               max(0, idx - _BACK_PREFETCH), need + 1, need)
        return hit
    bg = None
    with _cap_lock:
        hit = _cache_get((video_rel, sig, idx))   # 기다리는 사이 다른 요청이 채웠을 수 있다
        if hit is not None:
            return hit

        st = _caps.pop(video_rel, None)
        if st is not None and st["sig"] != sig:
            st["cap"].release()
            st = None
        if st is None:
            # 캐시가 넘치면 가장 오래된 것부터 닫는다(파일 핸들 누수 방지)
            while len(_caps) >= _MAX_CACHED_CAPS:
                _, old = _caps.popitem()
                old["cap"].release()
            st = {"cap": cv2.VideoCapture(str(abs_path)), "sig": sig, "nxt": 0, "prev": None}

        cap, nxt = st["cap"], st["nxt"]
        if 0 <= nxt <= idx <= nxt + _FWD_READ:
            first_kept = idx                       # 순차 read — 요청 프레임만 인코딩
        else:
            # 뒤로 가면 앞쪽 _BACK_SYNC장을 같이 캐시(더 앞은 아래에서 백그라운드로),
            # 멀리 앞으로 가면 바로 앞 1장부터 읽어 '같은 화면' 여부를 알 수 있게 한다.
            backward = idx < nxt
            start = max(0, idx - _BACK_SYNC) if backward else max(0, idx - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            nxt, st["prev"] = start, None
            first_kept = start if backward else idx
            if backward and start > 0:
                bg = (max(0, idx - _BACK_PREFETCH), start)

        result = None
        for i in range(nxt, idx + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if i >= first_kept - 1:                # 비교가 필요한 프레임만 회색 변환
                same, st["prev"] = _same_as_prev(st["prev"], frame)
            else:
                st["prev"] = None
            if i >= first_kept:
                item = (_encode(frame), same)
                _cache_put((video_rel, sig, i), item)
                if i == idx:
                    result = item
        st["nxt"] = idx + 1 if result is not None else -1
        _caps[video_rel] = st
    if result is None:
        raise HTTPException(404, f"{idx}번 프레임을 읽을 수 없습니다")
    if bg is not None:
        _schedule_prefetch(video_rel, abs_path, sig, bg[0], bg[1], bg[1] - 1)
    return result


# ──────────────────────────── 영상 자르기 ────────────────────────────
# 규칙(사용자, 2026-10-11): 원본은 그대로 두고 `원본이름-edited.mp4`, 다시 자르면 `-edited_v2.mp4`
# (덮어쓰지 않음). 프레임 단위로 자르고 다시 인코딩, 소리 없음.
# 프레임 번호는 이 도구가 정지 화면을 뽑는 방식(OpenCV)과 같게 센다 — 화면에서 본 s번 프레임이
# 자른 영상의 0번이 된다. 한 장씩 읽어 바로 인코더에 넘기므로 영상 길이와 무관하게 메모리는
# 프레임 몇 장 + 인코더(1080p 약 0.3GB)뿐이다.
# 인코더: ffmpeg 명령 → PyAV(libx264) → OpenCV(avc1, 안 되면 mp4v) 순으로 있는 것을 쓴다
# (Windows·macOS 엔 ffmpeg 가 없을 수 있음). mp4v 는 브라우저에서 재생이 안 될 수 있다.
_EDIT_SUFFIX = re.compile(r"-edited(?:_v\d+)?$")
_TRIM_CRF, _TRIM_PRESET = 18, "medium"      # 예전에 손으로 자를 때 쓴 값과 같음
_trim_jobs: dict[str, dict] = {}
_trim_busy = threading.Lock()                # 한 번에 하나만(인코더 메모리·CPU)


class _Cancelled(Exception):
    pass


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _in_dataset(video_rel: str) -> bool:
    p = Path(video_rel).as_posix()
    return any(p == d or p.startswith(d + "/") for d in DATASET_DIRS)


def _trim_output(video_rel: str) -> Path:
    """비어 있는 결과 이름. 이미 자른 영상(-edited·-edited_vN)을 또 자르면 원래 이름 기준 다음 번호."""
    src = ROOT / video_rel
    base = _EDIT_SUFFIX.sub("", src.stem)
    folder = ROOT / EDITED_DIR if _in_dataset(video_rel) else src.parent
    for n in itertools.count(1):
        p = folder / (f"{base}-edited.mp4" if n == 1 else f"{base}-edited_v{n}.mp4")
        if not p.exists() and not p.with_suffix(".txt").exists():
            return p


def _trim_label(video_rel: str, start: int, end: int):
    """잘라낸 영상의 라벨 → (라벨 또는 None, 충돌 위치, 설명).
    박스는 화면 좌표라 그대로, 충돌 구간만 start 만큼 당긴다."""
    lab = parse_label(video_rel)
    if not lab["exists"]:
        return None, None, "라벨 없음 — txt 는 만들지 않음"
    data = {"boxes": lab["boxes"], "cls": None, "target_id": lab["target_id"],
            "start_f": None, "end_f": None}
    if lab["cls"] != "A" or lab["start_f"] is None:
        return data, None, f"비충돌(S) · 박스 {len(lab['boxes'])}개 그대로"
    a0 = lab["start_f"]
    a1 = a0 if lab["end_f"] is None else lab["end_f"]
    if start <= a0 and a1 <= end:
        data.update(cls="A", start_f=a0 - start, end_f=a1 - start)
        return data, "inside", f"충돌 {a0}~{a1} → {a0 - start}~{a1 - start} · 박스 그대로"
    if a1 < start or a0 > end:
        return data, "outside", f"충돌 구간({a0}~{a1})이 빠짐 → 비충돌(S)로 저장"
    return None, "partial", f"충돌 구간({a0}~{a1})이 일부만 들어감"


def _even(n: int) -> int:
    return n + (n & 1)


class _FfmpegWriter:
    """ffmpeg 명령에 원본 화소를 그대로 흘려 넣는다(크기가 홀수면 오른쪽·아래에 1칸 검은 띠 —
    yuv420p 는 짝수만 됨, 왼쪽 위 기준 좌표라 박스는 그대로)."""
    def __init__(self, path: Path, w: int, h: int, fps: Fraction):
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg 명령 없음")
        self.name = "ffmpeg"
        self.err = tempfile.TemporaryFile()
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "-",
               "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-preset", _TRIM_PRESET, "-crf", str(_TRIM_CRF),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=self.err)

    def _fail(self):
        self.p.wait()
        self.err.seek(0)
        return RuntimeError("ffmpeg 실패: " + self.err.read().decode(errors="ignore").strip()[-400:])

    def write(self, frame):
        try:
            self.p.stdin.write(frame.data)
        except (BrokenPipeError, OSError):
            raise self._fail()

    def close(self):
        try:
            self.p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        if self.p.wait() != 0:
            raise self._fail()

    def abort(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()


class _PyAVWriter:
    def __init__(self, path: Path, w: int, h: int, fps: Fraction):
        import av
        self.av, self.i = av, 0
        self.tb = Fraction(fps.denominator, fps.numerator)   # 프레임 한 장 = 1/fps 초
        self.name = "PyAV(libx264)"
        self.pad = (_even(h) - h, _even(w) - w)
        self.c = av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"})
        try:
            self.s = self.c.add_stream("libx264", rate=fps)
            self.s.width, self.s.height, self.s.pix_fmt = _even(w), _even(h), "yuv420p"
            self.s.options = {"crf": str(_TRIM_CRF), "preset": _TRIM_PRESET}
        except Exception:
            self.c.close()
            raise

    def write(self, frame):
        if any(self.pad):
            frame = cv2.copyMakeBorder(frame, 0, self.pad[0], 0, self.pad[1],
                                       cv2.BORDER_CONSTANT, value=0)
        vf = self.av.VideoFrame.from_ndarray(frame, format="bgr24")
        vf.pts, self.i = self.i, self.i + 1
        vf.time_base = self.tb
        for pkt in self.s.encode(vf):
            self.c.mux(pkt)

    def close(self):
        for pkt in self.s.encode():
            self.c.mux(pkt)
        self.c.close()

    def abort(self):
        try:
            self.c.close()
        except Exception:
            pass


class _CvWriter:
    def __init__(self, path: Path, w: int, h: int, fps: Fraction):
        for cc in ("avc1", "mp4v"):
            wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), float(fps), (w, h))
            if wr.isOpened():
                self.wr = wr
                self.name = f"OpenCV({cc})" + ("" if cc == "avc1" else " — 브라우저 재생 안 될 수 있음")
                return
            wr.release()
        raise RuntimeError("OpenCV 인코더 없음")

    def write(self, frame):
        self.wr.write(frame)

    def close(self):
        self.wr.release()

    def abort(self):
        self.wr.release()


def _open_writer(path: Path, w: int, h: int, fps: Fraction):
    errs = []
    for cls in (_FfmpegWriter, _PyAVWriter, _CvWriter):
        try:
            return cls(path, w, h, fps)
        except Exception as e:      # 없는 것은 건너뛰고 다음 것
            errs.append(f"{cls.__name__}: {e}")
    raise RuntimeError("쓸 수 있는 인코더가 없습니다 — " + " / ".join(errs))


def _read_at(cap, idx: int):
    """도구가 정지 화면을 뽑을 때처럼 한 장 앞으로 옮겨 두 장 읽는다."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx - 1))
    ok, f = cap.read()
    if ok and idx > 0:
        ok, f = cap.read()
    return f if ok else None


def _check_trim(src: Path, out: Path, s: int, e: int, w: int, h: int, total: int) -> list:
    """자른 영상이 원본 s~e 와 같은지: 프레임 수 + 처음·가운데·끝 프레임을 원본 s+k 와 비교.
    이웃 원본 프레임(s+k±1)이 더 비슷하면 한 칸 밀린 것 → 실패. 재인코딩 차이는 평균 1~2."""
    want = e - s + 1
    co, cs = cv2.VideoCapture(str(out)), cv2.VideoCapture(str(src))
    try:
        n = int(co.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n != want:
            raise RuntimeError(f"자른 영상 프레임 수가 {n}개(원하는 수 {want}개)")
        rows = []
        for k in sorted({0, want // 2, want - 1}):
            fo = _read_at(co, k)
            if fo is None:
                raise RuntimeError(f"자른 영상 {k}번 프레임을 읽지 못함")
            fo = fo[:h, :w].astype(np.int16)
            d = {}
            for off in (-1, 0, 1):
                j = s + k + off
                if 0 <= j < total:
                    fs = _read_at(cs, j)
                    if fs is not None and fs.shape[:2] == fo.shape[:2]:
                        d[off] = float(np.abs(fo - fs.astype(np.int16)).mean())
            if 0 not in d:
                raise RuntimeError(f"원본 {s + k}번 프레임을 읽지 못함")
            near = min((v for o, v in d.items() if o != 0), default=None)
            if d[0] > 4.0 or (near is not None and near + 0.3 < d[0]):
                raise RuntimeError(
                    f"자른 영상 {k}번이 원본 {s + k}번과 다름(차이 {d[0]:.1f}, 이웃 프레임 {near:.1f})"
                    if near is not None else f"자른 영상 {k}번이 원본 {s + k}번과 다름(차이 {d[0]:.1f})")
            rows.append({"k": k, "src": s + k, "diff": round(d[0], 2),
                         "near": None if near is None else round(near, 2)})
        return rows
    finally:
        co.release()
        cs.release()


def _log_trim(job: dict) -> None:
    new = not TRIM_LOG.exists()
    with open(TRIM_LOG, "a", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["시각", "원본", "결과", "원본 시작 프레임", "원본 끝 프레임",
                         "프레임 수", "fps", "인코더", "라벨"])
        wr.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), job["video"], job["out"],
                     job["start"], job["end"], job["total"], job["fps"], job["encoder"],
                     job["label_note"]])


# ──────────────────────────── 원본 대체 ────────────────────────────
# 자른 영상으로 원본 자리를 바꾼다. 원본은 지우지 않고 data/not_used/replaced_originals/ 아래
# (data 안 원래 폴더 구조 그대로)로 `이름-orig_<시각>.mp4/.txt` 로 옮겨 둔다 — 학습 코드가 읽지 않는 곳.
# 이름은 그대로라 split_lock·야간·저fps 목록 등 이름으로 찾는 설정은 그대로 맞는다.
REPLACED_DIR = "data/not_used/replaced_originals"
REPLACE_LOG = HERE / "replace_log.csv"


def _release_cap(video_rel: str) -> None:
    """열어 둔 VideoCapture 를 닫는다 — Windows 에선 열린 파일을 옮길 수 없다."""
    with _cap_lock:
        st = _caps.pop(video_rel, None)
        if st is not None:
            st["cap"].release()


def _move(src: Path, dst: Path) -> None:
    """옮기기. Windows 에서 잠깐 열려 있는 파일(미리 읽기 등)은 몇 번 다시 해 본다."""
    for i in range(10):
        try:
            shutil.move(str(src), str(dst))
            return
        except PermissionError:
            if i == 9:
                raise RuntimeError(f"{src.name} 이(가) 다른 곳에서 열려 있어 옮기지 못했습니다"
                                   " — 다른 영상을 연 뒤 다시 해 보세요")
            time.sleep(0.3)


def _backup_path(orig_rel: str, stamp: str) -> Path:
    rel = Path(orig_rel)
    sub = rel.parent.relative_to(DATA_ROOT) if rel.parts[0] == DATA_ROOT else rel.parent
    return ROOT / REPLACED_DIR / sub / f"{rel.stem}-orig_{stamp}.mp4"


def _edited_from(video_rel: str, log: dict | None = None) -> str | None:
    """자르기 기록으로 이 편집본의 원래 영상을 찾는다(편집본을 또 자른 것이면 끝까지 거슬러 감).
    원래 영상이 지금 있어야 한다."""
    if log is None:
        log = _read_trim_log()
    src, seen = log.get(video_rel), {video_rel}
    if src is None:
        return None
    while src in log and src not in seen:
        seen.add(src)
        src = log[src]
    return src if (ROOT / src).is_file() and src != video_rel else None


def _read_trim_log() -> dict:
    """{결과: 원본} — 같은 결과 이름이 여러 번이면 마지막 것."""
    out = {}
    if TRIM_LOG.exists():
        with open(TRIM_LOG, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("결과") and row.get("원본"):
                    out[row["결과"]] = row["원본"]
    return out


def _replace_original(orig_rel: str, new_mp4: Path, new_txt: Path | None, how: str) -> dict:
    """원본(mp4·txt)을 백업 폴더로 옮기고 new_mp4·new_txt 를 원본 이름으로 옮긴다.
    중간에 실패하면 옮긴 것을 되돌린다. new_txt 가 없으면 원본 txt 도 없어야 한다
    (txt 없는 mp4 는 학습에서 박스가 왼쪽 위 224칸인 S 로 읽힘)."""
    orig = ROOT / orig_rel
    orig_txt = orig.with_suffix(".txt")
    if not orig.is_file():
        raise RuntimeError(f"원본이 없습니다: {orig_rel}")
    if orig_txt.exists() and (new_txt is None or not new_txt.exists()):
        raise RuntimeError("원본엔 라벨 txt 가 있는데 새 영상엔 없습니다 — 라벨을 저장한 뒤 다시 하세요")
    stamp = datetime.now().strftime("%y%m%d_%H%M%S")
    bmp4 = _backup_path(orig_rel, stamp)
    btxt = bmp4.with_suffix(".txt")
    bmp4.parent.mkdir(parents=True, exist_ok=True)
    _release_cap(orig_rel)
    done = []                                   # (옮긴 곳, 원래 자리) — 실패하면 거꾸로 되돌린다
    try:
        _move(orig, bmp4); done.append((bmp4, orig))
        if orig_txt.exists():
            _move(orig_txt, btxt); done.append((btxt, orig_txt))
        _move(new_mp4, orig); done.append((orig, new_mp4))
        if new_txt is not None and new_txt.exists():
            _move(new_txt, orig_txt); done.append((orig_txt, new_txt))
    except Exception:
        for moved_to, back in reversed(done):
            try:
                _move(moved_to, back)
            except Exception:
                pass
        raise
    new = not REPLACE_LOG.exists()
    with open(REPLACE_LOG, "a", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["시각", "원본 자리", "옮겨 둔 원본", "새 영상 출처"])
        wr.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), orig_rel, _rel(bmp4), how])
    return {"original": orig_rel, "backup": _rel(bmp4)}


def _replace_notes(orig_rel: str) -> list[str]:
    """확인 창에 함께 보여줄 주의 사항."""
    p = Path(orig_rel).as_posix()
    notes = []
    if p.startswith("data/eval/") or p.startswith("data/val/"):
        notes.append("평가·검증 영상이 바뀌어 예전 평가·학습 결과와 그대로 비교할 수 없습니다")
    if _in_dataset(orig_rel):
        notes.append("학습 서버의 같은 파일(mp4·txt)도 따로 바꿔야 합니다")
    return notes


def _run_trim(job: dict) -> None:
    src, s, e = ROOT / job["video"], job["start"], job["end"]
    tmp = TRIM_TMP / f"{job['id']}.mp4"
    cap = writer = None
    try:
        TRIM_TMP.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(src))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        writer = _open_writer(tmp, w, h, job["fps_frac"])
        job["encoder"] = writer.name
        for i in range(s, e + 1):
            if job["cancel"]:
                raise _Cancelled()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"원본 {i}번 프레임을 읽지 못했습니다")
            if frame.shape[1] != w or frame.shape[0] != h:
                raise RuntimeError(f"{i}번 프레임 크기가 다름({frame.shape[1]}×{frame.shape[0]})")
            writer.write(frame)
            job["done"] = i - s + 1
        cap.release()
        cap = None
        w_, writer = writer, None
        w_.close()
        job["state"] = "checking"
        job["check"] = _check_trim(src, tmp, s, e, w, h, job["src_total"])
        if job["replace"]:                  # 원본 자리로 — 원본은 백업 폴더로 옮겨 둔다
            tmp_txt = tmp.with_suffix(".txt")
            if job["label"] is not None:
                tmp_txt.write_text(_label_text(job["label"]), encoding="utf-8")
            try:
                job["replaced"] = _replace_original(
                    job["video"], tmp, tmp_txt if job["label"] is not None else None,
                    f"자르기 {s}~{e}프레임 · {job['label_note']}")
            finally:
                tmp_txt.unlink(missing_ok=True)
            job["state"] = "done"
            return
        out = ROOT / job["out"]
        if out.exists() or out.with_suffix(".txt").exists():
            raise RuntimeError(f"그 사이 같은 이름이 생겼습니다: {job['out']}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(out))
        if job["label"] is not None:
            write_label(job["out"], job["label"])
        _log_trim(job)
        job["state"] = "done"
    except _Cancelled:
        job["state"] = "cancelled"
    except Exception as ex:
        job["state"], job["error"] = "error", str(ex)
    finally:
        if writer is not None:
            writer.abort()
        if cap is not None:
            cap.release()
        if tmp.exists():              # 다 못 쓴(또는 확인에 걸린) 이 작업의 임시 파일
            tmp.unlink()
        _trim_busy.release()


# 자르는 도중 서버가 꺼지면 남는 쓰다 만 파일 — 이 폴더는 이 도구의 자르기만 쓴다
if TRIM_TMP.exists():
    for _p in TRIM_TMP.glob("*.mp4"):
        if re.fullmatch(r"[0-9a-f]{12}\.mp4", _p.name):
            _p.unlink(missing_ok=True)


class TrimIn(BaseModel):
    video: str
    start: int
    end: int
    as_normal: bool = False    # 충돌 구간을 뺀 채 비충돌(S)로 저장하는 데 동의
    dry_run: bool = False      # 확인 창용: 결과 이름·라벨만 알려주고 자르지 않음
    replace: bool = False      # 새 파일 대신 이 영상 자리에 저장(원본은 백업 폴더로)


@app.post("/api/trim")
def trim(body: TrimIn):
    src = ROOT / body.video
    if not src.is_file():
        raise HTTPException(404, f"영상 없음: {body.video}")
    cap = cv2.VideoCapture(str(src))
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 0.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    s, e = body.start, body.end
    if fps <= 0 or total <= 0:
        raise HTTPException(400, "영상 fps·프레임 수를 읽지 못했습니다")
    if not (0 <= s <= e < total):
        raise HTTPException(400, f"범위가 잘못됐습니다 — 0~{total - 1} 안에서 시작 ≤ 끝")
    if s == 0 and e == total - 1:
        raise HTTPException(400, "영상 전체입니다 — 자를 부분이 없습니다")
    label, where, note = _trim_label(body.video, s, e)
    if where == "partial":
        raise HTTPException(400, note + " — 충돌 구간은 통째로 넣거나 통째로 빼야 합니다")
    if body.replace:
        out = src
        if src.with_suffix(".txt").exists() and label is None:
            raise HTTPException(400, "라벨을 읽지 못했습니다")
    else:
        out = _trim_output(body.video)
    plan = {"out": _rel(out), "frames": e - s + 1, "seconds": round((e - s + 1) / fps, 2),
            "label_note": note, "collision": where, "to_edited_dir": _in_dataset(body.video),
            "replace": body.replace,
            "backup_dir": _rel(_backup_path(body.video, "x").parent) if body.replace else None,
            "notes": _replace_notes(body.video) if body.replace else []}
    if body.dry_run:
        return plan
    if where == "outside" and not body.as_normal:
        raise HTTPException(400, note + " — 비충돌로 저장하려면 확인이 필요합니다")
    if not _trim_busy.acquire(blocking=False):
        raise HTTPException(409, "다른 영상을 자르는 중입니다 — 끝난 뒤 다시 하세요")
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "video": body.video, "start": s, "end": e, "total": e - s + 1,
           "src_total": total, "fps": round(fps, 3),
           "fps_frac": Fraction(fps).limit_denominator(1001),
           "out": plan["out"], "label": label, "label_note": note,
           "state": "running", "done": 0, "encoder": None, "check": None, "error": None,
           "cancel": False, "replace": body.replace, "replaced": None}
    _trim_jobs[jid] = job
    try:
        threading.Thread(target=_run_trim, args=(job,), daemon=True).start()
    except Exception:
        _trim_busy.release()
        raise
    return {**plan, "job": jid}


@app.get("/api/trim/{jid}")
def trim_status(jid: str):
    job = _trim_jobs.get(jid)
    if job is None:
        raise HTTPException(404, "그런 자르기 작업이 없습니다")
    return {k: job[k] for k in ("state", "done", "total", "out", "encoder", "check", "error",
                                "label_note", "video", "start", "end", "replace", "replaced")}


@app.post("/api/trim/{jid}/cancel")
def trim_cancel(jid: str):
    job = _trim_jobs.get(jid)
    if job is None:
        raise HTTPException(404, "그런 자르기 작업이 없습니다")
    job["cancel"] = True
    return {"ok": True}


class ReplaceIn(BaseModel):
    video: str                 # 편집본(자르기 결과) — 이것으로 원래 영상 자리를 바꾼다
    dry_run: bool = False


@app.post("/api/replace")
def replace_with_edited(body: ReplaceIn):
    """이미 만든 편집본으로 원본을 대체. 편집본(mp4·txt)은 원본 자리로 옮겨지고(편집본 자리엔
    남지 않음), 원본은 백업 폴더로 간다."""
    ed = ROOT / body.video
    if not ed.is_file():
        raise HTTPException(404, f"영상 없음: {body.video}")
    orig_rel = _edited_from(body.video)
    if orig_rel is None:
        raise HTTPException(400, "자르기 기록에서 이 영상의 원본을 찾지 못했습니다")
    plan = {"video": body.video, "original": orig_rel,
            "backup_dir": _rel(_backup_path(orig_rel, "x").parent),
            "has_label": ed.with_suffix(".txt").exists(),
            "label": parse_label(body.video), "notes": _replace_notes(orig_rel)}
    if body.dry_run:
        return plan
    if not _trim_busy.acquire(blocking=False):
        raise HTTPException(409, "영상을 자르는 중입니다 — 끝난 뒤 다시 하세요")
    try:
        _release_cap(body.video)
        txt = ed.with_suffix(".txt")
        res = _replace_original(orig_rel, ed, txt if txt.exists() else None,
                                f"편집본 {body.video}")
    except RuntimeError as ex:
        raise HTTPException(400, str(ex))
    finally:
        _trim_busy.release()
    return {**plan, **res}


# ──────────────────────────── API ────────────────────────────
@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


_meta_cache: dict[str, tuple] = {}     # 영상 경로 → (파일 표식, fps·프레임 수·크기) — 목록 새로고침을 빠르게


def _video_meta(mp4: Path) -> tuple:
    sig = _file_sig(mp4)
    hit = _meta_cache.get(str(mp4))
    if hit is not None and hit[0] == sig:
        return hit[1]
    cap = cv2.VideoCapture(str(mp4))
    meta = (round(cap.get(cv2.CAP_PROP_FPS) or 0, 2), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
    cap.release()
    _meta_cache[str(mp4)] = (sig, meta)
    return meta


@app.get("/api/videos")
def list_videos():
    """data/ 아래 모든 폴더(숨김 제외)와 영상 목록 + 메타 + 라벨 요약.
    dirs 는 빈 폴더까지 — 화면이 data 폴더 나무를 그대로 그린다."""
    items, dirs = [], []
    base = ROOT / DATA_ROOT
    trim_log = _read_trim_log()
    for here, subdirs, files in os.walk(base):
        subdirs[:] = sorted(d for d in subdirs if not d.startswith("."))
        dirs.append(Path(here).relative_to(ROOT).as_posix())
        for f in sorted(files):
            if f.startswith(".") or not f.lower().endswith(".mp4"):
                continue
            mp4 = Path(here) / f
            rel = mp4.relative_to(ROOT).as_posix()
            fps, total, w, h = _video_meta(mp4)
            lab = parse_label(rel)
            items.append({
                "rel": rel, "dir": Path(here).relative_to(ROOT).as_posix(), "name": f,
                "fps": fps, "total": total, "width": w, "height": h,
                # 파일이 바뀌면 값이 달라진다 → 영상 주소에 붙여 브라우저 캐시를 피한다
                "ver": "%x" % mp4.stat().st_mtime_ns,
                "has_label": lab["exists"],
                "cls": lab["cls"], "start_f": lab["start_f"],
                "end_f": lab["end_f"], "n_boxes": len(lab["boxes"]),
                "span": (None if lab["start_f"] is None or lab["end_f"] is None
                         else lab["end_f"] - lab["start_f"]),
                # 자르기로 만든 편집본이면 원래 영상 — 화면에 '이 편집본으로 원본 대체' 버튼
                "edited_from": _edited_from(rel, trim_log) if rel in trim_log else None,
            })
    return {"videos": items, "dirs": dirs}


@app.get("/api/video")
def stream_video(video: str, request: Request):
    """원본 mp4를 Range 지원으로 스트리밍 — <video> 재생/탐색용.

    프레임 단위 확인은 /api/frame(OpenCV)이 정확하지만, 재생·스크러빙은
    브라우저 <video>가 훨씬 부드럽다. 둘을 함께 쓴다.
    """
    path = ROOT / video
    if not path.exists():
        raise HTTPException(404, f"영상 없음: {video}")
    size = path.stat().st_size
    rng = request.headers.get("range")
    if not rng:
        return FileResponse(path, media_type="video/mp4")
    # "bytes=start-end" 파싱 (end 생략 가능)
    m = re.match(r"bytes=(\d+)-(\d*)", rng)
    if not m:
        return FileResponse(path, media_type="video/mp4")
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else min(start + 1024 * 1024 - 1, size - 1)
    end = min(end, size - 1)
    length = end - start + 1

    def chunks():
        with open(path, "rb") as fh:
            fh.seek(start)
            left = length
            while left > 0:
                data = fh.read(min(64 * 1024, left))
                if not data:
                    break
                left -= len(data)
                yield data

    return StreamingResponse(chunks(), status_code=206, media_type="video/mp4",
                             headers={
                                 "Content-Range": f"bytes {start}-{end}/{size}",
                                 "Accept-Ranges": "bytes",
                                 "Content-Length": str(length),
                             })


@app.get("/api/label")
def get_label(video: str):
    return parse_label(video)


class LabelIn(BaseModel):
    video: str
    boxes: dict[str, list[int]]
    cls: str | None = None
    target_id: int = 0
    start_f: int | None = None
    end_f: int | None = None


@app.post("/api/label")
def save_label(body: LabelIn):
    # 모순된 입력은 조용히 버리지 말고 거부한다. 예전엔 cls가 'A'가 아니면
    # start_f를 받고도 A 라인을 안 쓰면서 ok:True를 돌려줘, 사용자가 찍은
    # 사고구간이 저장된 줄 알고 넘어가는 사고가 있었다.
    if body.start_f is not None and body.cls != "A":
        raise HTTPException(
            400, "충돌 시작 프레임이 있는데 클래스가 A가 아닙니다 "
                 "(A로 지정하거나 시작/끝을 비우세요)")
    if body.cls == "A" and body.start_f is None:
        raise HTTPException(400, "클래스가 A인데 충돌 시작 프레임이 없습니다")

    data = {
        "boxes": {int(k): v for k, v in body.boxes.items()},
        "cls": body.cls, "target_id": body.target_id,
        "start_f": body.start_f, "end_f": body.end_f,
    }
    write_label(body.video, data)
    # 실제로 파일에 들어간 내용을 돌려줘서 클라이언트가 대조할 수 있게 한다
    return {"ok": True, "saved": str(label_path(body.video)),
            "written": parse_label(body.video)}


@app.get("/api/frame")
def frame(video: str, idx: int = 0, box: int = 1, w: int = 0):
    """정확한 idx 프레임을 JPEG로. box=1이면 라벨 bbox를 그려서 준다.
    헤더 X-Same-As-Prev: 1(직전 프레임과 같은 화면) / 0 / 빈 값(모름)."""
    data, same = get_frame_jpeg(video, max(0, idx))
    headers = {"Cache-Control": "no-store",
               "X-Same-As-Prev": "" if same is None else ("1" if same else "0")}
    if not box and not (w and w > 0):
        return Response(data, media_type="image/jpeg", headers=headers)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if box:
        lab = parse_label(video)
        tid = lab["target_id"]
        for bid, (x1, y1, x2, y2) in lab["boxes"].items():
            is_target = (bid == tid)
            color = (0, 0, 255) if is_target else (0, 200, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if is_target else 2)
            tag = f"#{bid}" + (" (기준차량)" if is_target else "")
            cv2.putText(img, tag, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if w and w > 0 and img.shape[1] > w:
        scale = w / img.shape[1]
        img = cv2.resize(img, (w, int(img.shape[0] * scale)))
    return Response(_encode(img), media_type="image/jpeg", headers=headers)
