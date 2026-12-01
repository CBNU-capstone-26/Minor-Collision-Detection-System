# 주차장 물피도주 감지 웹 서비스

주차장 CCTV 영상에서 물피도주(주차된 차를 긁거나 부딪히고 떠나는 사고) 순간을 찾아 주는 웹 서비스입니다.

영상을 올리고 피해 차량을 지정하면, AI가 그 차가 부딪힌 구간을 찾아 짧은 클립으로 보여 줍니다.

## 동작 방식

1. 영상 업로드
2. 재생 화면에서 피해 차량 지정(YOLO 자동 탐지 후보에서 고르거나 직접 드래그)
3. 사고감지 실행: 분석 작업이 대기열(Redis)에 들어가고, 워커(Celery)가 3D-CNN으로 영상을 분석
4. 결과 확인: 타임라인의 빨간 구간, 사고 목록, 충돌 부위를 표시한 클립, 원본 클립 다운로드

모델은 피해 차 주변을 잘라 낸 연속 30프레임을 보고, 그 안에 충돌로 인한 흔들림이 있는지 판단합니다.

## 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 화면 | React 19, Vite |
| 백엔드 | FastAPI, SQLAlchemy |
| 분석 작업 | Celery, Redis |
| DB | MySQL 8 |
| 사고 감지 모델 | PyTorch, X3D-M 3D-CNN(Kinetics-400 사전학습 후 미세조정) |
| 차량 탐지 | YOLO11x |
| 영상 처리 | OpenCV, ffmpeg |

## 폴더 구조

```
capstone-26/
├── model/          사고 감지 모델(학습, 추론, 평가). 설정은 model/config.py
├── backend/app/    FastAPI 서버와 Celery 워커
├── ui/             React 화면
├── weights/        학습된 가중치
├── storage/        업로드 영상과 생성된 클립(자동 생성)
├── dev.sh          개발용 실행 스크립트
└── docker-compose.yml   MySQL, Redis
```

## 실행 방법 (로컬 개발)

Linux 또는 WSL2(Ubuntu) 기준입니다.

### 1. 준비물

- git, Docker(Compose 포함), Node.js 20 이상, ffmpeg, tmux
- [uv](https://docs.astral.sh/uv/) (Python 3.11 환경을 만들 때 사용)

```bash
sudo apt install -y git ffmpeg tmux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Python 환경 만들기

```bash
git clone https://github.com/CBNU-capstone-26/Minor-Collision-Detection-System.git capstone-26
cd capstone-26

uv venv --python 3.11 venv311
# PyTorch를 먼저 설치합니다. NVIDIA GPU가 있으면 cpu 대신 cu126을 씁니다.
uv pip install --python venv311 --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 torchvision==0.27.0
uv pip install --python venv311 -r requirements.txt
```

서비스 가중치는 `weights/hitandrun_x3d_261121_1915_ep026_ptY_bal_lqw_top3.pth`입니다. 차량 탐지 모델(`yolo11x.pt`)은 처음 자동 탐지를 할 때 자동으로 내려받습니다.

### 3. 실행

```bash
./dev.sh
```

DB와 Redis(docker)를 켜고, tmux 한 화면에 백엔드, 워커, 화면을 띄웁니다. 처음 실행하면 화면 패키지(npm install)도 설치합니다.

브라우저에서 http://localhost:5173 에 접속해 회원가입 후 사용합니다.

| 명령 | 설명 |
|---|---|
| `./dev.sh` | 시작(이미 켜져 있으면 그 화면으로 들어감) |
| `./dev.sh status` | 서비스와 DB, Redis 접속 상태 확인 |
| `./dev.sh stop` | 모두 종료(DB와 Redis는 켜 둠) |
| `./dev.sh restart` | 다시 시작 |
| `Ctrl+b` 다음 `d` | 서비스는 둔 채 tmux 화면에서 나오기 |

코드를 저장하면 백엔드와 워커가 자동으로 다시 시작합니다.

GPU가 없어도 CPU로 분석합니다(Intel CPU는 OpenVINO로 자동 가속). 처음 분석할 때 그 컴퓨터에 맞는 실행 방식을 한 번 검사하느라 20초쯤 더 걸립니다.

## 자주 겪는 문제

| 증상 | 해결 |
|---|---|
| 분석 요청 시 "분석 대기열에 연결하지 못했습니다" | `./dev.sh status`로 Redis 접속 확인. 안 되면 `docker compose up -d --force-recreate redis` 후 `./dev.sh restart` |
| 로그인이나 업로드가 DB 오류로 실패 | `docker compose up -d --force-recreate db` |
| 사고 클립 생성 실패 | ffmpeg 설치 확인(`ffmpeg -version`) |
| 포트 8000이나 5173을 이미 사용 중 | 따로 띄운 서버를 끄고 `./dev.sh` 다시 실행 |
