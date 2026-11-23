#!/usr/bin/env bash
# 개발용 서비스를 한 번에 켜고 끕니다. tmux 세션 하나에 백엔드, 워커, UI를 칸 3개로 띄웁니다.
#
#   ./dev.sh            서비스 시작(이미 떠 있으면 그 화면으로 들어감)
#   ./dev.sh stop       서비스 모두 종료
#   ./dev.sh restart    종료 후 다시 시작
#   ./dev.sh status     상태 확인
#   ./dev.sh attach     떠 있는 화면으로 들어가기
#
# 코드를 저장하면 자동으로 반영됩니다(껐다 켤 필요 없음).
#   백엔드: backend/app의 .py를 저장하면 uvicorn --reload가 다시 시작합니다.
#   워커: backend/app, model의 .py를 저장하면 watchfiles가 다시 시작합니다.
#         분석이 돌던 중이면 그 분석은 중단됩니다('서버 재시작으로 중단'으로 표시되며 다시 실행할 수 있습니다).
#   UI: Vite가 저장 즉시 반영합니다.
#
# tmux 조작: Ctrl+b 후 방향키는 칸 이동, Ctrl+b d는 화면에서 나오기(서비스는 계속 돕니다),
#            Ctrl+b [는 로그 위로 스크롤(q로 종료)입니다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="capstone"
PY="$ROOT/venv311/bin"
BACKEND_PORT=8000
UI_PORT=5173

log() { printf '\033[1;36m[dev]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[dev]\033[0m %s\n' "$*" >&2; }

port_in_use() { ss -ltn "sport = :$1" 2>/dev/null | grep -q LISTEN; }

# docker-compose.yml에서 이 컴퓨터에 열어 둔 DB와 Redis 포트입니다.
DB_PORT=3306
REDIS_PORT=6379

# 이 컴퓨터의 포트에 실제로 접속되는지 봅니다(2초 안).
port_open() { timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$1" 2>/dev/null; }

# DB와 Redis에 실제로 접속되는지 확인하고, 안 되면 고치는 명령을 알려 줍니다. 모두 되면 0을 돌려줍니다.
# 컨테이너가 켜져 있어도 도커 네트워크에서 빠지면 포트가 열리지 않아 컨테이너 상태만으로는 알 수 없습니다.
check_db_redis() {
  local bad=0 name port svc
  for item in "DB:$DB_PORT:db" "Redis:$REDIS_PORT:redis"; do
    IFS=: read -r name port svc <<<"$item"
    if port_open "$port"; then
      log "$name 접속 확인(127.0.0.1:$port)"
    else
      err "$name에 접속되지 않습니다(127.0.0.1:$port). 컨테이너가 도커 네트워크에서 빠졌을 수 있습니다."
      err "  고치기: docker compose up -d --force-recreate $svc   (데이터는 볼륨에 그대로 남습니다)"
      bad=1
    fi
  done
  return $bad
}

# 워커 감싸개입니다. watchfiles가 다시 시작하려고 보내는 SIGINT를 Celery의 즉시 종료(SIGQUIT)로 바꿔 전달합니다.
# SIGINT를 그대로 받으면 Celery는 진행 중 분석이 끝날 때까지 기다리는 정상 종료를 해서, 코드를 고쳐도 반영이 늦고
# 강제 종료 때 하위 프로세스가 남을 수 있습니다.
#
# 저장을 연달아 하면 두 번째 SIGINT가 감싸개가 막 뜬 사이에 와서 Celery가 고아 프로세스로 남을 수 있습니다.
# 그러면 이전 코드의 워커가 분석을 나눠 받습니다. 그래서 신호 처리를 Celery를 띄우기 전에 걸고,
# 띄울 때 남아 있는 이 프로젝트의 워커를 먼저 정리합니다.
run_worker() {
  cd "$ROOT/backend"
  local pid=""
  local pattern="$PY/celery -A app.worker worker"
  # Celery를 띄우기 전이면 그냥 끝내고, 띄운 뒤면 즉시 종료(QUIT)를 전하고 끝날 때까지 기다립니다.
  # Celery는 막 뜨는 중에는 QUIT를 무시하므로 5초 안에 끝나지 않으면 강제 종료합니다(하위 프로세스 포함).
  trap 'if [ -n "$pid" ]; then kill -QUIT "$pid" 2>/dev/null || true; ( sleep 5; pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null ) & else exit 0; fi' INT TERM
  if pgrep -f "$pattern" >/dev/null; then
    echo "[dev] 남아 있던 워커를 정리합니다: $(pgrep -f "$pattern" | tr '\n' ' ')"
    pkill -QUIT -f "$pattern" || true
    sleep 2
    pkill -KILL -f "$pattern" || true
  fi
  "$PY/celery" -A app.worker worker --concurrency=1 --loglevel=info &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    wait "$pid" || true
  done
}

start() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    log "이미 실행 중입니다 — 화면으로 들어갑니다 (나오기: Ctrl+b d)"
    exec tmux attach -t "$SESSION"
  fi

  # 준비물을 확인합니다.
  [[ -x "$PY/python" ]] || { err "venv311 이 없습니다. CLAUDE.md 의 '실행 방법 0)' 으로 먼저 만드세요."; exit 1; }
  for p in "$BACKEND_PORT" "$UI_PORT"; do
    if port_in_use "$p"; then
      err "포트 $p 를 이미 다른 프로그램이 쓰고 있습니다(예전에 따로 띄운 서버?). 먼저 끄고 다시 실행하세요."
      exit 1
    fi
  done
  if [[ ! -d "$ROOT/ui/node_modules" ]]; then
    log "ui/node_modules 가 없어 npm install 을 먼저 실행합니다"
    (cd "$ROOT/ui" && npm install)
  fi

  # DB와 Redis입니다(docker-compose에 restart: unless-stopped가 있어 보통 이미 떠 있습니다).
  log "DB·Redis 확인"
  if ! (cd "$ROOT" && docker compose up -d db redis); then
    err "docker compose 실행 실패 — Docker Desktop 이 켜져 있는지 확인하세요."
    exit 1
  fi
  # 막 켠 컨테이너는 포트가 열리기까지 잠깐 걸릴 수 있어 최대 10초 기다린 뒤 확인합니다.
  for _ in $(seq 1 10); do
    port_open "$DB_PORT" && port_open "$REDIS_PORT" && break
    sleep 1
  done
  check_db_redis || err "DB나 Redis에 접속되지 않아 로그인이나 분석 요청이 실패할 수 있습니다. 위 명령으로 고친 뒤 ./dev.sh restart 를 실행하세요."

  log "tmux 세션 '$SESSION' 에 백엔드·워커·UI 를 띄웁니다"
  tmux new-session -d -s "$SESSION" -n services -c "$ROOT/backend" \
    "$PY/python -m uvicorn app.main:app --port $BACKEND_PORT --reload --reload-dir app"
  # 프로그램이 죽어도 칸을 닫지 않아 오류 로그를 볼 수 있게 합니다.
  tmux set-option -t "$SESSION" remain-on-exit on
  tmux set-option -t "$SESSION" pane-border-status top
  tmux set-option -t "$SESSION" mouse on
  tmux select-pane -t "$SESSION:services.0" -T "백엔드 :$BACKEND_PORT (자동 재시작)"

  tmux split-window -v -t "$SESSION:services" -c "$ROOT/backend" \
    "$PY/watchfiles --filter python --sigint-timeout 15 '$ROOT/dev.sh _worker' app ../model"
  tmux select-pane -t "$SESSION:services.1" -T "Celery 워커 (자동 재시작)"

  tmux split-window -v -t "$SESSION:services" -c "$ROOT/ui" "npm run dev -- --port $UI_PORT --strictPort"
  tmux select-pane -t "$SESSION:services.2" -T "UI :$UI_PORT"
  tmux select-layout -t "$SESSION:services" even-vertical

  log "실행 완료 — UI: http://localhost:$UI_PORT · 백엔드: http://localhost:$BACKEND_PORT/docs"
  log "끄기: ./dev.sh stop · 화면에서 나오기: Ctrl+b d"
  if [[ -t 1 ]]; then
    exec tmux attach -t "$SESSION"
  fi
}

stop() {
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    log "실행 중인 서비스가 없습니다"
    return 0
  fi
  log "서비스 종료 중…"
  # 각 칸에 Ctrl+C를 보내 정상 종료를 시도하고, 끝나기를 잠깐 기다린 뒤 세션을 닫습니다.
  for pane in $(tmux list-panes -t "$SESSION" -F '#{pane_id}'); do
    tmux send-keys -t "$pane" C-c 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    alive=$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' 2>/dev/null | grep -c 0 || true)
    [[ "$alive" == "0" ]] && break
    sleep 0.5
  done
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  log "종료했습니다 (DB·Redis 는 계속 켜 둡니다 — 끄려면: docker compose stop)"
}

status() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    log "tmux 세션 '$SESSION' 실행 중"
    tmux list-panes -t "$SESSION" -F '  · #{pane_title} — #{?pane_dead,종료됨,동작 중}'
  else
    log "tmux 세션 없음(서비스 꺼짐)"
  fi
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:$BACKEND_PORT/docs" || true)
  log "백엔드 응답: ${code:-없음}"
  (cd "$ROOT" && docker compose ps --format '  · {{.Service}}: {{.State}}' db redis 2>/dev/null) || true
  check_db_redis || true
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; start ;;
  status)  status ;;
  attach)  exec tmux attach -t "$SESSION" ;;
  _worker) run_worker ;;   # 내부용: watchfiles가 워커를 띄울 때 씁니다.
  *) echo "사용법: ./dev.sh [start|stop|restart|status|attach]"; exit 1 ;;
esac
