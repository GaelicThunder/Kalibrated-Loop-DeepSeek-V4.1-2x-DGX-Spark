#!/usr/bin/env bash
# start.sh [restart|stop|status|logs|help] — Kalibrated Loop entry point.
# Mirrors the Mia AI Lab two-Spark recipe's top-level interface:
#   ./start.sh, ./start.sh restart, ./stop.sh
# Environment variables override deploy/loop.env (same precedence as the Mia recipe).
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'EOF'
usage: ./start.sh [restart|stop|status|logs|help]

  ./start.sh              start the loop server (both ranks)
  ./start.sh restart      stop it (saving logs) and start again
  ./start.sh stop         stop it (same as ./stop.sh)
  ./start.sh status       show health and container status
  ./start.sh logs         follow rank 0's container log
  ./start.sh help         this text

Environment variables override deploy/loop.env, e.g.
  PORT=9000 CONTEXT=262144 ./start.sh restart
  FOREGROUND=1 ./start.sh
EOF
}

case "${1:-}" in
  help|-h|--help) usage; exit 0 ;;
esac
[ -f deploy/loop.env ] ||
  { echo "missing deploy/loop.env; copy deploy/loop.env.example to deploy/loop.env and edit it" >&2; exit 1; }

mode=start
case "${1:-}" in
  ""|start) ;;
  restart) mode=restart ;;
  stop) exec ./stop.sh ;;
  status) exec ./deploy/serve-loop.sh status ;;
  logs) exec docker logs -f dsv41-loop ;;
  *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN=1: would ${mode} the Kalibrated Loop"
  exit 0
fi
if [ "$mode" = restart ]; then ./deploy/serve-loop.sh stop; fi
./deploy/serve-loop.sh start
if [ "${FOREGROUND:-0}" = 1 ]; then exec docker logs -f dsv41-loop; fi
