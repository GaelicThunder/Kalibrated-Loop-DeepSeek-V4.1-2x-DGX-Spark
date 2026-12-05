#!/usr/bin/env bash
# stop.sh — stop the Kalibrated Loop on both Sparks and save each rank's log.
# Mirrors the Mia AI Lab two-Spark recipe's top-level interface.
# Environment variables override deploy/loop.env (same precedence as the Mia recipe).
set -euo pipefail
cd "$(dirname "$0")"
[ -f deploy/loop.env ] ||
  { echo "missing deploy/loop.env; copy deploy/loop.env.example to deploy/loop.env and edit it" >&2; exit 1; }
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN=1: would stop both ranks (each rank's log is saved first)"
  exit 0
fi
exec ./deploy/serve-loop.sh stop
