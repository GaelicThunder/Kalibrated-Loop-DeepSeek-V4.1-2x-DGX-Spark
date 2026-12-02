#!/usr/bin/env bash
# serve-loop.sh start|stop|status — Kalibrated Loop (TensorFold next7-loop v1.1, TP2 on 2x DGX Spark).
set -euo pipefail
cd "$(dirname "$0")"
. ./loop.env
NAME=dsv41-loop
W="ssh -n -o BatchMode=yes $WORKER_SSH"
base="docker run -d --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  --cap-add IPC_LOCK --device /dev/infiniband"

running() {
  docker ps --format '{{.Names}}' | grep -qx "$1" || $W "docker ps --format '{{.Names}}'" | grep -qx "$1"
}

stop() {
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "rank 0 stopped" || true
  $W "docker rm -f $NAME >/dev/null 2>&1 && echo 'rank 1 stopped' || true"
}

status() {
  curl -s -m 5 "http://127.0.0.1:$PORT/health" || echo "no answer on :$PORT"; echo
  echo "rank0: $(docker ps --filter name=$NAME --format '{{.Status}}')  rank1: $($W "docker ps --filter name=$NAME --format '{{.Status}}'")"
}

drop_caches() {
  local d="sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null || true"
  bash -c "$d"; $W "$d"
}

node_env() {
  echo "-e NCCL_SOCKET_IFNAME=$2 -e NCCL_IB_HCA=$1 -e NCCL_IB_GID_INDEX=$3 -e TF_RDMA_DEVICES=$1 -e TF_RDMA_GID_INDEX=$3"
}

start() {
  running "$NAME" && { echo "refusing: $NAME is running; stop it first" >&2; exit 1; }
  [ -x "$HEAD_NATIVE/native/bin/tensorfold-native" ] || { echo "missing $HEAD_NATIVE/native/bin/tensorfold-native" >&2; exit 1; }
  $W "test -x $WORKER_NATIVE/bin/tf-dsv41-lanes" || { echo "missing $WORKER_NATIVE/bin/tf-dsv41-lanes on worker" >&2; exit 1; }
  drop_caches

  local common="-e TF_DS_REPLAY_FLOOR=1 -e TF_DS_GRAPHS=1 -e TF_DS_HC_SIDE=1 -e TF_DS_L2_PREFETCH=1 \
    -e TF_DS_ENGRAM_AIO=1 -e TF_DS_STREAMS=$PARALLEL -e TF_TP_WORLD=2 -e TF_TP_MASTER=$HEAD_ADDR -e TF_TP_PORT=$TP_PORT \
    -e TF_DS_RANK_CACHE=/cache/tf-ds-rank -e TF_DS_KIT=/kit -e TENSORFOLD_CUDA_KERNELS=/kit/aot \
    -e TF_DS_ENGRAM=/engram -e TF_DS_TOKEN_MAP=/cache/dsv41_token_map.json \
    -e TF_DS_DEPTH=$LOOP_DEPTH -e TF_DS_LOOP_ZERO=$LOOP_ZERO -e TF_DS_LOOP_ADAPTER=/loop"
  for kv in ${EXTRA_ENV:-}; do common="$common -e $kv"; done

  local w_extra="-v $WORKER_LOOP:/loop:ro" h_extra="-v $HEAD_LOOP:/loop:ro"
  local w_args="--depth $LOOP_DEPTH --loop-adapter /loop --loop-zero $LOOP_ZERO" h_args=""
  if [ -n "${SPILL_GIB:-}" ] && [ -n "${HEAD_SPILL:-}" ] && [ -n "${WORKER_SPILL:-}" ]; then
    mkdir -p "$HEAD_SPILL"; $W "mkdir -p $WORKER_SPILL"
    w_extra="$w_extra -v $WORKER_SPILL:/spill"
    h_extra="$h_extra -v $HEAD_SPILL:/spill"
    w_args="$w_args --spill-dir /spill --spill-gib $SPILL_GIB"
    h_args="$h_args --spill-dir /spill --spill-gib $SPILL_GIB"
  fi

  $W "$base --name $NAME -v $WORKER_NATIVE:/native:ro -v $WORKER_KIT:/kit:ro -v $WORKER_MODEL:/model:ro \
    -v $WORKER_ENGRAM:/engram:ro -v $WORKER_CACHE:/cache:ro -v $WORKER_TEMPLATE:/model/chat_template.jinja:ro $w_extra \
    $common $(node_env $WORKER_HCA $WORKER_NETDEV $WORKER_GID) $IMAGE \
    /native/bin/tf-dsv41-lanes /model /cache/tf-ds-rank 1 2 $HEAD_ADDR $TP_PORT /kit --engram /engram \
    --token-map /cache/dsv41_token_map.json --pool $POOL --rdma $WORKER_HCA --graphs 1 ${GRAPH_CAP:+--graph-cap $GRAPH_CAP} --side 1 --prefetch 1 \
    --aio 1 --streams $PARALLEL $w_args" >/dev/null

  $base --name "$NAME" -v "$HEAD_NATIVE":/native:ro -v "$HEAD_KIT":/kit:ro -v "$HEAD_MODEL":/model:ro \
    -v "$HEAD_ENGRAM":/engram:ro -v "$HEAD_CACHE":/cache:ro -v "$HEAD_TEMPLATE":/model/chat_template.jinja:ro $h_extra \
    $common $(node_env "$HEAD_HCA" "$HEAD_NETDEV" "$HEAD_GID") "$IMAGE" \
    /native/native/bin/tensorfold-native serve /model --host 127.0.0.1 --port "$PORT" --name "$SERVED_NAME" \
    --context "$CONTEXT" --parallel "$PARALLEL" --thinking ${LOOP_GUARD:+--loop-guard} --max-tokens "$MAX_TOKENS" \
    --temperature 1 --top-p 0.95 --top-k 20 --backend cuda --no-update-check $h_args >/dev/null

  for _ in $(seq 1 180); do
    h=$(curl -s -m 3 "http://127.0.0.1:$PORT/health" || true)
    if echo "$h" | grep -q "$SERVED_NAME" && ! echo "$h" | grep -q '"warming": *true'; then
      # Bind CUDA context on lane_host thread so the very first post-boot request can restore from NVMe spill.
      curl -s -m 30 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1,\"temperature\":0}" >/dev/null 2>&1 || true
      status; exit 0
    fi
    docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "rank 0 stopped:"; docker logs --tail 40 "$NAME"; exit 1; }
    $W "docker ps --format '{{.Names}}'" | grep -qx "$NAME" || { echo "rank 1 stopped:"; $W "docker logs --tail 40 $NAME"; exit 1; }
    sleep 5
  done
  echo "Kalibrated Loop did not become ready in 15 min" >&2; exit 1
}

case ${1:-} in
  start) start ;; stop) stop ;; status) status ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
