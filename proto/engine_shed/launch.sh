#!/bin/bash
# One prefill and one decode on GPU 0 over Mooncake TCP (DESIGN_ENGINE_SHED 1 and 9, runner R): launch_twin.sh
# generalized to a model, memory fractions, an optional decode pool cap and the priority flags. Stock engine only
# (no SHED mode yet). Ports as the twin: prefill HTTP 31000, bootstrap 32000; decode HTTP 31100.
#
# usage: MODEL=DIR [PF_MEM=0.40] [DF_MEM=0.80] [POOL=tokens] [PRI=0|1] [EXTRA_P=...] [EXTRA_D=...] \
#          bash launch.sh up LOGDIR
#        bash launch.sh down LOGDIR      SIGTERM then SIGKILL every recorded process group
# POOL unset: the decode pool is uncapped (SGLang sizes it from DF_MEM). PRI=1: --enable-priority-scheduling
# --schedule-low-priority-values-first --disable-priority-preemption on both servers. CUDA graphs: SGLang's defaults
# on both servers (the plan: decode graphs on, prefill as default). Prefill starts first; the decode sees what is left.
# --enable-metrics on both (observability only): at 1b38828 a request's forward_entry_time and prefill_finished_time
# reach its meta_info only with metrics on (output_streamer.py, req_time_stats.to_output_time_stats); it also serves
# /metrics for the scraper (E0, 2026-11-26).
# Source ~/himyslos-gpu/env.sh first (caches under ~/himyslos-gpu/cache).
set -uo pipefail
W=~/himyslos-g0m
cd "$W" || exit 1
. .venv/bin/activate
# TRANSPORT (docs/explore/COPY_STALL_TEST_PLAN.md 3.2): tcp (default, the testbed's Mooncake TCP, unchanged) or
# nvlink_intra (Mooncake's intra-node CUDA IPC transport: MC_FORCE_TCP unset, MC_INTRANODE_NVLINK installs it, the
# protocol selects its allocator, SGLang puts the metadata buffers on the GPU). TRANSPORT itself never reaches the servers.
CS_TRANSPORT=${TRANSPORT:-tcp}; unset TRANSPORT
case $CS_TRANSPORT in
  tcp) unset MC_INTRANODE_NVLINK SGLANG_MOONCAKE_CUSTOM_MEM_POOL  # a caller's I2 settings never reach a TCP run
    export MOONCAKE_PROTOCOL=tcp MC_FORCE_TCP=1 SGLANG_BUILD_RUST_EXTS=none ;;
  nvlink_intra) unset MC_FORCE_TCP
    export MOONCAKE_PROTOCOL=nvlink_intra MC_INTRANODE_NVLINK=1 SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK \
      SGLANG_BUILD_RUST_EXTS=none ;;
  *) echo "unknown TRANSPORT=$CS_TRANSPORT (tcp or nvlink_intra)"; exit 2 ;;
esac
CR=$W/.venv/lib/python3.12/site-packages/nvidia/cu13/lib  # Mooncake cuda13 wheel needs libcudart.so.13 (E0)
[ -d "$CR" ] || { echo "no $CR"; exit 1; }
export LD_LIBRARY_PATH=$CR:${LD_LIBRARY_PATH:-}
UA='himyslos-gate0-twin/1'
PF_MEM=${PF_MEM:-0.40}
DF_MEM=${DF_MEM:-0.80}
PRI=${PRI:-0}

down() {
  local f=$1/pids.txt
  [ -f "$f" ] || return 0
  while read -r name pgid; do kill -TERM -- "-$pgid" 2>/dev/null; done < "$f"
  sleep 8
  while read -r name pgid; do kill -KILL -- "-$pgid" 2>/dev/null && echo "== killed $name group $pgid"; done < "$f"
  : > "$f"
}

start() {  # logdir name port mem extra...
  local dir=$1 name=$2 port=$3 mem=$4; shift 4
  setsid python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$port" \
    --disaggregation-transfer-backend mooncake --mem-fraction-static "$mem" --log-level info \
    --base-gpu-id 0 --enable-request-time-stats-logging --enable-metrics "$@" > "$dir/$name.log" 2>&1 < /dev/null &
  local pid=$!
  echo "$name $pid" >> "$dir/pids.txt"   # setsid: the pid is the group id
  for _ in $(seq 1 450); do
    if curl -s -A "$UA" -m 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
      echo "== $name up after $SECONDS s"; return 0
    fi
    kill -0 "$pid" 2>/dev/null || { echo "== $name died"; tail -20 "$dir/$name.log"; return 1; }
    sleep 2
  done
  echo "== $name not up"; return 1
}

case ${1:-} in
  up)
    : "${MODEL:?set MODEL to the model directory}"
    dir=${2:?logdir}; mkdir -p "$dir"; down "$dir"; : > "$dir/pids.txt"
    pri=(); [ "$PRI" = 1 ] && pri=(--enable-priority-scheduling --schedule-low-priority-values-first \
                                   --disable-priority-preemption)
    cap=(); [ -n "${POOL:-}" ] && cap=(--max-total-tokens "$POOL")
    python -m sglang.launch_server --help > "$dir/launch_help.txt" 2>&1
    for f in --enable-request-time-stats-logging --enable-metrics "${cap[@]:0:1}" "${pri[@]}"; do
      grep -q -- "$f" "$dir/launch_help.txt" || { echo "FLAG MISSING at this commit: $f"; exit 2; }
    done
    echo "MODEL=$MODEL PF_MEM=$PF_MEM DF_MEM=$DF_MEM POOL=${POOL:-uncapped} PRI=$PRI EXTRA_P=${EXTRA_P:-}" \
         "EXTRA_D=${EXTRA_D:-}" > "$dir/launch_args.txt"
    env | grep -E '^(MC_|MOONCAKE_|SGLANG_MOONCAKE_)' | LC_ALL=C sort > "$dir/transport_env.txt"  # both transports
    [ "$CS_TRANSPORT" = tcp ] || echo "TRANSPORT=$CS_TRANSPORT MOONCAKE_PROTOCOL=$MOONCAKE_PROTOCOL" \
      "MC_INTRANODE_NVLINK=$MC_INTRANODE_NVLINK SGLANG_MOONCAKE_CUSTOM_MEM_POOL=$SGLANG_MOONCAKE_CUSTOM_MEM_POOL" \
      >> "$dir/launch_args.txt"
    # shellcheck disable=SC2086
    start "$dir" p0 31000 "$PF_MEM" --disaggregation-mode prefill --disaggregation-bootstrap-port 32000 \
      "${pri[@]}" ${EXTRA_P:-} || exit 1
    # shellcheck disable=SC2086
    start "$dir" d0 31100 "$DF_MEM" --disaggregation-mode decode "${cap[@]}" "${pri[@]}" ${EXTRA_D:-} || exit 1
    ps -o pid,pgid,cmd -g "$(awk '{print $2}' "$dir/pids.txt" | paste -sd,)" > "$dir/ps.txt" 2>&1
    grep -h -o 'max_total_num_tokens=[0-9]*.*available_gpu_mem=[0-9.]* GB' "$dir/p0.log" "$dir/d0.log"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
    echo "== all up" ;;
  down) down "${2:?logdir}" ;;
  *) echo "usage: MODEL=DIR $0 up LOGDIR | $0 down LOGDIR"; exit 2 ;;
esac
