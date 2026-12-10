#!/bin/bash
# D161 diagnosis on the lent A100: one setup per call, fresh servers, controlled pairs (calib.py pair), joined by
# diag_join.py. The engine copy carries the env-gated HIMYSLOS_XFER log (diag_0001_xfer_log.patch).
# usage: [ENV=VAL ...] [EXTRA_P=...] [EXTRA_D=...] bash run_diag.sh SETUP_NAME
#        REPLAY=c0.1 ... bash run_diag.sh SETUP_NAME   (replay that slice as ref instead of the pairs)
set -uo pipefail
. ~/himyslos-gpu/env.sh
S=~/himyslos-g0m/src
W=~/himyslos-g0m
export MODEL=${MODEL:-$W/qwen7b} HIMYSLOS_XFER_LOG=1
D=~/himyslos-gpu/runs/diag/${1:?setup}
mkdir -p "$D"
exec > >(tee -a "$D/run_diag.log") 2>&1
cd "$W" && . .venv/bin/activate || exit 1
me=$(ps -o pgid= -p $$ | tr -d ' ')
echo "== diag $1 $(date -u) env: $(env | grep -E '^(SGLANG_|MC_|HIMYSLOS_)' | sort | paste -sd' ') EXTRA_P=${EXTRA_P:-} EXTRA_D=${EXTRA_D:-}"
bash "$S/preflight.sh" "$me" || exit 9
PRI=0 bash "$S/launch.sh" up "$D" || { bash "$S/launch.sh" down "$D"; exit 1; }
bash "$S/preflight.sh" "$me" $(awk '{print $2}' "$D/pids.txt") || { bash "$S/launch.sh" down "$D"; exit 9; }
if [ -n "${REPLAY:-}" ]; then
  python "$S/replay_direct.py" --slice "$S/slices/conv_t0_$REPLAY.jsonl" --arm ref --out "$D/$REPLAY"
  python "$S/diag_join.py" replay "$D/$REPLAY" "$D/p0.log" "$D/d0.log" --json "$D/$REPLAY.join.json"
else
  seed=7  # one seed per pair: a shared seed repeats prompt prefixes across pairs and the prefill's radix cache hits
  for pr in "30720 1024 0.2" "8192 8192 0.1" "1024 1024 0.05"; do
    tag=$(echo "$pr" | tr ' ' '_'); seed=$((seed + 1))
    python "$S/calib.py" pair "$D/pair_$tag.json" --seed $seed --pair $pr && \
      python "$S/diag_join.py" pair "$D/pair_$tag.json" "$D/p0.log" "$D/d0.log" --json "$D/pair_$tag.join.json"
  done
fi
bash "$S/launch.sh" down "$D"
echo "== diag $1 done $(date -u)"
