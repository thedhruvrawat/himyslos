#!/bin/bash
# E13 calibration driver, one host (docs/explore/E13_PLAN.md v0.5 sections 2 to 4; amendment A1, D498; D500, D502).
# Runs the ladder in e13_calib.py, which calls run_e13.sh for every run. Ship and run only on the PI's go.
# usage (on the node, detached):
#   HOST=host2 MODULE_SHA256=<armed hex> [RUNG_START=S1] [STEP0=0.0100] [END_UTC=2026-12-10T02:30:00+00:00] \
#     [RESUME=1] nohup setsid bash ~/himyslos-g0m/src/e13_calib.sh > ~/himyslos-gpu/e13_calib_<host>.out 2>&1 &
#   host1 needs RUNG_START = host2's current rung (it follows host2; plan section 4 step 4, N3).
# Output: ~/himyslos-gpu/runs/e13/calib_<host>/ (run dirs, calib_log.jsonl one JSON per step, calib_summary.json);
# slices in ~/himyslos-g0m/slices_e13/<host>/ (cut on the node by make_slice.py, sha256 logged per slice).
# Exit: 0 calibrated; 3 halted (smoke, runner exit, client crash, audit or nokey, crash; the PI decides); 4 stopped
# by the ladder (model check, ladder exhausted, host1 follower). The PI's readings (D500 Q1 to Q9, D502) are in
# e13_calib.py's header. Refuses to start while $ROOT/STOPPED exists. Arming check (N3): python e13_calib.py
# --check-rungs <host2 calib_summary.json> <host1 calib_summary.json>.
set -uo pipefail
die() { echo "== $*"; exit 2; }
HOST=${HOST-}
case $HOST in host1|host2) ;; *) die "HOST must be host1 or host2, got '$HOST'" ;; esac
[[ ${MODULE_SHA256-} =~ ^[0-9a-f]{64}$ ]] || die "MODULE_SHA256 (the armed transfer_order_e13.py hash from the PI) is required"
[ "$(hostname)" = "himyslos-e13-$HOST" ] || die "this is $(hostname), not himyslos-e13-$HOST"
RUNG_START=${RUNG_START-}
[ "$HOST" = host1 ] && [ -z "$RUNG_START" ] && die "host1 needs RUNG_START (host2's rung)"
case ${RUNG_START:-S1} in S1|S2|S3|S4) ;; *) die "RUNG_START must be S1 to S4" ;; esac
. ~/himyslos-gpu/env.sh
S=$HOME/himyslos-g0m/src
CODE=${CODE:-$HOME/himyslos-gpu/code}
ROOT=$HOME/himyslos-gpu/runs/e13/calib_$HOST
for f in run_e13.sh e13_calib.py e13_replay.py e13_audit.py e5c_calib.py e5_pilot.py e9s_score.py replay_direct.py launch.sh; do
  [ -f "$S/$f" ] || die "no $S/$f"
done
[ -f "$CODE/traces/processed/mooncake_toolagent.parquet" ] || die "no checked parquet under $CODE"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "a GPU process is running"
[ -e "$ROOT/STOPPED" ] && die "$ROOT/STOPPED exists: run_e13.sh halted; the PI moves it aside after deciding (D502 B2)"
if [ -e "$ROOT" ] && [ "${RESUME-}" != 1 ]; then die "$ROOT exists; set RESUME=1 to continue it (complete runs are skipped)"; fi
cd "$HOME/himyslos-g0m" && . .venv/bin/activate || die "no venv"
echo "== e13_calib $HOST start $(date -u) rung ${RUNG_START:-S1} code $(cat "$CODE/CODE_SOURCE" 2>/dev/null)"
HOST=$HOST RUNG_START=${RUNG_START:-S1} CODE=$CODE CODE_SRC=$(cat "$CODE/CODE_SOURCE" 2>/dev/null) \
  python "$S/e13_calib.py"
rc=$?
echo "== e13_calib $HOST exit $rc $(date -u)"
exit $rc
