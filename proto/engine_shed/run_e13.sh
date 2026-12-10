#!/bin/bash
# E13 runner (docs/explore/E13_PLAN.md v0.5 and amendment A1; HOT_FIRST_DESIGN section 4; D487 to D498). A copy of
# run_e5.sh's run and calib paths, with E13's arms only. One fresh server pair per item, the patched tree via PYTHONPATH.
# usage: HOST=host2 DECODE_STEP=s MODULE_SHA256=hex RUNG=S1..S4 PF_MEM=f DF_MEM=f [EWMA_INIT=bps] [R_OPT=bps] \
#        [DEMOTE_RATE=ewma|ropt] [MODEL=dir] bash run_e13.sh RUN ITEM...
#   run:ARM:NAME[:SL[:LIMIT]]  replay slice SL with ARM's server settings (first LIMIT rows)
#   calib:NAME:SL:N            alone runs (E9's D270 procedure): fifo servers, replay_direct.py --alone N
# Arms (server SGLANG_TRANSFER_ORDER, late-tier order, cap G, rate source; the client's --transfer-order):
#   fifo         fifo                                       (EWMA_INIT if set: logged only)   client fifo + keys
#   srpt_cap     srpt_cap                                   (EWMA_INIT if set: logged only)   client edf
#   hf           hot_first                                  EWMA_INIT, required               client edf
#   demote_arr   mh_scav  arrival     inf                   EWMA_INIT, required (tuning)      client mh
#   demote_ropt  mh_scav  arrival     inf                   R_OPT, required; EWMA_INIT if set  client mh
#   demote       mh_scav  arrival     inf                   DEMOTE_RATE                       client mh
#   cascade      mh_scav  least_late  inf                   DEMOTE_RATE                       client mh
#   niyama       mh_scav  edf         inf                   DEMOTE_RATE                       client mh
#   capdrop      mh_scav  arrival     2                     DEMOTE_RATE                       client mh
# DEMOTE_RATE (the c3/c4 tuning winner, D493 W4) is ewma (EWMA_INIT only) or ropt (R_OPT, plus EWMA_INIT when set, as
# E9 ran mh_reorder; the fixed rate takes precedence in the module, D498). Every arm sends the order keys (D498 B1;
# they never change FIFO's picks). The client gets edf or mh so that its keys check holds; the server's config line
# names the real order. Every run item's client closes open legs at last arrival + 4 x max budget (--close-budgets 4,
# amendment A1, D498 B2).
# After each run item (fail closed, D498): the nokey check (every window line's nokey= must be 0) and, for the audited
# orders (hot_first, srpt_cap, mh_scav), e13_audit.py on p0.log, writing e13_audit.json. A nokey > 0, an audit
# mismatch, a missing audit file, or an audit with zero picks on an audited arm (D501 D2) stops the runner (exit 3,
# $RUN/STOPPED); the PI decides. Only when every check passes and replay_exit.txt is 0 does the item write
# e13_pass.txt (D501 D1, SD3); a calib item writes it when its replay ends with exit 0. A replay exit other than 0
# is an infrastructure failure: one moves on (no marker; its rerun goes at the end of the queue, section 9), two
# items in a row stop the runner (exit 3, $RUN/STOPPED).
# Re-entry after a K update (D496): an item whose run dir is complete (e13_arm.json of the same arm, replay_exit.txt,
# replay/requests.jsonl and e13_pass.txt) is skipped; a run dir that exists but is not complete, a halted run
# included, is refused before any launch (it is never deleted).
# Before any launch it refuses: a HOST other than host1 or host2; a missing or non-numeric DECODE_STEP; THR set;
# SGLANG_TIMEOUT_KEEP_ALIVE other than 60 (D506 addendum 2; recorded in provenance.txt and e13_arm.json);
# RUNG not S1 to S4; PF_MEM or DF_MEM not a fraction in (0, 1); no e13_audit.py beside the script;
# an unknown arm or kind; a NAME not ending in _ARM (optionally _r<k>, a rerun, or _rep<k>, a repeat, D501 SN4);
# a missing rate; DEMOTE_RATE missing for an arm
# that needs it; a TREE whose transfer_order.py sha256 is not MODULE_SHA256 (the armed hash).
# Every run dir gets provenance.txt (as run_e5.sh, plus an E13 line) and e13_arm.json, which the scorer reads to tell
# the arms apart (cascade, niyama, capdrop and the demote forms all log order=mh_scav).
# preflight.sh runs before each launch and each replay; a foreign process stops everything (exit 9).
set -uo pipefail
. ~/himyslos-gpu/env.sh
S=${S:-$HOME/himyslos-g0m/src}
W=${W:-$HOME/himyslos-g0m}
TREE=${TREE:-$HOME/himyslos-gpu/engine/sglang_e13}
export MODEL=${MODEL:-$W/qwen3b}
HOST=${HOST-}
DECODE_STEP=${DECODE_STEP-}
MODULE_SHA256=${MODULE_SHA256-}
EWMA_INIT=${EWMA_INIT-}
R_OPT=${R_OPT-}
DEMOTE_RATE=${DEMOTE_RATE-}
RUNG=${RUNG-}
THR=${THR-}
PF_MEM=${PF_MEM-}
DF_MEM=${DF_MEM-}
CLOSE_BUDGETS=4  # amendment A1 (D498 B2): close at last arrival + 4 x max budget (40 s)
export TRANSPORT=tcp
MODULE=$TREE/sglang/srt/disaggregation/transfer_order.py
die() { echo "== $*"; exit 2; }

case $HOST in host1|host2) ;; *) die "HOST must be host1 or host2, got '$HOST'" ;; esac
[[ $DECODE_STEP =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "DECODE_STEP must be the host's measured step in seconds, got '$DECODE_STEP'"
[ -z "$THR" ] || die "E13 runs without a throttle: THR must be empty, got '$THR'"
[ "${SGLANG_TIMEOUT_KEEP_ALIVE-}" = 60 ] \
  || die "SGLANG_TIMEOUT_KEEP_ALIVE must be 60 (D506 addendum 2), got '${SGLANG_TIMEOUT_KEEP_ALIVE-unset}'"
case $RUNG in S1|S2|S3|S4) ;; *) die "RUNG must be S1, S2, S3 or S4 (plan section 2), got '$RUNG'" ;; esac
for v in PF_MEM DF_MEM; do
  [[ ${!v} =~ ^0?\.[0-9]+$ ]] || die "$v must be the rung's memory fraction in (0, 1), got '${!v}'"
done
[ -f "$S/e13_audit.py" ] || die "no $S/e13_audit.py (the audit runs after each run, D498)"
[ -n "$MODULE_SHA256" ] || die "MODULE_SHA256 (the armed transfer_order_e13.py hash) is required"
[ -f "$MODULE" ] || die "no $MODULE (build TREE with patches_1b38828_e13)"
got=$(sha256sum "$MODULE" | cut -c1-64)
[ "$got" = "$MODULE_SHA256" ] || die "TREE's transfer_order.py is $got, not the armed $MODULE_SHA256"
[ $# -ge 2 ] || die "usage: run_e13.sh RUN ITEM..."

# arm -> "order scav_order scav_g rate client" (rate: ewma, ropt, demote, opt = EWMA_INIT if set)
spec() {
  case $1 in
    fifo) echo "fifo - - opt fifo" ;;
    srpt_cap) echo "srpt_cap - - opt edf" ;;
    hf) echo "hot_first - - ewma edf" ;;
    demote_arr) echo "mh_scav arrival inf ewma mh" ;;
    demote_ropt) echo "mh_scav arrival inf ropt mh" ;;
    demote) echo "mh_scav arrival inf demote mh" ;;
    cascade) echo "mh_scav least_late inf demote mh" ;;
    niyama) echo "mh_scav edf inf demote mh" ;;
    capdrop) echo "mh_scav arrival 2 demote mh" ;;
    *) return 1 ;;
  esac
}
rate_of() {  # rate class -> "ewma_init mh_rate source"
  local r=$1
  [ "$r" = demote ] && r=$DEMOTE_RATE
  case $r in
    ewma) echo "$EWMA_INIT - ewma" ;;
    ropt) echo "${EWMA_INIT:--} $R_OPT ropt" ;;
    opt) echo "${EWMA_INIT:--} - -" ;;
  esac
}
RUN=~/himyslos-gpu/runs/e13/${1:?run name}
declare -A SKIP
complete() {  # dir arm: the run dir holds a finished run of this arm that passed its post-run checks (D501 D1)
  [ -f "$1/e13_pass.txt" ] && [ -f "$1/e13_arm.json" ] && [ -f "$1/replay_exit.txt" ] \
    && [ -f "$1/replay/requests.jsonl" ] && grep -q "\"arm\": \"$2\"" "$1/e13_arm.json"
}
for item in "${@:2}"; do  # every refusal before anything launches
  IFS=: read -r kind arm name _ <<< "$item"
  [ "$kind" = calib ] && { name=$arm; arm=calib; }
  if [ -n "${name-}" ] && [ -e "$RUN/$name" ]; then
    complete "$RUN/$name" "$arm" || die "$item: $RUN/$name exists but is not a complete $arm run (left as is; the PI decides)"
    SKIP[$name]=1
  fi
  case $kind in
    run)
      sp=$(spec "$arm") || die "$item: unknown arm '$arm'"
      read -r _o _so _sg rate _c <<< "$sp"
      [[ $name =~ ^e13_[A-Za-z0-9._]+_${arm}(_r[0-9]+|_rep[0-9]+)?$ ]] \
        || die "$item: NAME must be e13_<...>_${arm}[_r<k>|_rep<k>]"
      if [ "$rate" = demote ]; then
        case $DEMOTE_RATE in ewma|ropt) ;; *) die "$item needs DEMOTE_RATE ewma or ropt (the tuning winner, D493 W4)" ;; esac
        rate=$DEMOTE_RATE
      fi
      [ "$rate" = ewma ] && { [[ $EWMA_INIT =~ ^[0-9.eE+]+$ ]] || die "$item needs EWMA_INIT (the host's prior, bytes/s)"; }
      [ "$rate" = ropt ] && { [[ $R_OPT =~ ^[0-9.eE+]+$ ]] || die "$item needs R_OPT (the host's alone rate, bytes/s)"; } ;;
    calib)
      IFS=: read -r _k cname csl cn _ <<< "$item"
      [[ ${cn-} =~ ^[0-9]+$ && -n ${cname-} && -n ${csl-} ]] || die "$item: calib needs NAME:SL:N" ;;
    *) die "$item: unknown kind (run or calib)" ;;
  esac
done

shift
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run_e13.log") 2>&1
cd "$W" && . .venv/bin/activate || exit 1
me=$(ps -o pgid= -p $$ | tr -d ' ')
echo "== E13 $RUN $(date -u) HOST=$HOST items: $* DECODE_STEP=$DECODE_STEP EWMA_INIT=${EWMA_INIT:-unset} R_OPT=${R_OPT:-unset} DEMOTE_RATE=${DEMOTE_RATE:-unset} MODEL=$MODEL PF_MEM=$PF_MEM DF_MEM=$DF_MEM RUNG=$RUNG CLOSE_BUDGETS=$CLOSE_BUDGETS TREE=$TREE pgid $me"
cp "$S/PROVENANCE" "$RUN/" 2>/dev/null

now() { date +%s.%N; }
slice_of() { case ${1:-} in /*) echo "$1" ;; *) echo "$S/e13/$1" ;; esac; }
tree_info() {
  local t=$1
  echo "== tree $t"
  cat "$t/BUILD_INFO" 2>/dev/null || echo "no BUILD_INFO"
  (cd "$t" && sha256sum sglang/srt/disaggregation/transfer_order.py sglang/srt/disaggregation/mooncake/conn.py \
     sglang/srt/disaggregation/prefill.py sglang/srt/disaggregation/decode.py 2>/dev/null)
  echo "all .py files: $(cd "$t" && find sglang -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64)"
}
stamp() {  # dir slice arm order scav_order scav_g ewma_init mh_rate rate_source client
  mkdir -p "$1"
  { sha256sum "$2" "$S/run_e13.sh" "$S/replay_direct.py" "$S/launch.sh" "$S/preflight.sh" "$S/e13_audit.py"
    echo "SGLANG_TRANSFER_ORDER=$4 THR=off EWMA_INIT=${7:-unset} MH_RATE_BPS=${8:-unset} TREE=$TREE"
    echo "TRANSPORT=$TRANSPORT"
    echo "DECODE_STEP=$DECODE_STEP"
    echo "SGLANG_TIMEOUT_KEEP_ALIVE=$SGLANG_TIMEOUT_KEEP_ALIVE"
    echo "E13 ARM=$3 HOST=$HOST SCAV_ORDER=${5:-unset} SCAV_G=${6:-unset} RATE=${9:-none} CLIENT=${10} MODEL=$MODEL PF_MEM=$PF_MEM DF_MEM=$DF_MEM RUNG=$RUNG CLOSE_BUDGETS=$CLOSE_BUDGETS"
    grep -h sglang_commit "$W/versions.txt" 2>/dev/null
    tree_info "$TREE"; } > "$1/provenance.txt"
  python - "$1/e13_arm.json" "$3" "$HOST" "$(basename "$1")" "$2" "$4" "${5:-}" "${6:-}" "${7:-}" "${8:-}" \
      "$DECODE_STEP" "${9:-}" "${10}" "$MODEL" "${PF_MEM:-}" "${DF_MEM:-}" "$RUNG" "$MODULE_SHA256" \
      "$SGLANG_TIMEOUT_KEEP_ALIVE" <<'EOF'
import hashlib, json, sys
a = sys.argv[1:]
keys = ("arm", "host", "name", "slice", "order", "scav_order", "scav_g", "ewma_init_bps", "mh_rate_bps",
        "decode_step_s", "rate_source", "client_order", "model", "pf_mem", "df_mem", "rung", "module_sha256",
        "keep_alive_s")
d = dict(zip(keys, a[1:], strict=True))
d["slice_sha256"] = hashlib.sha256(open(d["slice"], "rb").read()).hexdigest()
json.dump(d, open(a[0], "w"), indent=1, sort_keys=True)
EOF
}
pre() {
  local ours
  ours=$(awk '{print $2}' "$RUN"/*/pids.txt 2>/dev/null | paste -sd' ')
  bash "$S/preflight.sh" "$me" $ours || { echo "== FOREIGN process: stop" | tee "$RUN/STOPPED"; down_all; exit 9; }
}
down_all() { for f in "$RUN"/*/pids.txt; do [ -f "$f" ] && bash "$S/launch.sh" down "$(dirname "$f")"; done; }
up() {  # dir order ewma_init mh_rate scav_order scav_g
  local d=$1 ta; pre; ta=$(now)
  env PYTHONPATH="$TREE" MC_TCP_SLICE_SIZE=67108864 PF_MEM="$PF_MEM" DF_MEM="$DF_MEM" SGLANG_TRANSFER_ORDER="$2" \
      SGLANG_TRANSFER_ORDER_THROTTLE_BPS= SGLANG_TRANSFER_ORDER_DECODE_STEP_S="$DECODE_STEP" \
      SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS="$3" SGLANG_TRANSFER_ORDER_MH_RATE_BPS="$4" \
      SGLANG_TRANSFER_ORDER_SCAV_ORDER="$5" SGLANG_TRANSFER_ORDER_SCAV_G="$6" \
      bash "$S/launch.sh" up "$d" || { echo "== launch failed: $d"; down_all; exit 1; }
  echo "{\"launch_start\": $ta, \"up\": $(now)}" > "$d/timing_up.json"
  PYTHONPATH="$TREE" python -c 'import sglang, sglang.srt.disaggregation.transfer_order as t; print(sglang.__file__, t.__file__)' \
    > "$d/import_path.txt"
  grep -q "^$TREE" "$d/import_path.txt" || { echo "== not the patched tree: $(cat "$d/import_path.txt")"; down_all; exit 1; }
  grep -m1 "TRANSFER_ORDER config" "$d/p0.log" || { echo "== no TRANSFER_ORDER config line in p0.log"; down_all; exit 1; }
}
down() {
  local tb; tb=$(now)
  bash "$S/launch.sh" down "$1"
  echo "{\"down_start\": $tb, \"down_end\": $(now)}" > "$1/timing_down.json"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader > "$1/gpu_after_down.txt"
}
replay() {  # dir slice client [extra args...]
  local d=$1 sl=$2 client=$3 tr rc; shift 3
  pre; tr=$(now)
  python "$S/replay_direct.py" --slice "$sl" --arm fifo --transfer-order "$client" --out "$d/replay" "$@"
  rc=$?; echo "$rc" > "$d/replay_exit.txt"
  echo "== $(basename "$d") exit $rc $(date -u)"
  echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
  pre; down "$d"
}
halt() { echo "== HALT: $*" | tee -a "$RUN/STOPPED"; down_all; exit 3; }
post_check() {  # dir order scav_order scav_g: fail closed (D498)
  local d=$1 nk
  nk=$(grep -o 'TRANSFER_ORDER window .*nokey=[0-9]*' "$d/p0.log" 2>/dev/null | grep -o 'nokey=[0-9]*' \
       | cut -d= -f2 | awk '{s += $1} END {print s + 0}')
  echo "$nk" > "$d/e13_nokey.txt"
  [ "$nk" = 0 ] || halt "$(basename "$d"): nokey $nk > 0 (plan section 9)"
  case $2 in hot_first|srpt_cap|mh_scav) ;; *) return 0 ;; esac
  local so=(); [ -n "$3" ] && so=(--scav-order "$3" --scav-g "$4")
  python "$S/e13_audit.py" "$d/p0.log" --step "$DECODE_STEP" "${so[@]}" --json "$d/e13_audit.json" \
    > "$d/e13_audit.out" 2>&1
  local rc=$?
  [ -f "$d/e13_audit.json" ] || halt "$(basename "$d"): no e13_audit.json (audit exit $rc)"
  [ "$rc" = 0 ] || halt "$(basename "$d"): order audit mismatch (exit $rc; $d/e13_audit.out)"
  local n
  n=$(python -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["audited"]))' "$d/e13_audit.json" 2>/dev/null)
  [[ $n =~ ^[0-9]+$ && $n -gt 0 ]] || halt "$(basename "$d"): the audit checked no picks (audited=${n:-?}, D501 D2)"
}
FAILS=0  # consecutive items whose replay exited non-zero (skipped items do not count either way)
passed() {  # D501 D1: written only after every post-run check passed, and only when the replay exited 0 (SD3)
  local rc; rc=$(cat "$1/replay_exit.txt" 2>/dev/null)
  if [ "$rc" = 0 ]; then date -u +%FT%TZ > "$1/e13_pass.txt"; FAILS=0; return 0; fi
  FAILS=$((FAILS + 1))
  echo "== no pass marker for $(basename "$1"): replay exit ${rc:-missing} (re-entry refuses it; the PI decides)"
  # plan's halt rule: two infrastructure failures in a row halt the host; one moves on (its rerun goes at the end)
  [ "$FAILS" -lt 2 ] || halt "$(basename "$1"): second consecutive replay exit other than 0 (infrastructure halt)"
}

for item in "$@"; do
  IFS=: read -r kind a b c e <<< "$item"
  case $kind in
    run)
      arm=$a; name=$b; d=$RUN/$name; sl=$(slice_of "${c:-}")
      [ -n "${SKIP[$name]-}" ] && { echo "== skip $name: already run (D496)"; continue; }
      [ -f "$sl" ] || { echo "== no slice $sl"; down_all; exit 2; }
      read -r order so sg rate client <<< "$(spec "$arm")"
      read -r ewma mhr src <<< "$(rate_of "$rate")"
      [ "$so" = - ] && so=""; [ "$sg" = - ] && sg=""; [ "$ewma" = - ] && ewma=""; [ "$mhr" = - ] && mhr=""
      [ "$src" = - ] && src=""
      lim=(); [ -n "${e:-}" ] && lim=(--limit "$e")
      stamp "$d" "$sl" "$arm" "$order" "$so" "$sg" "$ewma" "$mhr" "$src" "$client"
      up "$d" "$order" "$ewma" "$mhr" "$so" "$sg"
      replay "$d" "$sl" "$client" --order-keys --close-budgets "$CLOSE_BUDGETS" "${lim[@]}"
      post_check "$d" "$order" "$so" "$sg"
      passed "$d" ;;
    calib)
      name=$a; d=$RUN/$name; sl=$(slice_of "${b:-}"); n=${c:?calib needs N}
      [ -n "${SKIP[$name]-}" ] && { echo "== skip $name: already run (D496)"; continue; }
      [ -f "$sl" ] || { echo "== no slice $sl"; down_all; exit 2; }
      stamp "$d" "$sl" calib fifo "" "" "$EWMA_INIT" "" "" fifo
      up "$d" fifo "$EWMA_INIT" "" "" ""
      replay "$d" "$sl" fifo --alone "$n" --alone-idle-s 5
      passed "$d" ;;
  esac
done
echo "== E13 done $(date -u)"
