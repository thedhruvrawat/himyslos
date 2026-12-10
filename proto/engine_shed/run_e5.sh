#!/bin/bash
# E5 (DESIGN_ENGINE_SHED 12) runner on the lent A100: one fresh server pair per item, patched tree via PYTHONPATH.
# usage: bash run_e5.sh RUN ITEM...
#   run:ORDER:NAME[:SL[:LIMIT]]  replay slice SL (default $SLICE) with SGLANG_TRANSFER_ORDER=ORDER (first LIMIT rows)
#   stock:NAME[:SL]              replay slice SL on the unpatched engine plus diag_0001's per-chunk log (STOCK_TREE),
#                                without order keys (stock has no 0001 field): the A/A's stock side
#   abort:GBPS                   the crafted abort check (mh, throttle GBPS, e5_abort_slice.py) with a /metrics scrape
#   calib:NAME:SL:N              E5c calibration (D252, D253): fifo, replay_direct.py --alone N (serial, 5 s idle)
#   greedy:NAME                  copy-stall greedy check (COPY_STALL_TEST_PLAN 4.5): fifo servers, then cs_greedy.py run
#                                (its exit code goes to replay_exit.txt), under either TRANSPORT
# ORDER mh_opt (E5c) runs order mh with SGLANG_TRANSFER_ORDER_MH_RATE_BPS=$R_OPT; every other arm sets it empty.
# An mh_opt item without R_OPT, or with THR, is refused before anything launches.
# E9 alternative S (DESIGN_ENGINE_SHED S.2, S.7; TREE built with patches_1b38828_e9): ORDER mh_scav runs order mh_scav
# with SGLANG_TRANSFER_ORDER_MH_RATE_BPS=$R_OPT, SGLANG_TRANSFER_ORDER_SCAV_ORDER=$SCAV_ORDER (arrival, cap, srpt or mh)
# and SGLANG_TRANSFER_ORDER_SCAV_G=$SCAV_G (1 or 2); ORDER edf_late runs order edf_late with no rate. Both are refused
# with THR, or when TREE's transfer_order.py does not know them; mh_scav also without R_OPT, SCAV_ORDER or SCAV_G.
# ORDER mh_reorder (D336 I1) is mh_scav with SGLANG_TRANSFER_ORDER_SCAV_G=inf (no cap: the module never fails a
# request), whatever SCAV_G says; it needs R_OPT and SCAV_ORDER, a TREE whose module accepts inf, and no THR. Its
# background order is SCAV_ORDER when that is arrival or srpt, and arrival when it is cap or mh, which need a cap
# (D336 ruling 3). Its provenance records SCAV_G=inf, ARM=mh_reorder and the chosen SCAV_ORDER (CHOSEN=).
# ORDER fifo_late (E9 amendment A1, D343) runs order fifo_late (fifo's pick plus the late abort at G = 0) with no rate;
# it is refused with THR or when TREE's module lacks it. ORDER fifo_mh (D344) runs order fifo_mh (fifo's pick plus
# mh_opt's walk and failures) with SGLANG_TRANSFER_ORDER_MH_RATE_BPS=$R_OPT; refused without R_OPT, with THR, or when
# TREE's module lacks it.
# ORDER fifo_cabort (step 1, docs/explore/STEP1_TCP_CABORT_PLAN.md) runs the servers at order fifo, stock FIFO through
# the patched path, and the client with --abort-at-deadline (stock POST /abort_request at the deadline minus the decode
# step below); it is refused with THR, when TREE's module lacks fifo_late (step 1's arms share E9's tree) or when
# replay_direct.py lacks the flag. Its provenance records ARM=fifo_cabort. ORDER fifo_demote (step 1; TREE built with
# patches_1b38828_s1) runs order fifo_demote (fifo's pick, late rooms demoted to a FIFO background, never failed) with
# no rate; it is refused with THR or when TREE's module lacks it; the client gets edf, as for fifo_late.
# Every other item gets the two SCAV variables empty. The client gets --transfer-order mh (mh_scav, mh_reorder,
# fifo_mh) or edf (edf_late, fifo_late, so the client's keys check holds),
# since replay_direct.py is frozen and only checks that the order keys are sent; the server's config line names the
# real order.
# A relative SL is a file under $S/e5/ (E5 v3 slices: v3/<cell>_<window>.jsonl, from e5_v3_plan.py slices).
# Environment: THR (bytes/s; empty or unset = throttle off, E5 v3; the pilots set it), EWMA_INIT (mh's EWMA prior,
# default 4.77e8, D189 item 2), R_OPT (mh_opt's fixed rate, bytes/s, from e5c_calib.py), SLICE, TREE (the patched
# tree), STOCK_TREE.
# Every patched arm: MC_TCP_SLICE_SIZE = 64 MiB, --enable-metrics (launch.sh), --order-keys, decode step 0.0100 s
# (D186; the pilots ran at 0.0102, D167). Each run directory records the slice's sha256 and the scripts' hashes.
# preflight.sh runs before each launch and each replay; a foreign process stops everything (exit 9).
set -uo pipefail
. ~/himyslos-gpu/env.sh
S=~/himyslos-g0m/src
W=~/himyslos-g0m
TREE=${TREE:-$HOME/himyslos-gpu/engine/sglang_e5}
export MODEL=${MODEL:-$W/qwen7b}
THR=${THR-}
EWMA_INIT=${EWMA_INIT-4.77e8}
R_OPT=${R_OPT-}
DECODE_STEP=${DECODE_STEP:-0.0100}  # step 1 (D388 S7): calibration's measured step; servers and client get the same
SCAV_ORDER=${SCAV_ORDER-}
SCAV_G=${SCAV_G-}
TRANSPORT=${TRANSPORT:-tcp}  # copy-stall test (COPY_STALL_TEST_PLAN 3.2): launch.sh's transport, recorded per run
case $TRANSPORT in tcp|nvlink_intra) ;; *) echo "== unknown TRANSPORT=$TRANSPORT (tcp or nvlink_intra)"; exit 2 ;; esac
if [ "$TRANSPORT" != tcp ]; then  # the stock tree and the throttled or abort items stay on the testbed's TCP
  [ -z "$THR" ] || { echo "== TRANSPORT=$TRANSPORT cannot run with THR=$THR"; exit 2; }
  for item in "$@"; do
    case $item in stock:*|abort:*) echo "== $item runs only with TRANSPORT=tcp"; exit 2 ;; esac
  done
fi
export TRANSPORT
for item in "$@"; do  # E5c: refuse an mh_opt item without R_OPT or with the throttle, before any launch
  case $item in
    run:mh_opt:*)
      [ -n "$R_OPT" ] || { echo "== $item needs R_OPT (E5c.1)"; exit 2; }
      [ -z "$THR" ] || { echo "== $item cannot run with THR=$THR (E5c.1)"; exit 2; } ;;
    run:mh_scav:*|run:edf_late:*|run:mh_reorder:*|run:fifo_late:*|run:fifo_mh:*|run:fifo_demote:*)  # E9, step 1
      [ -z "$THR" ] || { echo "== $item cannot run with THR=$THR (E9 S.7)"; exit 2; }
      o=${item#run:}; o=${o%%:*}; arm=$o; [ "$o" = mh_reorder ] && o=mh_scav
      grep -q "\"$o\"" "$TREE/sglang/srt/disaggregation/transfer_order.py" 2>/dev/null \
        || { echo "== $item: TREE=$TREE has no order $o (build it with patches_1b38828_e9)"; exit 2; }
      if [ "$o" = fifo_mh ]; then
        [ -n "$R_OPT" ] || { echo "== $item needs R_OPT (D344)"; exit 2; }
      fi
      if [ "$o" = mh_scav ]; then
        [ -n "$R_OPT" ] || { echo "== $item needs R_OPT (E9 S.1)"; exit 2; }
        case $SCAV_ORDER in arrival|cap|srpt|mh) ;; *) echo "== $item needs SCAV_ORDER in arrival|cap|srpt|mh (D334)"; exit 2 ;; esac
      fi
      if [ "$arm" = mh_scav ]; then
        case $SCAV_G in 1|2) ;; *) echo "== $item needs SCAV_G 1 or 2 (D334)"; exit 2 ;; esac
      fi
      if [ "$arm" = mh_reorder ]; then
        grep -q 'SCAV_GS = (1.0, 2.0, math.inf)' "$TREE/sglang/srt/disaggregation/transfer_order.py" \
          || { echo "== $item: TREE=$TREE does not accept SCAV_G=inf (rebuild with patches_1b38828_e9)"; exit 2; }
      fi ;;
    run:fifo_cabort:*)  # step 1
      [ -z "$THR" ] || { echo "== $item cannot run with THR=$THR (step 1)"; exit 2; }
      grep -q '"fifo_late"' "$TREE/sglang/srt/disaggregation/transfer_order.py" 2>/dev/null \
        || { echo "== $item: TREE=$TREE is not E9's tree (no fifo_late; step 1's arms share one build)"; exit 2; }
      grep -q -- '--abort-at-deadline' "$S/replay_direct.py" 2>/dev/null \
        || { echo "== $item: $S/replay_direct.py has no --abort-at-deadline"; exit 2; } ;;
  esac
done
STOCK_TREE=${STOCK_TREE:-$HOME/himyslos-gpu/engine/sglang_stock_diag}
SLICE=${SLICE:-$S/e5/conv_t0w_c0.1.jsonl}
UA='himyslos-gate0-twin/1'
RUN=~/himyslos-gpu/runs/e5/${1:?run name}; shift
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run_e5.log") 2>&1
cd "$W" && . .venv/bin/activate || exit 1
me=$(ps -o pgid= -p $$ | tr -d ' ')
echo "== E5 $RUN $(date -u) items: $* TRANSPORT=$TRANSPORT THR=${THR:-off} EWMA_INIT=$EWMA_INIT R_OPT=${R_OPT:-unset} SLICE=$SLICE TREE=$TREE pgid $me"
cp "$S/PROVENANCE" "$RUN/" 2>/dev/null

now() { date +%s.%N; }
slice_of() { case ${1:-} in "") echo "$SLICE" ;; /*) echo "$1" ;; *) echo "$S/e5/$1" ;; esac; }
tree_info() {  # tree: what was built into it (BUILD_INFO from e5_build_tree.sh), its key files, a digest of all
  local t=$1
  echo "== tree $t"
  cat "$t/BUILD_INFO" 2>/dev/null || echo "no BUILD_INFO"
  (cd "$t" && sha256sum sglang/srt/disaggregation/transfer_order.py sglang/srt/disaggregation/mooncake/conn.py \
     sglang/srt/disaggregation/prefill.py sglang/srt/disaggregation/decode.py 2>/dev/null)
  echo "all .py files: $(cd "$t" && find sglang -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64)"
}
stamp() {  # dir slice tree order [mh_rate [scav_order scav_g arm]]: provenance of one run (review L5)
  mkdir -p "$1"
  { sha256sum "$2" "$S/run_e5.sh" "$S/replay_direct.py" "$S/launch.sh" "$S/preflight.sh"
    echo "SGLANG_TRANSFER_ORDER=$4 THR=${THR:-off} EWMA_INIT=$EWMA_INIT MH_RATE_BPS=${5:-unset} TREE=$3"
    echo "TRANSPORT=$TRANSPORT"
    echo "DECODE_STEP=$DECODE_STEP"
    [ "$4" = mh_scav ] && echo "SCAV_ORDER=${6:-unset} SCAV_G=${7:-unset} ARM=${8:-mh_scav} CHOSEN=${SCAV_ORDER:-unset} (E9 S)"
    [ "${8:-}" = fifo_cabort ] && echo "ARM=fifo_cabort CLIENT=--abort-at-deadline (step 1)"
    grep -h sglang_commit "$W/versions.txt" 2>/dev/null
    tree_info "$3"; } > "$1/provenance.txt"
}
pre() {
  local ours
  ours=$(awk '{print $2}' "$RUN"/*/pids.txt 2>/dev/null | paste -sd' ')
  bash "$S/preflight.sh" "$me" $ours || { echo "== FOREIGN process: stop" | tee "$RUN/STOPPED"; down_all; exit 9; }
}
down_all() { for f in "$RUN"/*/pids.txt; do [ -f "$f" ] && bash "$S/launch.sh" down "$(dirname "$f")"; done; }
up() {  # dir order throttle [mh_rate [scav_order scav_g]]
  local d=$1 order=$2 thr=$3 mhr=${4:-} so=${5:-} sg=${6:-}
  pre
  local ta; ta=$(now)
  env PYTHONPATH="$TREE" MC_TCP_SLICE_SIZE=67108864 SGLANG_TRANSFER_ORDER="$order" \
      SGLANG_TRANSFER_ORDER_THROTTLE_BPS="$thr" SGLANG_TRANSFER_ORDER_DECODE_STEP_S="$DECODE_STEP" \
      SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS="$EWMA_INIT" SGLANG_TRANSFER_ORDER_MH_RATE_BPS="$mhr" \
      SGLANG_TRANSFER_ORDER_SCAV_ORDER="$so" SGLANG_TRANSFER_ORDER_SCAV_G="$sg" \
      bash "$S/launch.sh" up "$d" || { echo "== launch failed: $d"; down_all; exit 1; }
  echo "{\"launch_start\": $ta, \"up\": $(now)}" > "$d/timing_up.json"
  PYTHONPATH="$TREE" python -c 'import sglang, sglang.srt.disaggregation.transfer_order as t; print(sglang.__file__, t.__file__)' \
    > "$d/import_path.txt"
  grep -q "^$TREE" "$d/import_path.txt" || { echo "== not the patched tree: $(cat "$d/import_path.txt")"; down_all; exit 1; }
  grep -m1 "TRANSFER_ORDER config" "$d/p0.log" || { echo "== no TRANSFER_ORDER config line in p0.log"; down_all; exit 1; }
}
down() {  # dir
  local tb; tb=$(now)
  bash "$S/launch.sh" down "$1"
  echo "{\"down_start\": $tb, \"down_end\": $(now)}" > "$1/timing_down.json"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader > "$1/gpu_after_down.txt"
}

for item in "$@"; do
  IFS=: read -r kind a b c e <<< "$item"
  case $kind in
    run)
      order=$a; name=$b; d=$RUN/$name; sl=$(slice_of "${c:-}")
      lim=(); [ -n "${e:-}" ] && lim=(--limit "$e")
      [ -f "$sl" ] || { echo "== no slice $sl"; exit 2; }
      mhr=""; [ "$order" = mh_opt ] && { order=mh; mhr=$R_OPT; }  # E5c.1: mh with the fixed rate
      so=""; sg=""; client=$order; arm=$order
      [ "$order" = mh_scav ] && { mhr=$R_OPT; so=$SCAV_ORDER; sg=$SCAV_G; client=mh; }  # E9 S.7
      if [ "$order" = mh_reorder ]; then  # D336 I1 and ruling 3
        order=mh_scav; mhr=$R_OPT; sg=inf; client=mh
        case $SCAV_ORDER in cap|mh) so=arrival ;; *) so=$SCAV_ORDER ;; esac
      fi
      [ "$order" = edf_late ] && client=edf
      [ "$order" = fifo_late ] && client=edf  # D343 A1
      [ "$order" = fifo_demote ] && client=edf  # step 1
      [ "$order" = fifo_mh ] && { mhr=$R_OPT; client=mh; }  # D344: FIFO's pick, mh_opt's walk at R_OPT
      cab=()  # step 1: the client abort at the same decode step as the servers
      [ "$order" = fifo_cabort ] && { order=fifo; client=fifo; cab=(--abort-at-deadline --abort-step-s "$DECODE_STEP"); }
      stamp "$d" "$sl" "$TREE" "$order" "$mhr" "$so" "$sg" "$arm"
      up "$d" "$order" "$THR" "$mhr" "$so" "$sg"
      pre; tr=$(now)
      python "$S/replay_direct.py" --slice "$sl" --arm fifo --order-keys --transfer-order "$client" \
        --out "$d/replay" "${lim[@]}" "${cab[@]}"
      rc=$?; echo "$rc" > "$d/replay_exit.txt"
      echo "== $name exit $rc $(date -u)"
      echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
      pre; down "$d" ;;
    stock)
      name=$a; d=$RUN/$name; sl=$(slice_of "${b:-}")
      [ -f "$sl" ] || { echo "== no slice $sl"; exit 2; }
      stamp "$d" "$sl" "$STOCK_TREE" "stock (unpatched, diag_0001 log)"
      pre; ta=$(now)
      env PYTHONPATH="$STOCK_TREE" MC_TCP_SLICE_SIZE=67108864 HIMYSLOS_XFER_LOG=1 bash "$S/launch.sh" up "$d" \
        || { echo "== launch failed: $d"; down_all; exit 1; }
      echo "{\"launch_start\": $ta, \"up\": $(now)}" > "$d/timing_up.json"
      PYTHONPATH="$STOCK_TREE" python -c 'import sglang; print(sglang.__file__)' > "$d/import_path.txt"
      grep -q "^$STOCK_TREE" "$d/import_path.txt" || { echo "== not the stock tree"; down_all; exit 1; }
      pre; tr=$(now)
      python "$S/replay_direct.py" --slice "$sl" --arm fifo --out "$d/replay"
      rc=$?; echo "$rc" > "$d/replay_exit.txt"
      echo "== $name exit $rc $(date -u)"
      echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
      pre; down "$d" ;;
    abort)
      gbps=$a; d=$RUN/abort_$gbps
      thr=$(python -c "print(int($gbps * 1e9))")
      mkdir -p "$d"
      python "$S/e5_abort_slice.py" --throttle-gbps "$gbps" --out "$d/abort_slice.jsonl"
      up "$d" mh "$thr"
      ( while :; do echo "## $(now)"; curl -s -A "$UA" -m 2 http://127.0.0.1:31100/metrics | grep '^sglang:' \
          | grep -v '_bucket\|_sum{\|_count{\|_created'; sleep 1; done ) > "$d/d0_metrics.txt" 2>&1 &
      scr=$!
      pre; tr=$(now)
      python "$S/replay_direct.py" --slice "$d/abort_slice.jsonl" --arm fifo --order-keys --transfer-order mh \
        --out "$d/replay"
      echo "== abort $gbps exit $? $(date -u)"
      echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
      sleep 35  # deferred decode KV release times out at 30 s: let the metrics show the final state
      kill "$scr" 2>/dev/null
      pre; down "$d" ;;
    calib)
      name=$a; d=$RUN/$name; sl=$(slice_of "${b:-}"); n=${c:?calib needs N}
      [ -f "$sl" ] || { echo "== no slice $sl"; exit 2; }
      stamp "$d" "$sl" "$TREE" fifo
      up "$d" fifo "$THR"
      pre; tr=$(now)
      python "$S/replay_direct.py" --slice "$sl" --arm fifo --transfer-order fifo --alone "$n" --alone-idle-s 5 \
        --out "$d/replay"
      rc=$?; echo "$rc" > "$d/replay_exit.txt"
      echo "== $name exit $rc $(date -u)"
      echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
      pre; down "$d" ;;
    greedy)
      name=$a; d=$RUN/$name
      [ -f "$S/cs_greedy.py" ] || { echo "== no $S/cs_greedy.py"; exit 2; }
      stamp "$d" "$S/cs_greedy.py" "$TREE" fifo
      up "$d" fifo "$THR"
      pre; tr=$(now)
      python "$S/cs_greedy.py" run --out "$d/greedy.json"
      rc=$?; echo "$rc" > "$d/replay_exit.txt"
      echo "== $name exit $rc $(date -u)"
      echo "{\"replay_start\": $tr, \"replay_end\": $(now)}" > "$d/timing_replay.json"
      pre; down "$d" ;;
    *) echo "unknown item $item"; down_all; exit 2 ;;
  esac
done
echo "== E5 done $(date -u)"
