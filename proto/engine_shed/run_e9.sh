#!/bin/bash
# E9 S v1.0 launcher (DESIGN_ENGINE_SHED "E9 alternative S" v1.0; D339, D342 M3). Before any server starts it asserts
# v1.0's settings, SCAV_ORDER=arrival, SCAV_G=2, R_OPT=2160000000.0 and no THR, a run root under v3_e9s, and that
# every item is an E9 run of fifo, mh_opt, mh_scav, mh_reorder, fifo_late or fifo_mh (amendment A1, D343 and D344)
# whose name ends with its arm; then it runs run_e5.sh with the same arguments.
# (mh_reorder still runs at SCAV_G=inf with arrival, as run_e5.sh maps it.)
# usage: SCAV_ORDER=arrival SCAV_G=2 R_OPT=2160000000.0 bash run_e9.sh v3_e9s[...] $(python e9_plan.py items PHASE)
set -u
[ "${SCAV_ORDER-}" = arrival ] || { echo "== E9 S v1.0 needs SCAV_ORDER=arrival (D339), got '${SCAV_ORDER-}'"; exit 2; }
[ "${SCAV_G-}" = 2 ] || { echo "== E9 S v1.0 needs SCAV_G=2 (D339), got '${SCAV_G-}'"; exit 2; }
[ "${R_OPT-}" = 2160000000.0 ] || { echo "== E9 S v1.0 needs R_OPT=2160000000.0 (S.1, D270), got '${R_OPT-}'"; exit 2; }
[ -z "${THR-}" ] || { echo "== E9 runs without a throttle: THR must be empty, got '$THR'"; exit 2; }
case ${1-} in v3_e9s*) ;; *) echo "== E9 runs go under a v3_e9s run root, got '${1-}'"; exit 2 ;; esac
[ $# -ge 2 ] || { echo "== no items"; exit 2; }
for item in "${@:2}"; do
  IFS=: read -r kind arm name _ <<< "$item"
  case $kind:$arm in run:fifo|run:mh_opt|run:mh_scav|run:mh_reorder|run:fifo_late|run:fifo_mh) ;;
    *) echo "== $item is not an E9 run item (fifo, mh_opt, mh_scav, mh_reorder, fifo_late or fifo_mh)"; exit 2 ;; esac
  [[ $name =~ ^e9s_c0\.1_[wd][0-9]+_${arm}$ ]] || { echo "== $item: the name does not match e9s_c0.1_<w|d><k>_$arm"; exit 2; }
done
export SCAV_ORDER SCAV_G
exec bash "$(dirname "$0")/run_e5.sh" "$@"
