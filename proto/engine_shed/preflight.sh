#!/bin/bash
# Foreign-process check before every GPU run on a lent server (DESIGN_ENGINE_SHED 1, D150).
# usage: bash preflight.sh [OUR_PGID ...]
# Fails (exit 1) if any GPU compute process is outside our process groups, or any process outside them uses more than
# CPU_MAX percent CPU (default 20, one core = 100). Prints what it saw either way.
set -uo pipefail
CPU_MAX=${CPU_MAX:-20}
ours=" $* $$ $PPID "
bad=0
procs=$(ps -eo pid=,pgid=,pcpu=,args=)
# ours by path: a process group with a command line in our directories (a server just started is not yet in
# pids.txt; a false positive on our own decode stopped a run on 2026-11-26, D161 diagnosis)
ourg=" $(awk '/himyslos-g0m|himyslos-gpu/ {print $2}' <<< "$procs" | sort -u | paste -sd' ') "
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  g=$(awk -v p="$pid" '$1 == p {print $2}' <<< "$procs")
  [[ "$ours" == *" $g "* || "$ourg" == *" $g "* ]] || { echo "FOREIGN GPU process pid $pid pgid $g"; bad=1; }
done
while read -r pid pgid pcpu cmd; do
  [[ "$ours" == *" $pgid "* || "$ours" == *" $pid "* || "$ourg" == *" $pgid "* ]] && continue
  case "$cmd" in ps\ *|grep*|awk*|sshd*|-bash*|bash\ -c*) continue ;; esac
  awk -v c="$pcpu" -v m="$CPU_MAX" 'BEGIN{exit !(c>m)}' && { echo "FOREIGN CPU pid $pid pgid $pgid ${pcpu}% $cmd"; bad=1; }
done <<< "$procs"
echo "preflight $(date -u +%FT%TZ): gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader), load $(cut -d' ' -f1-3 /proc/loadavg), result $([ $bad = 0 ] && echo ok || echo FOREIGN)"
exit $bad
