#!/bin/bash
# E5 (DESIGN_ENGINE_SHED 12): build an SGLang tree beside the stock install, which stays as it is. A tree is a plain
# copy of the installed sglang package with patches applied; servers use it through PYTHONPATH=$TREE. Nothing in the
# venv changes. Each tree gets BUILD_INFO (the SGLang commit, each patch's sha256, the changed files), which
# run_e5.sh copies into every run's provenance (review L5).
# usage: bash e5_build_tree.sh PATCH_DIR TREE                   patched: 0001, 0005 and 0006 in name order (-p2)
#        bash e5_build_tree.sh --stock-diag DIAG_PATCH TREE     the A/A's stock side: diag_0001's per-chunk log only
#                                                               (-p0 inside disaggregation/mooncake/)
# TREE must not exist.
set -euo pipefail
SP=${SP:-$HOME/himyslos-g0m/.venv/lib/python3.12/site-packages}  # the installed SGLang 1b38828 package to copy
mode=patched
if [ "${1:-}" = "--stock-diag" ]; then mode=stock-diag; shift; fi
P=${1:?patch dir or diag patch}; TREE=${2:?tree dir}
[ -e "$TREE" ] && { echo "exists: $TREE"; exit 1; }
mkdir -p "$TREE"
cp -a "$SP/sglang" "$TREE/sglang"
find "$TREE/sglang" -name '__pycache__' -prune -exec rm -rf {} +
rm -f "$TREE/sglang/srt/disaggregation/mooncake/conn.py.orig"  # a pre-diagnosis backup, not part of the package
if [ "$mode" = patched ]; then
  patches=("$P"/0001-*.patch "$P"/0005-*.patch "$P"/0006-*.patch)
  cd "$TREE"
  for p in "${patches[@]}"; do
    patch -p2 --dry-run --no-backup-if-mismatch < "$p" > /dev/null
    patch -p2 --no-backup-if-mismatch < "$p"
  done
else
  patches=("$P")
  (cd "$TREE/sglang/srt/disaggregation/mooncake" && patch -p0 --no-backup-if-mismatch < "$P")
fi
cd "$TREE"
find . -name '*.orig' -o -name '*.rej' | grep . && { echo "leftover .orig/.rej"; exit 1; }
{
  echo "mode=$mode built=$(date -u +%FT%TZ)"
  grep -h sglang_commit ~/himyslos-g0m/versions.txt 2>/dev/null || echo "sglang_commit unknown"
  sha256sum "${patches[@]}"
  echo "changed against the installed package:"
  diff -rq --exclude=__pycache__ --exclude=conn.py.orig "$SP/sglang" "$TREE/sglang" || true
} > "$TREE/BUILD_INFO"
cat "$TREE/BUILD_INFO"
