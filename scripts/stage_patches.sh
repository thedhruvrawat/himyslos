#!/usr/bin/env bash
# Stage the three patches of one engine build in a fresh directory, in the layout that
# proto/engine_shed/e5_build_tree.sh expects (0001, 0005 and 0006 in one directory).
#
# usage: scripts/stage_patches.sh VARIANT OUT_DIR
#   a100-srpt-edf   the SRPT and EDF runs on the A100 (0006 exactly as run)
#   a100-demotion   the demotion runs on the A100
#   a30             the A30 runs (srpt-cap, hot-first and the least-late-first tier)
# 0001 (deadline and class carried by a request header) and 0005 are the same in every build.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P="$ROOT/proto/deadline"
variant=${1:?variant: a100-srpt-edf, a100-demotion or a30}; out=${2:?output directory}
case $variant in
  a100-srpt-edf) six="$P/patches_1b38828_srpt_edf_as_run/0006-transfer-order.patch" ;;
  a100-demotion) six="$P/patches_1b38828_e9/0006-transfer-order-e9.patch" ;;
  a30)           six="$P/patches_1b38828_e13/0006-transfer-order-e13.patch" ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
[ -e "$out" ] && { echo "exists: $out" >&2; exit 1; }
mkdir -p "$out"
cp "$P/patches_1b38828/0001-engine-deadline-field.patch" "$P/patches_1b38828/0005-shed-late.patch" "$six" "$out/"
(cd "$out" && sha256sum ./*.patch)
