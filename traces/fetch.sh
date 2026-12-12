#!/usr/bin/env bash
# Download the two public Mooncake traces the report uses (conversation and tool-agent, FAST'25 release) into
# traces/raw/mooncake/, and, on request, the Azure LLM inference 2023 conversation trace (the report's Azure runs)
# into traces/raw/azure2023/.
#
# Usage:
#   traces/fetch.sh                 # both Mooncake traces
#   traces/fetch.sh azure2023       # the Azure 2023 conversation trace
#   traces/fetch.sh --verify        # only check files against traces/SHA256SUMS
#   traces/fetch.sh --record ...    # first download of a new source: accept files with no recorded hash
#
# A file with no hash in traces/SHA256SUMS fails the check unless --record is given.
#
# Sources are pinned to a commit or a release tag. Release assets can change
# under a fixed tag, so traces/SHA256SUMS (committed) is the real pin: a file
# whose hash differs from the recorded one stops the script.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW="$HERE/raw"
SUMS="$HERE/SHA256SUMS"
UA="himyslos-trace-fetch/0.1"

MOONCAKE_COMMIT=5474d9b2374ffb1092c6ba5a9bd6bb4865d0ac1f   # kvcache-ai/Mooncake main, 2026-11-06
AZURE_COMMIT=215becdacba1ce682c7368642ce97d5a332de7a6      # Azure/AzurePublicDataset master, 2026-10-01 (CC-BY-4.0)

# source|relative destination|URL
FILES=(
  "mooncake|mooncake/conversation_trace.jsonl|https://raw.githubusercontent.com/kvcache-ai/Mooncake/$MOONCAKE_COMMIT/FAST25-release/traces/conversation_trace.jsonl"
  "mooncake|mooncake/toolagent_trace.jsonl|https://raw.githubusercontent.com/kvcache-ai/Mooncake/$MOONCAKE_COMMIT/FAST25-release/traces/toolagent_trace.jsonl"
  "azure2023|azure2023/AzureLLMInferenceTrace_conv.csv|https://raw.githubusercontent.com/Azure/AzurePublicDataset/$AZURE_COMMIT/data/AzureLLMInferenceTrace_conv.csv"
)

expected_sum() {  # print the recorded hash of a relative path, or nothing
  [[ -f "$SUMS" ]] && awk -v f="$1" '$2 == f {print $1}' "$SUMS" || true
}

check() {  # compare one file against SHA256SUMS; return 1 on mismatch
  local rel="$1" want got
  want="$(expected_sum "$rel")"
  if [[ -z "$want" ]]; then
    echo "  unrecorded  $rel (run prepare.py manifest --record)"
    [[ $allow_unrecorded -eq 1 ]] && return 0
    return 1
  fi
  got="$(sha256sum "$RAW/$rel" | cut -d' ' -f1)"
  if [[ "$got" != "$want" ]]; then
    echo "  MISMATCH    $rel"; echo "    want $want"; echo "    got  $got"
    return 1
  fi
  echo "  ok          $rel"
}

verify_only=0
allow_unrecorded=0
wanted=()
for a in "$@"; do
  case "$a" in
    --verify) verify_only=1 ;;
    --record) allow_unrecorded=1 ;;
    all) ;;
    mooncake|azure2023) wanted+=("$a") ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done
[[ ${#wanted[@]} -eq 0 ]] && wanted=(mooncake)

status=0
for entry in "${FILES[@]}"; do
  IFS='|' read -r src rel url <<< "$entry"
  [[ " ${wanted[*]} " == *" $src "* ]] || continue
  dest="$RAW/$rel"
  if [[ $verify_only -eq 0 && ! -f "$dest" ]]; then
    mkdir -p "$(dirname "$dest")"
    echo "fetch  $rel"
    # abort a stalled transfer (under 1 kB/s for 60 s) instead of hanging; no total time cap for large files
    curl -fL --retry 3 --retry-delay 5 --connect-timeout 20 --speed-limit 1000 --speed-time 60 -sS -A "$UA" \
      -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  if [[ -f "$dest" ]]; then
    check "$rel" || status=1
  else
    echo "  missing     $rel"; status=1
  fi
done
exit $status
