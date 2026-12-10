#!/bin/bash
# himyslos gate 0, SGLang admission twin (docs/DESIGN_HANDOFF.md section 2A): SGLang at the H0 commit (D120.1) in an
# isolated venv under ~/himyslos-g0m. install.sh (81c9980, D53) stays as the record of that run and is not used here.
#
# usage: SGLANG_COMMIT=<full sha fixed at H0> bash install_twin.sh
#   optional: MOONCAKE_VERSION (default 0.3.14: the 81c9980 pin, and also 1b38828's pin in docker/Dockerfile and
#   scripts/ci/cuda/ci_install_dependency.sh), MOONCAKE_PKG (default mooncake-transfer-engine-cuda13: 1b38828's torch
#   is cu130, and the plain wheel links libcudart.so.12 and needs cudaMemcpyBatchAsync, CUDA 12.8 or later; E0,
#   2026-11-26), PYTHON (default python3).
# Needs network (GitHub, PyPI, Hugging Face); no sudo. About 10 min at 81c9980; budget 40 min at main (section 2A).
set -uo pipefail
: "${SGLANG_COMMIT:?set SGLANG_COMMIT to the H0 commit (full sha); there is no default on purpose}"
MOONCAKE_VERSION=${MOONCAKE_VERSION:-0.3.14}
MOONCAKE_PKG=${MOONCAKE_PKG:-mooncake-transfer-engine-cuda13}
PY=${PYTHON:-python3}
W=~/himyslos-g0m
UA='himyslos-gate0-twin/1'  # a tracked tool names itself; no personal data in any user agent
export PIP_USER_AGENT_USER_DATA=$UA HF_HUB_USER_AGENT_ORIGIN=$UA HF_HUB_DISABLE_TELEMETRY=1
export SGLANG_BUILD_RUST_EXTS=none
mkdir -p "$W" && cd "$W" || exit 1
exec > >(tee -a install.log) 2>&1
echo "== start $(date -u) commit $SGLANG_COMMIT"; $PY --version
if [ ! -d sglang/.git ]; then
  git init -q sglang && git -C sglang remote add origin https://github.com/sgl-project/sglang.git
fi
git -C sglang -c http.userAgent="$UA" fetch -q --depth 1 origin "$SGLANG_COMMIT" || { echo "FETCH FAILED"; exit 1; }
git -C sglang checkout -q FETCH_HEAD || exit 1
got=$(git -C sglang rev-parse HEAD)
[ "$got" = "$SGLANG_COMMIT" ] || { echo "HEAD $got is not $SGLANG_COMMIT (pass the full sha)"; exit 1; }
echo "== sglang at $got ($(git -C sglang log -1 --format=%cI))"
grep -n -i 'mooncake' sglang/python/pyproject.toml || echo "(no mooncake line in python/pyproject.toml)"
[ -d .venv ] || $PY -m venv .venv || { echo "VENV FAILED"; exit 1; }
. .venv/bin/activate
pip install -q -U pip setuptools wheel "setuptools-scm>=8" "setuptools-rust>=1.11" && echo "== build deps ok $(date -u)"
pip install ./sglang/python > pip_sglang.log 2>&1; echo "== sglang pip exit $? $(date -u)"; tail -3 pip_sglang.log
pip install "$MOONCAKE_PKG==$MOONCAKE_VERSION" aiohttp > pip_mooncake.log 2>&1
echo "== $MOONCAKE_PKG $MOONCAKE_VERSION pip exit $? $(date -u)"; tail -2 pip_mooncake.log
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir "$W/qwen05" > hf.log 2>&1; echo "== model exit $? $(date -u)"
python -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
LD_LIBRARY_PATH=$W/.venv/lib/python3.12/site-packages/nvidia/cu13/lib python -c "import mooncake.engine; print('mooncake ok')" 2>&1 | tail -1
{
  echo "sglang_commit $got"; echo "mooncake $MOONCAKE_PKG $MOONCAKE_VERSION"
  echo "model_revision $(head -1 "$W/qwen05/.cache/huggingface/download/config.json.metadata" 2>/dev/null || echo UNKNOWN)"
  python - <<'EOF'
import json, os
c = json.load(open(os.path.expanduser("~/himyslos-g0m/qwen05/config.json")))
L, kv, hd = c["num_hidden_layers"], c["num_key_value_heads"], c["hidden_size"] // c["num_attention_heads"]
print(f"model layers {L} kv_heads {kv} head_dim {hd} kv_bytes_per_token_bf16 {2 * L * kv * hd * 2}")
EOF
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; uname -a
  pip freeze
} > versions.txt 2>&1
# Flags the twin uses; each was read at 81c9980 and must exist at H0 (launch_twin.sh checks again before each start).
# --disable-cuda-graph was removed by 1b38828 ("use --disable-decode-cuda-graph --disable-prefill-cuda-graph"); a grep
# of the help text still matched it, so the pair is checked instead (E0, 2026-11-26).
python -m sglang.launch_server --help > launch_help.txt 2>&1
for f in --max-total-tokens --enable-priority-scheduling --schedule-low-priority-values-first \
         --disable-priority-preemption --enable-request-time-stats-logging --disaggregation-mode \
         --disaggregation-transfer-backend --disaggregation-bootstrap-port --mem-fraction-static --disable-decode-cuda-graph --disable-prefill-cuda-graph; do
  grep -q -- "$f" launch_help.txt && echo "flag ok $f" || echo "FLAG MISSING $f (read the H0 tree before running)"
done
echo "== done $(date -u)"
