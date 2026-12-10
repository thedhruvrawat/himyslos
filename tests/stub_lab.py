"""Stub lab shared by the run-script tests: a fake home with run_e5.sh, stub launch.sh, preflight.sh and
replay_direct.py, so the runners can be dry-run without a GPU or network. Copied verbatim from the original
harness test file; the tests that use it are unchanged."""
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
ES = ROOT / "proto" / "engine_shed"


def _replay_direct():
    import importlib.util
    spec = importlib.util.spec_from_file_location("replay", ROOT / "proto" / "deadline" / "replay.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    sys.modules.setdefault("replay", rep)
    spec = importlib.util.spec_from_file_location("replay_direct_e5c", ES / "replay_direct.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    return rd


LAUNCH_STUB = """#!/bin/bash
# stub launch.sh: `up DIR` records the server environment and logs the patched config line; `down DIR` does nothing
[ "$1" = up ] || exit 0
env | grep '^SGLANG_TRANSFER_ORDER' | sort > "$2/server_env.txt"
r=${SGLANG_TRANSFER_ORDER_MH_RATE_BPS:-None}
echo "[t PID1] TRANSFER_ORDER config Config(order='$SGLANG_TRANSFER_ORDER', mh_rate_bps=$r)" > "$2/p0.log"
"""
REPLAY_STUB = """import sys, pathlib
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "argv.txt").write_text(" ".join(sys.argv[1:]))
"""


@pytest.fixture
def lab(tmp_path):
    home = tmp_path / "home"
    g0m, gpu, tree = home / "himyslos-g0m", home / "himyslos-gpu", home / "himyslos-gpu" / "engine" / "sglang_e5"
    (g0m / "src" / "e5" / "e5c").mkdir(parents=True)  # run_e5.sh reads a relative SL under $S/e5/
    (g0m / ".venv" / "bin").mkdir(parents=True)
    (g0m / ".venv" / "bin" / "activate").write_text("")
    gpu.mkdir(parents=True)
    (gpu / "env.sh").write_text("")
    (tree / "sglang" / "srt" / "disaggregation").mkdir(parents=True)
    (tree / "sglang" / "__init__.py").write_text("")
    (tree / "sglang" / "srt" / "disaggregation" / "transfer_order.py").write_text("")
    shutil.copy(ES / "run_e5.sh", g0m / "src")
    for name, text in (("launch.sh", LAUNCH_STUB), ("preflight.sh", "#!/bin/bash\nexit 0\n")):
        (g0m / "src" / name).write_text(text)
    (g0m / "src" / "replay_direct.py").write_text(REPLAY_STUB)
    for s in ("c0.1_x0.jsonl", "calib_alone.jsonl"):
        (g0m / "src" / "e5" / "e5c" / s).write_text("{}\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python").symlink_to(sys.executable)
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    return SimpleNamespace(home=home, src=g0m / "src", runs=gpu / "runs" / "e5", path=f"{bin_}:{os.environ['PATH']}")
