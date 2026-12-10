# The SGLang patch

All patches apply to SGLang commit `1b38828feaae401bf1efeca6bf920cb609b7d009` (`git apply`, or `patch -p2` inside an
installed `sglang` package as `proto/engine_shed/e5_build_tree.sh` does).

| File | What it changes |
|---|---|
| `patches_1b38828/0001-engine-deadline-field.patch` | Carries each request's deadline and class from a request header (or the same-named body field) into the engine. Installs `src/deadline_shed.py` as `disaggregation/deadline_shed.py`. |
| `patches_1b38828/0005-shed-late.patch` | Hooks in the decode and prefill queues for an optional deadline shed. It is off unless `SGLANG_DEADLINE_SHED_ENABLE=1`; no run in the report turns it on. |
| `patches_1b38828/0006-transfer-order.patch` | The send-queue hook in the Mooncake connector (`conn.py`) and the prefill scheduler (`prefill.py`), plus the order module `src/transfer_order.py`. |
| `patches_1b38828_srpt_edf_as_run/0006-transfer-order.patch` | The exact 0006 the A100 SRPT and EDF runs used (sha256 dd537e5b...). The current `patches_1b38828/0006` adds two orders and keeps fifo, srpt and edf unchanged. |
| `patches_1b38828_e9/0006-transfer-order-e9.patch` | The A100 demotion runs: the same hooks, module `src/transfer_order_e9.py`. |
| `patches_1b38828_e13/0006-transfer-order-e13.patch` | The A30 runs and the report's implementation section: the same hooks, module `src/transfer_order_e13.py` (871 lines) with fifo, edf, srpt, demotion (`mh_scav`), srpt-cap (`srpt_cap`) and hot-first (`hot_first`). |

Each 0006 replaces one thing in stock SGLang: the FIFO queue in front of each send worker. The worker asks the
module for the next chunk; the order comes from a server setting, `SGLANG_TRANSFER_ORDER`. FIFO through the
patched path gives the stock order (tested).

The module is pure Python. Readiness, the clock and request failure are passed in, so every rule is tested on a
CPU: `tests/test_transfer_order.py`, `tests/test_transfer_order_e9.py` and `tests/test_transfer_order_e13.py`.
`tests/test_deadline_shed_1b38828.py` checks 0001 and 0005. A few tests apply the patches to a real SGLang checkout;
they run when `HIMYSLOS_SGLANG_1B38828` points at a git clone of SGLang that holds commit 1b38828, and are skipped
otherwise.

Build a patched engine tree on the GPU host with `scripts/stage_patches.sh` and `proto/engine_shed/e5_build_tree.sh`
(README.md, "GPU reproduction").
