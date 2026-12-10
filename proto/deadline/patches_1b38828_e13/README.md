# E13 patch on SGLang 1b38828 (HOT_FIRST_DESIGN section 4; E13_PLAN v0.4; D487 to D493)

Status: written on the laptop, 2026-12-08. Nothing here has run on an engine. The lab-engineer code review comes
before any E13 run. Notes and rulings of record: proto/deadline/E13_IMPL_NOTES.md.

E13 only. E5 keeps `../patches_1b38828/*.patch`, and E9 keeps `../patches_1b38828_e9/`. This directory holds one
patch (tests/test_transfer_order_e13.py checks this).

## Apply (in this order)

```
git -C <sglang clone> -c core.hooksPath=/dev/null checkout 1b38828feaae401bf1efeca6bf920cb609b7d009
git -C <sglang clone> apply proto/deadline/patches_1b38828/0001-engine-deadline-field.patch
git -C <sglang clone> apply proto/deadline/patches_1b38828/0005-shed-late.patch
git -C <sglang clone> apply proto/deadline/patches_1b38828_e13/0006-transfer-order-e13.patch
```

As for E9, `proto/engine_shed/e5_build_tree.sh` globs 0001, 0005 and 0006 from one directory: stage the two E5 files
with this 0006. run_e13.sh refuses a tree whose transfer_order.py is not the armed sha256 (MODULE_SHA256).

## What differs from E9's 0006
- The conn.py and prefill.py hunks are byte for byte E5's and E9's (tested).
- The module is `proto/deadline/src/transfer_order_e13.py`, installed as `disaggregation/transfer_order.py`: E9's
  module plus orders `hot_first` and `srpt_cap`, mh_scav on the EWMA, late-tier orders `least_late` and `edf`, and
  the audit fields on pick lines. Its docstring states the rules and the line formats.
- Every E9 order runs the same picks and failures. Its log lines are identical except for the appended E13 fields on
  fifo and mh_scav pick lines (seeded-stream tests against E9's module).
- The E9 config refusals are kept, plus: mh_scav needs exactly one of MH_RATE_BPS and EWMA_INIT_BPS, and refuses the
  throttle; the mh late-tier order needs MH_RATE_BPS.

`make_patch.py` regenerates 0006-transfer-order-e13.patch from E5's 0006 and the E13 module.
