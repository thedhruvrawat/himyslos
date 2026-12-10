# Patch for the demotion runs on the A100 (SGLang 1b38828)

This directory holds one patch, `0006-transfer-order-e9.patch`. Apply it after the two shared patches:

```
git -C <sglang clone> checkout 1b38828feaae401bf1efeca6bf920cb609b7d009
git -C <sglang clone> apply proto/deadline/patches_1b38828/0001-engine-deadline-field.patch
git -C <sglang clone> apply proto/deadline/patches_1b38828/0005-shed-late.patch
git -C <sglang clone> apply proto/deadline/patches_1b38828_e9/0006-transfer-order-e9.patch
```

`scripts/stage_patches.sh a100-demotion DIR` puts the three files in one directory, the layout that
`proto/engine_shed/e5_build_tree.sh` expects.

- The conn.py and prefill.py hunks are the same bytes as in `patches_1b38828/0006-transfer-order.patch`.
- The new file `disaggregation/transfer_order.py` is `proto/deadline/src/transfer_order_e9.py`. It adds the
  `mh_scav` order: requests predicted to miss go to a low-priority queue that is served in arrival order. With
  `SGLANG_TRANSFER_ORDER_SCAV_G=inf` (the runner's `mh_reorder` arm, "demotion" in the report) no request is dropped.
- `make_patch.py` regenerates the patch from the module; `tests/test_transfer_order_e9.py` checks both.
