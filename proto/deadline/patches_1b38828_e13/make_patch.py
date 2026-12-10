#!/usr/bin/env python3
"""Regenerate 0006-transfer-order-e13.patch: E5's 0006 (patches_1b38828/0006-transfer-order.patch) with its conn.py and
prefill.py hunks byte for byte, then the E13 module (proto/deadline/src/transfer_order_e13.py) as the new file
disaggregation/transfer_order.py. tests/test_transfer_order_e13.py checks both parts. usage: python make_patch.py"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
E5 = HERE.parent / "patches_1b38828" / "0006-transfer-order.patch"
SRC = HERE.parent / "src" / "transfer_order_e13.py"
OUT = HERE / "0006-transfer-order-e13.patch"
INSTALLED = "python/sglang/srt/disaggregation/transfer_order.py"


def main() -> None:
    marker = f"diff --git a/{INSTALLED} b/{INSTALLED}\n"
    head = E5.read_text().split(marker, 1)[0]
    lines = SRC.read_text().splitlines(keepends=True)
    blob = subprocess.run(["git", "hash-object", str(SRC)], capture_output=True, text=True, check=True).stdout[:7]
    OUT.write_text(head + marker + "new file mode 100644\n" + f"index 0000000..{blob}\n--- /dev/null\n"
                   + f"+++ b/{INSTALLED}\n@@ -0,0 +1,{len(lines)} @@\n" + "".join("+" + x for x in lines))
    print(OUT)


if __name__ == "__main__":
    main()
