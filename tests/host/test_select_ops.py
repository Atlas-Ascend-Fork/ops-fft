# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check smoke selection for mixed changes via the CI entry point."""

from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "select_ops.py"


@pytest.mark.parametrize("other", ["src/irfft1_d/tests/test.cpp", "scripts/ci/select_ops.py"])
def test_unmapped_change_keeps_full_smoke(tmp_path, other):
    for op in ("fft1_d", "irfft1_d"):
        header = tmp_path / "src" / op / "tests" / f"{op}_test.h"
        header.parent.mkdir(parents=True)
        header.touch()
    changes = tmp_path / "changed.txt"
    changes.write_text(f"scripts/check_build_dependencies.py\n{other}\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == ["reason=all", "ops=fft1_d,irfft1_d"]
