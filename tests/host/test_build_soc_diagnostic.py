# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("soc", ["unknown_chip", ""])
def test_invalid_soc_argument_reports_the_input_on_stderr(soc):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    result = subprocess.run(
        [bash, str(ROOT / "build.sh"), f"--soc={soc}", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode != 0
    assert f"Unknown SoC: '{soc}'" in result.stderr
    assert "Ascend950" in result.stderr
    assert "Unknown SoC" not in result.stdout
