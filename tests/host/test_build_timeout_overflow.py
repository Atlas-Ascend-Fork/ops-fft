# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reject unrepresentable build.sh deadlines during argument parsing."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("value", "expected_exit"), [("0", 1), ("999999999999999999999999", 1), ("001", 0)]
)
def test_fft_build_deadline_is_a_positive_shell_integer(value, expected_exit):
    bash = shutil.which("bash") or pytest.skip("Bash is required")
    run = subprocess.run(
        [bash, str(ROOT / "build.sh"), f"--test-timeout={value}", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == expected_exit, run.stdout + run.stderr
    if expected_exit:
        assert "Test timeout must be" in run.stdout + run.stderr
