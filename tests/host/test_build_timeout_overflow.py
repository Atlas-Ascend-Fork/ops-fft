# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reject unrepresentable build.sh deadlines and thread counts during parsing."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DEADLINE_CASES = [("0", 1), ("999999999999999999999999", 1), ("001", 0)]
# -j 的同构超界场景（与 8583bbc 修 --test-timeout 的模式对齐）：-jN 与 "-j N"
# 两种形式都须被解析校验拒绝而非静默放行到 main 阶段的钳位
THREAD_OVERFLOW = "999999999999999999999999"


@pytest.mark.parametrize(("value", "expected_exit"), DEADLINE_CASES)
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
        assert "integer expression expected" not in run.stderr


@pytest.mark.parametrize("separate", [False, True])
def test_fft_build_thread_num_overflow_is_rejected(separate):
    bash = shutil.which("bash") or pytest.skip("Bash is required")
    if separate:
        # -j N 的分离形式
        argv = [bash, str(ROOT / "build.sh"), "-j", THREAD_OVERFLOW, "--help"]
    else:
        # -jN 的连写形式
        argv = [bash, str(ROOT / "build.sh"), f"-j{THREAD_OVERFLOW}", "--help"]
    run = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Thread number must be" in run.stdout + run.stderr
    # 修复前的症状：bash 内建 [ 的报错泄漏到 stderr
    assert "integer expression expected" not in run.stderr
