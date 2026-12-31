# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the r2c_fft4 kernel tiling entry guard."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

#define __aicore__
#include "rfft1_d_r2c_fft4_tiling_guard.h"

using Rfft1DR2CFft4Kernel::Fft4TilingParams;
using Rfft1DR2CFft4Kernel::IsValidFft4Tiling;

static bool Check(
    int32_t n, int32_t batch, int32_t n1, int32_t n2, int32_t n3, int32_t n4, int blockNum)
{
    Fft4TilingParams params{n, batch, n1, n2, n3, n4, blockNum};
    return IsValidFft4Tiling(params);
}

static void Require(bool cond, int line)
{
    if (!cond) {
        std::cerr << "FAIL at line " << line << "\n";
        std::exit(1);
    }
}

int main()
{
    // Valid power-of-two FFT4 ranges (2^22 .. 2^25)
    Require(Check(1 << 22, 1, 64, 64, 32, 32, 24), __LINE__);
    Require(Check(1 << 23, 2, 64, 64, 64, 32, 24), __LINE__);
    Require(Check(1 << 24, 1, 64, 64, 64, 64, 24), __LINE__);
    Require(Check(1 << 25, 1, 128, 64, 64, 64, 24), __LINE__);
    // Boundary valid decomposition with row == 128, col == 128
    Require(Check(16384, 1, 16, 8, 16, 8, 1), __LINE__);

    // Invalid N, batch, blockNum
    Require(!Check(0, 1, 64, 64, 32, 32, 24), __LINE__);
    Require(!Check(-64, 1, 64, 64, 32, 32, 24), __LINE__);
    Require(!Check((1 << 22) + 1, 1, 64, 64, 32, 32, 24), __LINE__);
    Require(!Check(1 << 22, 0, 64, 64, 32, 32, 24), __LINE__);
    Require(!Check(1 << 22, -1, 64, 64, 32, 32, 24), __LINE__);
    Require(!Check(1 << 22, 1, 64, 64, 32, 32, 0), __LINE__);
    Require(!Check(1 << 22, 1, 64, 64, 32, 32, -1), __LINE__);

    // Zero or negative factors
    Require(!Check(1 << 22, 1, 0, 64, 32, 32, 24), __LINE__);
    Require(!Check(1 << 22, 1, 64, 0, 32, 32, 24), __LINE__);
    Require(!Check(1 << 22, 1, 64, 64, 0, 32, 24), __LINE__);
    Require(!Check(1 << 22, 1, 64, 64, 32, 0, 24), __LINE__);
    Require(!Check(1 << 22, 1, -64, -64, 32, 32, 24), __LINE__);

    // row < 128 or col < 128 causes stage skips (row/128 == 0 or col/128 == 0)
    Require(!Check(8192, 1, 8, 8, 16, 8, 1), __LINE__);
    Require(!Check(8192, 1, 16, 8, 8, 8, 1), __LINE__);

    // Non-multiple-of-128 row or col silently drops trailing blocks
    Require(!Check(24576, 1, 16, 12, 16, 8, 1), __LINE__);
    Require(!Check(24576, 1, 16, 8, 16, 12, 1), __LINE__);

    // Product mismatch or int32 overflow in row/col
    Require(!Check(1 << 22, 1, 64, 64, 32, 16, 24), __LINE__);
    Require(!Check(1 << 22, 1, 65536, 65536, 16, 8, 24), __LINE__);
    Require(!Check(1 << 22, 1, 16, 8, 65536, 65536, 24), __LINE__);
    Require(!Check(std::numeric_limits<int32_t>::max() - 1, 1, 64, 64, 32, 32, 24), __LINE__);

    std::cout << "R2C_FFT4_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_r2c_fft4_tiling_guard_rejects_invalid_tiling(tmp_path):
    """IsValidFft4Tiling rejects invalid factors, overflow, and non-step-aligned row/col."""
    compiler = shutil.which("g++") or pytest.skip("g++ required for r2c_fft4 tiling guard test")
    src, exe = tmp_path / "fft4_guard_driver.cpp", tmp_path / "fft4_guard_bin"
    src.write_text(DRIVER_CPP, encoding="utf-8")
    inc = ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft4"
    subprocess.run([compiler, "-std=c++17", "-O2", f"-I{inc}", str(src), "-o", str(exe)], check=True)
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "R2C_FFT4_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
