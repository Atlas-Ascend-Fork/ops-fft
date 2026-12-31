# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the fft2_d arch32 dd kernel tiling entry guard."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cstdint>
#include <cstdlib>
#include <iostream>

#define __gm__
#define __aicore__
#include "fft2_d_dd_tiling_guard.h"

using FFT2DKernel::ValidateFft2DDdTiling;

static bool Check(int32_t batch, int32_t dftX, int32_t dftY, int32_t batchPerLoop, int64_t blockNum)
{
    int32_t tiling[4] = {batch, dftX, dftY, batchPerLoop};
    return ValidateFft2DDdTiling(tiling, blockNum);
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
    // All 9 valid host-supported (dftX, dftY, batchNumsPerLoop) combinations
    Require(Check(1, 128, 128, 1, 24), __LINE__);
    Require(Check(4, 128, 64, 1, 24), __LINE__);
    Require(Check(4, 128, 32, 2, 24), __LINE__);
    Require(Check(4, 64, 128, 1, 24), __LINE__);
    Require(Check(8, 64, 64, 2, 24), __LINE__);
    Require(Check(8, 64, 32, 4, 24), __LINE__);
    Require(Check(8, 32, 128, 2, 24), __LINE__);
    Require(Check(8, 32, 64, 4, 24), __LINE__);
    Require(Check(16, 32, 32, 8, 24), __LINE__);

    // Null pointer, non-positive blockNum or batchSize
    Require(!ValidateFft2DDdTiling(nullptr, 24), __LINE__);
    Require(!Check(1, 64, 64, 2, 0), __LINE__);
    Require(!Check(1, 64, 64, 2, -1), __LINE__);
    Require(!Check(0, 64, 64, 2, 24), __LINE__);
    Require(!Check(-2, 64, 64, 2, 24), __LINE__);

    // Unsupported dimensions (including SeparateRIMultiBatch div-by-zero & L1 negative offset triggers)
    Require(!Check(1, 0, 64, 2, 24), __LINE__);
    Require(!Check(1, 64, 0, 2, 24), __LINE__);
    Require(!Check(1, -32, 32, 8, 24), __LINE__);
    Require(!Check(1, 16, 64, 8, 24), __LINE__);
    Require(!Check(1, 48, 64, 2, 24), __LINE__);
    Require(!Check(1, 256, 256, 1, 24), __LINE__);
    Require(!Check(2, 64, 6145, 2, 24), __LINE__);
    Require(!Check(1, 16384, 16384, 1, 24), __LINE__);

    // Mismatched batchNumsPerLoop (VEC/CUBE layout mismatch and L0C overflow triggers)
    Require(!Check(4, 128, 128, 2, 24), __LINE__);
    Require(!Check(4, 64, 64, 1, 24), __LINE__);
    Require(!Check(4, 64, 64, 4, 24), __LINE__);
    Require(!Check(8, 32, 32, 0, 24), __LINE__);
    Require(!Check(8, 32, 32, -1, 24), __LINE__);
    Require(!Check(8, 32, 32, 4, 24), __LINE__);
    Require(!Check(8, 32, 32, 16, 24), __LINE__);

    std::cout << "FFT2D_DD_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_fft2d_dd_tiling_guard_rejects_invalid_tiling(tmp_path):
    """ValidateFft2DDdTiling rejects null, unsupported sizes, and mismatched batchNumsPerLoop."""
    compiler = shutil.which("g++") or pytest.skip("g++ required for fft2_d dd tiling guard test")
    src = tmp_path / "fft2d_dd_guard_driver.cpp"
    exe = tmp_path / "fft2d_dd_guard_bin"
    src.write_text(DRIVER_CPP, encoding="utf-8")
    inc = ROOT / "src" / "fft2_d" / "arch32" / "dd"
    subprocess.run([compiler, "-std=c++17", "-O2", f"-I{inc}", str(src), "-o", str(exe)], check=True)
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "FFT2D_DD_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
