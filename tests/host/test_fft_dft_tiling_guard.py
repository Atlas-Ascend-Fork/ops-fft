# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the shared DFT kernel tiling guard (issue #848, r2c/c2r)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>

#define __gm__
#define __aicore__
#include "kernel/fft/fft_dft_tiling_guard.h"

static bool Check(int32_t batchSize, int32_t M, int32_t N, int32_t K,
                  int32_t M0, int32_t N0, int32_t K0, int32_t blockNum)
{
    int32_t tiling[16] = {batchSize, M, N, K, 0, 0, M0, N0, K0};
    return FftDftTilingGuard::IsValidFftDftTiling(tiling, blockNum);
}

int main()
{
    assert(Check(1, 8, 8, 8, 16, 16, 16, 4));
    assert(Check(2, 512, 512, 512, 512, 512, 512, 1));

    assert(!Check(0, 8, 8, 8, 16, 16, 16, 4));
    assert(!Check(-1, 8, 8, 8, 16, 16, 16, 4));
    assert(!Check(1, 0, 8, 8, 16, 16, 16, 4));
    assert(!Check(1, -8, 8, 8, 16, 16, 16, 4));
    assert(!Check(1, 8, 0, 8, 16, 16, 16, 4));
    assert(!Check(1, 8, -8, 8, 16, 16, 16, 4));
    assert(!Check(1, 8, 8, 0, 16, 16, 16, 4));
    assert(!Check(1, 8, 8, -8, 16, 16, 16, 4));

    assert(!Check(1, 8, 8, 8, 16, 16, 16, 0));
    assert(!Check(1, 8, 8, 8, 16, 16, 16, -4));

    assert(!Check(1, 8, 8, 8, 0, 16, 16, 4));
    assert(!Check(1, 8, 8, 8, 16, 0, 16, 4));
    assert(!Check(1, 8, 8, 8, 16, 16, 0, 4));
    assert(!Check(1, 8, 8, 8, -16, 16, 16, 4));

    assert(!Check(1, 8, 8, 8, 513, 16, 16, 4));
    assert(!Check(1, 8, 8, 8, 16, 513, 16, 4));

    std::cout << "FFT_DFT_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_dft_tiling_guard_rejects_invalid_tiling(tmp_path):
    """IsValidFftDftTiling rejects non-positive dims/divisors and over-limit tiles."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for DFT tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_dft_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(ROOT / "src" / "common"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "FFT_DFT_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
