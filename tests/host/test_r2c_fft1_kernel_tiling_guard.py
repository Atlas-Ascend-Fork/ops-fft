# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the r2c_fft1 kernel tiling entry guard."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUARD_DIR = ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft1"
KERNEL_HEADER = GUARD_DIR / "rfft1_d_r2c_fft1_kernel.h"

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>

#define __aicore__
#include "rfft1_d_r2c_fft1_tiling_guard.h"

int main()
{
    using Rfft1DR2CFft1Kernel::FFT1_MAX_BATCH;
    using Rfft1DR2CFft1Kernel::FFT1_MAX_BLOCK_NUM;
    using Rfft1DR2CFft1Kernel::Fft1TilingParams;
    using Rfft1DR2CFft1Kernel::IsValidFft1Tiling;

    // All 7 valid power-of-two lengths in [2, 128] and upper-boundary batch/blockNum
    constexpr int32_t kValidNs[] = {2, 4, 8, 16, 32, 64, 128};
    for (int32_t n : kValidNs) {
        assert(IsValidFft1Tiling(Fft1TilingParams{n, 1, 1}));
        assert(IsValidFft1Tiling(Fft1TilingParams{n, 64, 24}));
        assert(IsValidFft1Tiling(Fft1TilingParams{n, FFT1_MAX_BATCH, FFT1_MAX_BLOCK_NUM}));
    }

    // Invalid N: non-positive, N==1, non-power-of-two (<8 and >=8), and >128 (L1 overflow)
    constexpr int32_t kInvalidNs[] = {
        std::numeric_limits<int32_t>::min(), -8, -2, 0, 1,
        3, 5, 6, 7, 9, 10, 12, 15, 48, 127,
        129, 256, 512, std::numeric_limits<int32_t>::max(),
    };
    for (int32_t n : kInvalidNs) {
        assert(!IsValidFft1Tiling(Fft1TilingParams{n, 1, 24}));
    }

    // Invalid batch: non-positive or > INT32_MAX - 127 (blockM rounding overflow)
    constexpr int32_t kInvalidBatches[] = {
        std::numeric_limits<int32_t>::min(), -1, 0,
        FFT1_MAX_BATCH + 1, std::numeric_limits<int32_t>::max(),
    };
    for (int32_t batch : kInvalidBatches) {
        assert(!IsValidFft1Tiling(Fft1TilingParams{8, batch, 1}));
    }

    // Invalid blockNum: non-positive or > INT32_MAX / 2 (blockNum << 1 overflow)
    constexpr int kInvalidBlockNums[] = {
        std::numeric_limits<int>::min(), -1, 0,
        FFT1_MAX_BLOCK_NUM + 1, std::numeric_limits<int>::max(),
    };
    for (int blockNum : kInvalidBlockNums) {
        assert(!IsValidFft1Tiling(Fft1TilingParams{4, 8, blockNum}));
    }

    std::cout << "R2C_FFT1_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_r2c_fft1_tiling_guard_rejects_invalid_tiling(tmp_path):
    """IsValidFft1Tiling accepts {2..128} powers of two and rejects out-of-domain/overflow inputs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c_fft1 tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_r2c_fft1_tiling_guard"

    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I" + str(GUARD_DIR),
         str(driver), "-o", str(binary)],
        check=True,
    )
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "R2C_FFT1_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr


def test_r2c_fft1_kernel_wires_tiling_guard():
    """fft1_r2c checks tiling_para_gm for nullptr and invokes IsValidFft1Tiling before compute."""
    source = KERNEL_HEADER.read_text(encoding="utf-8")
    assert '#include "rfft1_d_r2c_fft1_tiling_guard.h"' in source
    body = source[source.index("void fft1_r2c("):]
    null_pos = body.index("if (tiling_para_gm == nullptr)")
    read_pos = body.index("tiling_para_u[0]")
    guard_pos = body.index("IsValidFft1Tiling(tilingParams)")
    compute_pos = body.index("FFTCustom<float> op;")
    assert null_pos < read_pos < guard_pos < compute_pos
