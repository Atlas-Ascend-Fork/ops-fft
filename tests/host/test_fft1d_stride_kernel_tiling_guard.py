# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the fft_stride kernel tiling entry guard (issue #1156)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>

namespace AscendC {
inline int64_t g_test_block_num = 8;
inline double g_test_task_ration = 1.0;
inline int64_t GetBlockNum() { return g_test_block_num; }
inline double GetTaskRation() { return g_test_task_ration; }
}

#define __gm__
#define __aicore__
#include "fft1_d_stride_tiling_guard.h"

static bool Check(int32_t fftLength, int32_t iterCount, const int32_t *factors,
                  int32_t S0 = 128, int32_t batchSize = 1, int32_t fftStride = 8)
{
    int32_t tiling[16] = {};
    tiling[0] = batchSize;
    tiling[1] = fftLength;
    tiling[2] = fftStride;
    tiling[4] = iterCount;
    for (int32_t i = 0; i < iterCount; ++i) {
        tiling[5 + i] = factors[i];
    }
    tiling[10] = S0;
    return ValidateFft1DStrideTiling(tiling);
}

int main()
{
    assert(!ValidateFft1DStrideTiling(nullptr));

    // Positive controls: full InitFft1DStrideRadix host config table.
    const int32_t r256[2] = {16, 16};
    const int32_t r512[2] = {16, 32};
    const int32_t r1024[2] = {16, 64};
    const int32_t r2048[2] = {32, 64};
    const int32_t r4096[2] = {64, 64};
    const int32_t r8192[3] = {16, 16, 32};
    const int32_t r16384[3] = {16, 32, 32};
    const int32_t r32768[3] = {32, 32, 32};
    const int32_t r65536[3] = {32, 32, 64};
    const int32_t r131072[3] = {32, 64, 64};
    const int32_t r262144[3] = {64, 64, 64};
    assert(Check(256, 2, r256));
    assert(Check(512, 2, r512));
    assert(Check(1024, 2, r1024));
    assert(Check(2048, 2, r2048));
    assert(Check(4096, 2, r4096));
    assert(Check(8192, 3, r8192));
    assert(Check(16384, 3, r16384));
    assert(Check(32768, 3, r32768));
    assert(Check(65536, 3, r65536));
    assert(Check(131072, 3, r131072));
    assert(Check(262144, 3, r262144));
    assert(Check(256, 2, r256, 6144));  // S0 == maxS0 boundary accepted

    assert(!Check(256, 2, r256, 0));
    assert(!Check(256, 2, r256, 6145));
    assert(!Check(256, 2, r256, -128));

    assert(!Check(256, 2, r256, 128, 0));
    assert(!Check(256, 2, r256, 128, -1));
    assert(!Check(256, 2, r256, 128, 1, 0));
    assert(!Check(256, 2, r256, 128, 1, -8));
    assert(!Check(0, 2, r256));
    assert(!Check(-256, 2, r256));

    assert(!Check(256, 0, r256));
    assert(!Check(256, -1, r256));
    assert(!Check(256, 6, r256));

    AscendC::g_test_block_num = 0;
    assert(!Check(256, 2, r256));
    AscendC::g_test_block_num = 8;
    AscendC::g_test_task_ration = 0.0;
    assert(!Check(256, 2, r256));
    AscendC::g_test_task_ration = 1.0;

    const int32_t zeroR[2] = {16, 0};
    assert(!Check(256, 2, zeroR));
    const int32_t negR[2] = {-16, 16};
    assert(!Check(256, 2, negR));

    // Reject inconsistent factor chains (issue #1156): overshoot / truncation.
    const int32_t overshoot256[3] = {16, 16, 16};
    assert(!Check(256, 3, overshoot256));
    const int32_t overshoot2[2] = {16, 32};
    assert(!Check(256, 2, overshoot2));
    const int32_t truncated[2] = {16, 8};
    assert(!Check(256, 2, truncated));
    const int32_t issue32a[3] = {4, 4, 4};
    assert(!Check(32, 3, issue32a));  // tempRemain 32 -> 8 -> 2 -> 0, zero-size launch
    const int32_t issue32b[2] = {4, 4};
    assert(!Check(32, 2, issue32b));  // product 16 != fft_length 32
    const int32_t halfChain[2] = {8, 8};
    assert(!Check(256, 2, halfChain));

    // Reject oversized single factor: early bail also blocks int64 product growth.
    const int32_t hugeR[1] = {1 << 30};
    assert(!Check(256, 1, hugeR));
    const int32_t hugeR2[2] = {1 << 30, 1 << 30};
    assert(!Check(256, 2, hugeR2));

    std::cout << "FFT_STRIDE_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_fft1d_stride_tiling_guard_rejects_inconsistent_factor_chain(tmp_path):
    """ValidateFft1DStrideTiling rejects inconsistent factor products and keeps host table valid."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft_stride tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_fft1d_stride_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(ROOT / "src" / "fft1_d" / "arch32" / "fft_stride"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "FFT_STRIDE_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
