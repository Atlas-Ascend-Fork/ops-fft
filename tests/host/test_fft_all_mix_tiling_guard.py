# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the mix-path device tiling guard (issue #1160)."""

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
#include "fft_all_mix_tiling_guard.h"

static bool Check(int64_t batchSize, int64_t fftN, int32_t radixListLen, const int32_t *radixList)
{
    return ValidateFftAllMixTiling(batchSize, fftN, radixListLen, radixList);
}

int main()
{
    assert(!ValidateFftAllMixTiling(1, 1, 1, nullptr));

    // Positive controls: InitMixRadixLong special tables + general chains.
    const int32_t one[1] = {1};
    assert(Check(1, 1, 1, one));                 // fftN == 1 仅 {1}（对齐 host IsMixRadixValid）
    const int32_t r243[2] = {27, 9};
    assert(Check(8, 243, 2, r243));
    const int32_t r729[2] = {27, 27};
    assert(Check(1, 729, 2, r729));
    const int32_t r625[2] = {25, 25};
    assert(Check(3, 625, 2, r625));
    const int32_t r2401[2] = {49, 49};
    assert(Check(2, 2401, 2, r2401));
    const int32_t r76800[3] = {8, 80, 120};
    assert(Check(4, 76800, 3, r76800));          // 80/120 贴近 128 上界
    const int32_t r59049[3] = {27, 27, 81};
    assert(Check(1, 59049, 3, r59049));
    const int32_t r1024[3] = {16, 16, 4};
    assert(Check(7, 1024, 3, r1024));

    // Reject non-positive batch / fftN / empty radix list.
    assert(!Check(0, 243, 2, r243));
    assert(!Check(-3, 243, 2, r243));
    assert(!Check(1, 0, 2, r243));
    assert(!Check(1, -243, 2, r243));
    assert(!Check(1, 243, 0, r243));
    assert(!Check(1, 243, -2, r243));

    // Reject oversized radix list length (upper bound guard).
    assert(!Check(1, 243, FFT_ALL_MIX_MAX_RADIX_LIST_LEN + 1, r243));

    // fftN == 1 domain: only a single {1} chain passes.
    const int32_t r2[1] = {2};
    const int32_t r11[2] = {1, 1};
    const int32_t r0[1] = {0};
    assert(!Check(1, 1, 1, r2));
    assert(!Check(1, 1, 2, r11));
    assert(!Check(1, 1, 1, r0));

    // Reject out-of-domain radix: 0 / 1 / >128 / negative.
    const int32_t zeroIn[2] = {27, 0};
    assert(!Check(1, 243, 2, zeroIn));
    const int32_t oneIn[2] = {27, 1};
    assert(!Check(1, 243, 2, oneIn));
    const int32_t bigIn[2] = {27, 129};
    assert(!Check(1, 243, 2, bigIn));
    const int32_t negIn[2] = {-27, 9};
    assert(!Check(1, 243, 2, negIn));

    // Reject inconsistent factor chains: overshoot / truncation (issue #1160).
    const int32_t overshoot[3] = {16, 16, 16};
    assert(!Check(1, 256, 3, overshoot));        // 中途乘积 4096 > 256，先越界后不等
    const int32_t truncated[2] = {16, 4};
    assert(!Check(1, 256, 2, truncated));        // 乘积 64 != 256
    const int32_t issue243[2] = {27, 27};
    assert(!Check(1, 243, 2, issue243));         // 乘积 729 != 243

    // Oversized single factor also rejected by the [2, 128] domain bound.
    const int32_t huge[1] = {1 << 30};
    assert(!Check(1, 1024, 1, huge));

    std::cout << "FFT_MIX_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_fft_all_mix_tiling_guard_rejects_inconsistent_chain(tmp_path):
    """ValidateFftAllMixTiling keeps host mix chains valid and rejects inconsistent tiling."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for mix tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_fft_all_mix_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(ROOT / "src" / "common" / "kernel" / "fft"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "FFT_MIX_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
