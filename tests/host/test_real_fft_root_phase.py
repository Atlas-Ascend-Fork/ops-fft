# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Compile RealFftRoot and verify it stays in sync with the C2CRoot hardening
from !662 (issue #822): negative phase normalization into [0, period) and
overflow-free half/quarter-turn predicates with exact-branch results.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON_HOST = ROOT / "src/common/host"

STUBS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>

constexpr double K_PI = 3.14159265358979323846;
constexpr double K_2PI = 2 * K_PI;
#define FFT_COMMON_CORE_H
#include "fft_real_root.h"
"""

DRIVER = r"""
static int failures = 0;

static void Expect(float got, double exp, bool exact, const char* what,
                   long long period, long long index) {
    bool ok = false;
    if (exact) {
        ok = got == static_cast<float>(exp);
    } else {
        const double diff = static_cast<double>(got) - exp;
        const double mag = exp > 0 ? exp : -exp;
        ok = diff <= 1e-6 * mag && -diff <= 1e-6 * mag;
    }
    if (!ok) {
        if (failures < 10) {
            std::printf("MISMATCH %s period=%lld index=%lld got=%.9g exp=%.9g\n",
                        what, period, index, static_cast<double>(got), exp);
        }
        failures++;
    }
}

static void Check(long long index, long long period, double sign,
                  double expReal, double expImag, bool exact) {
    float real = 0.0f;
    float imag = 0.0f;
    RealFftRoot(static_cast<int64_t>(index), static_cast<int64_t>(period), sign, real, imag);
    Expect(real, expReal, exact, "real", period, index);
    Expect(imag, expImag, exact, "imag", period, index);
}

// Reference for the fallback branch: normalized phase then cos/sin.
static void CheckTrig(long long index, long long period, double sign) {
    const long long length = period > 0 ? period : 1;
    long long phase = index % length;
    if (phase < 0) {
        phase += length;
    }
    const double angle = sign * K_2PI * static_cast<double>(phase) / static_cast<double>(length);
    Check(index, period, sign, std::cos(angle), std::sin(angle), false);
}

int main() {
    // Exact half turns, nonnegative indices.
    Check(0, 8, 1.0, 1.0, 0.0, true);
    Check(4, 8, 1.0, -1.0, 0.0, true);
    Check(1, 2, 1.0, -1.0, 0.0, true);
    Check(3, 6, 1.0, -1.0, 0.0, true);
    // Exact quarter turns, nonnegative indices, both signs.
    Check(1, 4, 1.0, 0.0, 1.0, true);
    Check(3, 4, 1.0, 0.0, -1.0, true);
    Check(2, 8, 1.0, 0.0, 1.0, true);
    Check(6, 8, 1.0, 0.0, -1.0, true);
    Check(1, 4, -1.0, 0.0, -1.0, true);
    Check(3, 4, -1.0, 0.0, 1.0, true);
    // Negative indices: phase must normalize into [0, period) so exact turns
    // keep hitting the exact branches instead of rounding via cos/sin.
    Check(-1, 4, 1.0, 0.0, -1.0, true);
    Check(-2, 4, 1.0, -1.0, 0.0, true);
    Check(-3, 4, 1.0, 0.0, 1.0, true);
    Check(-4, 4, 1.0, 1.0, 0.0, true);
    Check(-1, 4, -1.0, 0.0, 1.0, true);
    Check(-2, 8, 1.0, 0.0, -1.0, true);
    Check(-4, 8, 1.0, -1.0, 0.0, true);
    Check(-6, 8, 1.0, 0.0, 1.0, true);
    Check(-8, 8, 1.0, 1.0, 0.0, true);
    // Degenerate period falls back to length 1 (phase 0).
    Check(5, 0, 1.0, 1.0, 0.0, true);
    // Lengths near the predicate thresholds: exact results must survive
    // int64 magnitudes where the old 2*phase / 4*phase / 3*length products
    // overflowed.
    const long long big2 = 4611686018427387904LL;               // 2^62
    const long long big3 = 3074457345618258602LL;               // (INT64_MAX/3)
    Check(big2 / 2, big2, 1.0, -1.0, 0.0, true);
    Check(big2 / 4, big2, 1.0, 0.0, 1.0, true);
    Check(big2 / 4 * 3, big2, 1.0, 0.0, -1.0, true);
    Check(-big2 / 4, big2, 1.0, 0.0, -1.0, true);
    Check(big3, big3 * 2, 1.0, -1.0, 0.0, true);
    // Fallback branch must match the plain cos/sin reference for nearby
    // non-exact phases (odd/even lengths around the turn thresholds).
    CheckTrig(1, 3, 1.0);
    CheckTrig(2, 3, -1.0);
    CheckTrig(-1, 3, 1.0);
    CheckTrig(1, 6, 1.0);
    CheckTrig(2, 6, 1.0);
    CheckTrig(4, 6, 1.0);
    CheckTrig(5, 6, -1.0);
    CheckTrig(-5, 6, 1.0);
    CheckTrig(1, 5, 1.0);
    CheckTrig(7, 8, 1.0);
    CheckTrig(-7, 8, 1.0);
    CheckTrig(3, 8, 1.0);
    if (failures != 0) {
        std::printf("FAILED cases=%d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
"""


def test_real_fft_root_negative_phase_and_overflow(tmp_path):
    """Compile the real RealFftRoot and check normalization/overflow-free turns."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for real fft root compile test")
    tu = tmp_path / "real_root_check.cpp"
    tu.write_text(STUBS + DRIVER, encoding="utf-8")
    executable = tmp_path / "real_root_check"
    subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMMON_HOST), str(tu), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True)
