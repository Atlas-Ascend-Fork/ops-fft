# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Dump-check the FastDFT host DFT matrix: quadrant phases must be exact (issue #792)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp"
COMMON_HOST = ROOT / "src/common/host"

STUBS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <vector>

constexpr uint32_t NZ_BORDER = 8;
constexpr uint32_t NZ_BLOCK = 16;
constexpr uint32_t COMPLEX_PART = 2;
constexpr uint32_t RFFT_SYMMETRY_DIVISOR = 2;
constexpr uint32_t BACKWARD = 0;
constexpr uint32_t FORWARD = 2;
static const double INIT_VALUE = 0.;

constexpr double K_PI = 3.14159265358979323846;
constexpr double K_2PI = 2 * K_PI;
#define FFT_COMMON_CORE_H
#include "fft_real_root.h"

using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
struct Rfft1DTilingData {
    uint32_t length;
    uint32_t batchesPerCore;
    uint32_t leftOverBatches;
    uint32_t dftRealOverallSize;
};
"""

DRIVER = r"""
static int failures = 0;

static void Expect(float got, double exp, bool exact, const char* what, long long n,
                   long long i, long long j, int part) {
    bool ok = false;
    if (exact) {
        ok = got == static_cast<float>(exp);
    } else {
        const double diff = static_cast<double>(got) - exp;
        const double tol = 1e-6 * (exp > 0 ? exp : -exp);
        ok = diff <= tol && -diff <= tol;
    }
    if (!ok) {
        if (failures < 10) {
            std::printf("MISMATCH n=%lld i=%lld j=%lld part=%d %s got=%.9g exp=%.9g\n",
                        n, i, j, part, what, static_cast<double>(got), exp);
        }
        failures++;
    }
}

static size_t Locate(long long i, size_t jf, bool dense, size_t rowStride, size_t fftLenPadRow) {
    if (dense) {
        return static_cast<size_t>(i) * rowStride + jf;
    }
    return (jf / NZ_BORDER) * (fftLenPadRow * NZ_BORDER) +
           static_cast<size_t>(i) * NZ_BORDER + jf % NZ_BORDER;
}

int main() {
    struct Case { long long n; long long norm; };
    const Case cases[] = {{8, 0}, {24, 1}, {40, 2}, {32, 0}, {1024, 0}};
    for (const Case& cs : cases) {
        std::vector<float> m = Rfft1DDftGen(cs.n, cs.norm);
        double normParam = 1.0;
        if (cs.norm != BACKWARD) {
            normParam = cs.norm == FORWARD ? normParam / static_cast<double>(cs.n)
                                           : normParam / std::sqrt(static_cast<double>(cs.n));
        }
        const size_t fftOut = cs.n / RFFT_SYMMETRY_DIVISOR + 1;
        const bool hasNyquist = cs.n % RFFT_SYMMETRY_DIVISOR == 0;
        const size_t trigBins = hasNyquist ? fftOut - 1 : fftOut;
        const bool dense = cs.n % NZ_BLOCK != 0 && cs.n % NZ_BLOCK <= NZ_BORDER;
        const size_t fftLenPad = cs.n + (NZ_BORDER - cs.n % NZ_BORDER);
        const size_t fftLenPadRow = cs.n + (NZ_BLOCK - cs.n % NZ_BLOCK);
        const size_t rowStride = dense ? COMPLEX_PART * fftOut : fftLenPad;
        for (long long i = 0; i < cs.n; ++i) {
            for (size_t j = 0; j < trigBins; ++j) {
                const long long phase = (i * static_cast<long long>(j)) % cs.n;
                double expReal;
                double expImag;
                bool exact = true;
                if (phase == 0) {
                    expReal = normParam;
                    expImag = 0.0;
                } else if (2 * phase == cs.n) {
                    expReal = -normParam;
                    expImag = 0.0;
                } else if (4 * phase == cs.n) {
                    expReal = 0.0;
                    expImag = -normParam;
                } else if (4 * phase == 3 * cs.n) {
                    expReal = 0.0;
                    expImag = normParam;
                } else {
                    exact = false;
                    const double angle = -2.0 * K_PI * static_cast<double>(i) *
                        static_cast<double>(j) / static_cast<double>(cs.n);
                    expReal = normParam * std::cos(angle);
                    expImag = normParam * std::sin(angle);
                }
                Expect(m[Locate(i, COMPLEX_PART * j, dense, rowStride, fftLenPadRow)],
                       expReal, exact, "trig", cs.n, i, static_cast<long long>(j), 0);
                Expect(m[Locate(i, COMPLEX_PART * j + 1, dense, rowStride, fftLenPadRow)],
                       expImag, exact, "trig", cs.n, i, static_cast<long long>(j), 1);
            }
            if (hasNyquist) {
                const double exp = i % 2 == 0 ? normParam : -normParam;
                Expect(m[Locate(i, COMPLEX_PART * trigBins, dense, rowStride, fftLenPadRow)],
                       exp, true, "nyq", cs.n, i, static_cast<long long>(trigBins), 0);
                Expect(m[Locate(i, COMPLEX_PART * trigBins + 1, dense, rowStride, fftLenPadRow)],
                       0.0, true, "nyq", cs.n, i, static_cast<long long>(trigBins), 1);
            }
        }
        std::printf("case n=%lld norm=%lld dense=%d done, failures so far=%d\n", cs.n, cs.norm,
                    dense ? 1 : 0, failures);
    }
    return failures == 0 ? 0 : 1;
}
"""


def _slice_source(src_text):
    """Keep DftMatrPadLen .. Rfft1DDftGen; everything else comes from STUBS."""
    start = src_text.index("template <uint32_t Pad>")
    end = src_text.index('extern "C" __global__')
    return src_text[start:end]


def test_fast_dft_dft_gen_quadrant_dump(tmp_path):
    """Compile the real Rfft1DDftGen + RealFftRoot and verify exact quadrant roots."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fast dft quadrant dump compile test")
    tu = tmp_path / "fast_dft_gen.cpp"
    tu.write_text(STUBS + _slice_source(SOURCE.read_text(encoding="utf-8")) + DRIVER,
                  encoding="utf-8")
    executable = tmp_path / "fast_dft_gen"
    subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMMON_HOST), str(tu), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True)
