#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host regression tests for arch35 C2C mixed-radix Stockham overflow and radix guard."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_HEADER = REPO_ROOT / "src" / "fft1_d" / "arch35" / "mix" / "fft1_d_c2c_mix_kernel.h"
TILING_HEADER = REPO_ROOT / "src" / "common" / "tiling" / "fft_all_mix_tiling_data.h"

STUB_KERNEL_OPERATOR_H = r"""
#pragma once
#include <cstdint>
namespace AscendC {
enum class CacheLine { ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
constexpr int PIPE_V = 1;
template <typename T> struct GlobalTensor {};
template <typename T, CacheLine, DcciDst>
inline void DataCacheCleanAndInvalid(GlobalTensor<T> &) {}
template <int Pipe> inline void PipeBarrier() {}
inline int64_t GetBlockIdx() { return 0; }
inline int64_t GetBlockNum() { return 1; }
}
"""

STUB_SIMT_H = r"""
#pragma once
#include <cstdint>
struct Dim3Stub { int64_t x; int64_t y; int64_t z; };
inline Dim3Stub threadIdx{0, 0, 0};
inline Dim3Stub blockDim{1, 1, 1};
struct dim3 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    explicit dim3(uint32_t vx = 1, uint32_t vy = 1, uint32_t vz = 1) : x(vx), y(vy), z(vz) {}
};
inline void asc_syncthreads() {}
template <auto Fn, typename... Args>
inline void asc_vf_call(dim3, Args... args) {
    threadIdx.x = 0;
    blockDim.x = 1;
    Fn(args...);
}
"""

HARNESS_CPP = r"""
#define __NPU_ARCH__ 3510
#define __gm__
#define __ubuf__
#define __global__
#define __vector__
#define __simt_vf__
#define __simt_callee__
#define __launch_bounds__(x)

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "fft1_d_c2c_mix_kernel.h"

namespace {
constexpr double PI = 3.14159265358979323846;

std::vector<float> BuildDft(int radix)
{
    std::vector<float> mat(static_cast<size_t>(radix) * radix * 2U, 0.0f);
    for (int q = 0; q < radix; ++q) {
        for (int p = 0; p < radix; ++p) {
            double ang = -2.0 * PI * static_cast<double>(q * p) / static_cast<double>(radix);
            size_t off = (static_cast<size_t>(q) * radix + static_cast<size_t>(p)) * 2U;
            mat[off] = static_cast<float>(std::cos(ang));
            mat[off + 1U] = static_cast<float>(std::sin(ang));
        }
    }
    return mat;
}

std::vector<float> BuildTwiddle(int radix, int prev)
{
    int len = radix * prev;
    std::vector<float> tw(static_cast<size_t>(radix) * prev * 2U, 0.0f);
    for (int p = 0; p < radix; ++p) {
        for (int j = 0; j < prev; ++j) {
            double ang = -2.0 * PI * static_cast<double>(p * j) / static_cast<double>(len);
            size_t off = (static_cast<size_t>(p) * prev + static_cast<size_t>(j)) * 2U;
            tw[off] = static_cast<float>(std::cos(ang));
            tw[off + 1U] = static_cast<float>(std::sin(ang));
        }
    }
    return tw;
}

std::vector<double> RefDft(const std::vector<float> &in, int n, bool scaleOut)
{
    std::vector<double> out(static_cast<size_t>(n) * 2U, 0.0);
    double inv = scaleOut ? (1.0 / static_cast<double>(n)) : 1.0;
    for (int k = 0; k < n; ++k) {
        double re = 0.0;
        double im = 0.0;
        for (int j = 0; j < n; ++j) {
            double ang = -2.0 * PI * static_cast<double>(k * j) / static_cast<double>(n);
            double c = std::cos(ang);
            double s = std::sin(ang);
            double xr = static_cast<double>(in[static_cast<size_t>(j) * 2U]);
            double xi = static_cast<double>(in[static_cast<size_t>(j) * 2U + 1U]);
            re += xr * c - xi * s;
            im += xr * s + xi * c;
        }
        out[static_cast<size_t>(k) * 2U] = re * inv;
        out[static_cast<size_t>(k) * 2U + 1U] = im * inv;
    }
    return out;
}

void RunSingleStage(int radix, std::vector<float> &in, std::vector<float> &out, bool scaleOut,
                    int prev = 1)
{
    int n = radix * prev;
    auto dft = BuildDft(radix);
    auto tw = BuildTwiddle(radix, prev);
    if (radix == 2) {
        if (scaleOut) {
            stockhamForwardRadix2<true, false>(in.data(), tw.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        } else {
            stockhamForwardRadix2<false, false>(in.data(), tw.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        }
    } else if (radix == 3) {
        if (scaleOut) {
            stockhamForwardRadix3<true, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        } else {
            stockhamForwardRadix3<false, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        }
    } else if (radix == 5) {
        if (scaleOut) {
            stockhamForwardRadix5<true, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        } else {
            stockhamForwardRadix5<false, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        }
    } else if (radix == 7) {
        if (scaleOut) {
            stockhamForwardRadix7<true, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        } else {
            stockhamForwardRadix7<false, false>(in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, prev, prev);
        }
    } else {
        if (scaleOut) {
            stockhamForwardGeneral<true, false>(
                in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, radix, prev, prev);
        } else {
            stockhamForwardGeneral<false, false>(
                in.data(), tw.data(), dft.data(), out.data(), 1, 1, n, 0, n, radix, prev, prev);
        }
    }
}

bool CheckClose(const char *tag, const std::vector<float> &got, const std::vector<double> &ref, double relTol)
{
    double maxMag = 1.0;
    for (double v : ref) {
        maxMag = std::max(maxMag, std::fabs(v));
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::cerr << tag << " non-finite at idx=" << i << " got=" << got[i] << " ref=" << ref[i] << "\n";
            return false;
        }
        if (std::fabs(static_cast<double>(got[i]) - ref[i]) > relTol * maxMag) {
            std::cerr << tag << " mismatch at idx=" << i << " got=" << got[i] << " ref=" << ref[i] << "\n";
            return false;
        }
    }
    return true;
}

bool TestRadix2TwiddleAndScaleOverflow()
{
    // N = 4, stage 2 (radix=2, prev=2): j=1 uses twiddle w1 = (0, -1) and also test explicit 45-deg twiddle.
    // Use explicit 45-deg twiddle (cos(pi/4), sin(pi/4)) with v = (2.5e38, -2.5e38), u = (-2.0e38, 0):
    // v * w = (3.535e38, 0) overflows float in raw vRe*wRe - vIm*wIm, yet u + v*w = +1.535e38 is finite!
    constexpr float c45 = 0.70710678f;
    std::vector<float> in = {-2.0e38f, 0.0f, 2.5e38f, -2.5e38f};
    std::vector<float> tw = {1.0f, 0.0f, c45, c45};
    std::vector<float> out(4U, 0.0f);
    stockhamForwardRadix2<false, false>(in.data(), tw.data(), out.data(), 1, 1, 2, 0, 2, 1, 1);
    double tRe = 2.5e38 * static_cast<double>(c45) - (-2.5e38) * static_cast<double>(c45);
    double exp0 = -2.0e38 + tRe;
    if (!std::isfinite(out[0]) || std::fabs(static_cast<double>(out[0]) - exp0) > 1e-4 * std::fabs(exp0) ||
        !std::isfinite(out[1]) || std::fabs(static_cast<double>(out[1])) > 1e33) {
        std::cerr << "Radix2 twiddle overflow failed: got=(" << out[0] << "," << out[1] << ") exp0=" << exp0 << "\n";
        return false;
    }

    // SCALE_OUT=true with u = (3e38, 0), v = (3e38, 0) => (u+v)/2 = 3e38 (raw u+v overflows to +Inf).
    std::vector<float> inS = {3.0e38f, 0.0f, 3.0e38f, 0.0f};
    std::vector<float> outS(4U, 0.0f);
    RunSingleStage(2, inS, outS, true);
    return CheckClose("Radix2ScaleOut", outS, RefDft(inS, 2, true), 1e-5);
}

bool TestCancellingRadices()
{
    // Radix 3: b0 + b1 = 3.6e38 (+Inf), then + b2 (-1.8e38) cancels back to +1.8e38!
    {
        std::vector<float> in = {1.8e38f, 0.0f, 1.8e38f, 0.0f, -1.8e38f, 0.0f};
        std::vector<float> out(6U, 0.0f);
        RunSingleStage(3, in, out, false);
        if (!CheckClose("Radix3Cancel", out, RefDft(in, 3, false), 1e-4)) {
            return false;
        }
        RunSingleStage(3, in, out, true);
        if (!CheckClose("Radix3ScaleOut", out, RefDft(in, 3, true), 1e-4)) {
            return false;
        }
    }
    // Radix 5: prefix sum 1.0+1.0+1.0+0.6 = 3.6e38 (+Inf), cancelled by -1.8e38 (all bins <= 2.90e38).
    {
        std::vector<float> in = {1.0e38f, 0.0f, 1.0e38f, 0.0f, 1.0e38f, 0.0f, 0.6e38f, 0.0f, -1.8e38f, 0.0f};
        std::vector<float> out(10U, 0.0f);
        RunSingleStage(5, in, out, false);
        if (!CheckClose("Radix5Cancel", out, RefDft(in, 5, false), 1e-4)) {
            return false;
        }
    }
    // Radix 7: 6 * 0.6e38 = 3.6e38 (+Inf), cancelled by -2.4e38 (all bins <= 2.92e38).
    {
        std::vector<float> in = {
            0.6e38f, 0.0f, 0.6e38f, 0.0f, 0.6e38f, 0.0f, 0.6e38f, 0.0f,
            0.6e38f, 0.0f, 0.6e38f, 0.0f, -2.4e38f, 0.0f,
        };
        std::vector<float> out(14U, 0.0f);
        RunSingleStage(7, in, out, false);
        if (!CheckClose("Radix7Cancel", out, RefDft(in, 7, false), 1e-4)) {
            return false;
        }
    }
    // General radix 11: 10 * 0.36e38 = 3.6e38 (+Inf), cancelled by -2.5e38 (all bins <= 2.83e38) + SCALE_OUT=true.
    {
        std::vector<float> in(22U, 0.0f);
        for (size_t i = 0; i < 10U; ++i) {
            in[i * 2U] = 0.36e38f;
        }
        in[20U] = -2.5e38f;
        std::vector<float> out(22U, 0.0f);
        RunSingleStage(11, in, out, false);
        if (!CheckClose("GeneralR11Cancel", out, RefDft(in, 11, false), 1e-4)) {
            return false;
        }
        std::vector<float> inAll(22U, 0.0f);
        for (size_t i = 0; i < 11U; ++i) {
            inAll[i * 2U] = 2.5e38f;
        }
        RunSingleStage(11, inAll, out, true);
        if (!CheckClose("GeneralR11ScaleOut", out, RefDft(inAll, 11, true), 1e-4)) {
            return false;
        }
    }
    return true;
}

bool TestSubnormalAndGenuineOverflowAndRadixBound()
{
    // Subnormal inputs must stay on fast path: 5e-44f / 128 < 0.5 * FLT_TRUE_MIN would flush every term to 0.
    {
        std::vector<float> in = {5.0e-44f, 0.0f, 5.0e-44f, 0.0f, 5.0e-44f, 0.0f};
        std::vector<float> out(6U, 0.0f);
        RunSingleStage(3, in, out, false);
        const double exp0 = 1.5e-43;
        if (std::fabs(static_cast<double>(out[0]) - exp0) > 1.5e-44) {
            std::cerr << "Subnormal fast path drifted or underflowed: got=" << out[0] << " exp=" << exp0 << "\n";
            return false;
        }
    }
    // Genuine mathematical overflow (> FLT_MAX) must still yield +Inf.
    {
        std::vector<float> in = {2.5e38f, 0.0f, 2.5e38f, 0.0f, 2.5e38f, 0.0f};
        std::vector<float> out(6U, 0.0f);
        RunSingleStage(3, in, out, false);
        if (!std::isinf(out[0]) || out[0] <= 0.0f) {
            std::cerr << "Genuine overflow did not yield +Inf: got=" << out[0] << "\n";
            return false;
        }
    }
    // Out-of-bounds radix (> 20) must return safely without writing UB arrays or output.
    {
        std::vector<float> dummy(64U, 0.0f);
        std::vector<float> sentinel(4U, -42.0f);
        stockhamForwardGeneral<false, false>(
            dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 1, 1, 23, 0, 23, 23, 1, 1);
        if (sentinel[0] != -42.0f) {
            std::cerr << "Radix > 20 guard failed to no-op\n";
            return false;
        }
    }
    return true;
}
} // namespace

int main()
{
    if (!TestRadix2TwiddleAndScaleOverflow()) {
        return 1;
    }
    if (!TestCancellingRadices()) {
        return 2;
    }
    if (!TestSubnormalAndGenuineOverflowAndRadixBound()) {
        return 3;
    }
    std::cout << "MIX_C2C_OVERFLOW_TESTS_PASSED\n";
    return 0;
}
"""


def _compile_and_run(opt_flag: str) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise unittest.SkipTest("No host C++ compiler found")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "kernel_operator.h").write_text(STUB_KERNEL_OPERATOR_H, encoding="utf-8")
        simt_dir = root / "simt_api"
        simt_dir.mkdir()
        (simt_dir / "asc_simt.h").write_text(STUB_SIMT_H, encoding="utf-8")
        (root / "fft_all_mix_tiling_data.h").write_text(
            TILING_HEADER.read_text(encoding="utf-8"), encoding="utf-8"
        )
        (root / "fft1_d_c2c_mix_kernel.h").write_text(
            KERNEL_HEADER.read_text(encoding="utf-8"), encoding="utf-8"
        )
        src = root / "harness.cpp"
        src.write_text(HARNESS_CPP, encoding="utf-8")
        exe = root / "harness"
        cmd = [
            compiler,
            "-std=c++17",
            opt_flag,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root),
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            raise AssertionError(f"Compilation failed ({opt_flag}):\n{comp.stderr}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise AssertionError(f"Harness failed ({opt_flag}, rc={run.returncode}):\n{run.stderr}")


class TestFft1DC2CMixOverflow(unittest.TestCase):
    """Host C++17 regression tests for arch35 C2C mixed-radix overflow recovery."""

    def test_overflow_recovery_o0(self) -> None:
        _compile_and_run("-O0")

    def test_overflow_recovery_o2(self) -> None:
        _compile_and_run("-O2")


if __name__ == "__main__":
    unittest.main()
