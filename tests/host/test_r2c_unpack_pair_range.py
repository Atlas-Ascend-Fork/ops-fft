# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the arch32 R2C pair unpack with mirrored inputs and FP32 flush-to-zero."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNPACK = ROOT / "src/rfft1_d/arch32/rfft1_d_r2c_unpack.h"

HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#define __aicore__
constexpr int TILE_LENGTH = 4096;
template<class T> struct LocalTensor {
    T *data;
    LocalTensor operator[](int i) const { return {data + i}; }
};
using Vec = LocalTensor<float>;
float Fp(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? 0.f : x; }
void Gather(Vec d, Vec x, int, int, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = x.data[n - 1 - i];
}
void Duplicate(Vec d, float x, int n) { std::fill_n(d.data, n, x); }
void Adds(Vec d, Vec x, float a, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = Fp(x.data[i] + a);
}
void Abs(Vec d, Vec x, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = std::abs(x.data[i]);
}
void Max(Vec d, Vec x, Vec y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = std::max(x.data[i], y.data[i]);
}
void Maxs(Vec d, Vec x, float y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = std::max(x.data[i], y);
}
void Mins(Vec d, Vec x, float y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = std::min(x.data[i], y);
}
void Muls(Vec d, Vec x, float y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = Fp(x.data[i] * y);
}
void Add(Vec d, Vec x, Vec y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = Fp(x.data[i] + y.data[i]);
}
void Sub(Vec d, Vec x, Vec y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = Fp(x.data[i] - y.data[i]);
}
void Mul(Vec d, Vec x, Vec y, int n) {
    for (int i = 0; i < n; ++i) d.data[i] = Fp(x.data[i] * y.data[i]);
}

struct Queue {
    float data[4 * TILE_LENGTH] = {};
    int offset = 0;
    template<class T> LocalTensor<T> AllocTensor() {
        offset += 2 * TILE_LENGTH;
        assert(offset <= 4 * TILE_LENGTH);
        return {data + offset - 2 * TILE_LENGTH};
    }
};
template<class T> struct Unpack {
    Queue outQueueDst;
    int gatherLocal = 0;
    void StoreUnpackPairTile(Vec, Vec, int, Vec, Vec, Vec, Vec, int64_t, int64_t) {}
"""

TAIL = r"""
};

void Check(int n, int start, bool impulse) {
    const int count = std::min(n / 2, TILE_LENGTH);
    const float large = 0x1p127f;
    const float tiny = 0x1p-126f;
    const float top = std::numeric_limits<float>::max();
    const float values[] = {large, tiny, -large, -tiny, top, -top, std::nextafter(large, 0.f), -5.f};
    std::vector<float> xr(count);
    std::vector<float> xi(count);
    std::vector<float> yr(count);
    std::vector<float> yi(count);
    for (int k = 0; k < count; ++k) {
        int j = count - 1 - k;
        xr[k] = impulse ? large : values[k % 8];
        xi[k] = impulse ? 0.f : values[(k + 3) % 8];
        yr[j] = (k % 16 < 8 || impulse) ? xr[k] : -xr[k];
        yi[j] = k % 16 < 8 ? -xi[k] : xi[k];
        if (!impulse && k % 8 == 7) {
            yr[j] = 3.f;
            yi[j] = -0x1p126f;
        }
    }
    auto real = yr;
    auto imag = yi;
    Unpack<float> op;
    Vec yReal{yr.data()};
    Vec yImag{yi.data()};
    Vec xReal{xr.data()};
    Vec xImag{xi.data()};
    op.ComputeUnpackPairTile(yReal, count, yImag, xImag, xReal, start, 0);
    const float *a = op.outQueueDst.data;
    const float *b = a + 2 * TILE_LENGTH;
    for (int k = 0; k < count; ++k) {
        int j = count - 1 - k;
        bool dc = start + k == 0;
        double r = real[j];
        double i = imag[j];
        assert(a[k] == (dc ? xr[k] : (xr[k] + r) * 0.5));
        assert(a[TILE_LENGTH + k] == (dc ? 0. : (xi[k] - i) * 0.5));
        assert(b[k] == (dc ? xi[k] : (xi[k] + i) * 0.5));
        assert(b[TILE_LENGTH + k] == (dc ? 0. : (r - xr[k]) * 0.5));
    }
}

int main() {
    for (int n : {256, 2048, 32768}) {
        for (int i = 0; i < n / 2; i += TILE_LENGTH) {
            Check(n, i, true);
            Check(n, i, false);
        }
    }
}
"""


def test_unpack_pair_range(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ required for R2C pair unpack")
    header = UNPACK.read_text(encoding="utf-8")
    start = header.index("template<bool ReverseDiff>")
    end = header.index("__aicore__ inline void ProcessUnpackPairTile(", start)
    source = tmp_path / "unpack.cpp"
    source.write_text(HEAD + header[start:end] + TAIL, encoding="utf-8")
    binary = tmp_path / "unpack"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True
    )
    subprocess.run([str(binary)], check=True)
