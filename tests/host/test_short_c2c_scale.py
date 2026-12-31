# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Short C2C range checks using a sequential FP32 DFT and an FP64 reference."""

import shutil
import subprocess
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[2] / "src/common/host"
DRIVER = r"""
#include "fft_short_c2c_scale.h"
#include <cassert>
#include <complex>

using Complex = std::complex<double>;

void CheckComponent(float actual, double expected)
{
    // At 2^127 some non-DC components really are out of FP32 range.
    if (std::abs(expected) > std::numeric_limits<float>::max()) {
        assert(std::isinf(actual) && std::signbit(actual) == std::signbit(expected));
    } else {
        assert(std::abs(actual - expected) < 1e-5 * 0x1p127);
    }
}

void CheckTransform(int n, int sign, int shift)
{
    const float three[] = {1.0625f, 1.0625f, -0.5f};
    const float five[] = {1, 1, -1, 1, -1};
    std::vector<float> data(4 * n);
    data[1] = 1.0f;
    auto* row = data.data() + 2 * n;
    for (int j = 0; j < (n == 3 ? 3 : 5); ++j) {
        row[2 * ((j + shift) % n)] = (n == 3 ? three[j] : five[j]) * 0x1p127f;
    }
    const auto original = data;
    OpsFft::ShortC2CScale scale;
    const float* input = scale.Prepare(data.data(), n, 2);
    assert(data == original);
    assert(std::equal(input, input + 2 * n, data.begin()));
    std::vector<Complex> reference(n);
    for (int k = 0; k < n; ++k) {
        std::complex<float> sum{};
        for (int j = 0; j < n; ++j) {
            const auto phase = std::polar(1.0, sign * 2.0 * std::acos(-1.0) * k * j / n);
            reference[k] += static_cast<double>(original[2 * (n + j)]) * phase;
            sum += input[2 * (n + j)] * static_cast<std::complex<float>>(phase);
        }
        row[2 * k] = sum.real();
        row[2 * k + 1] = sum.imag();
    }
    scale.Restore(data.data());
    assert(data[1] == 1.0f);
    assert(row[0] == (n == 3 ? 1.625f : 1.0f) * 0x1p127f);
    for (int k = 0; k < n; ++k) {
        CheckComponent(row[2 * k], reference[k].real());
        CheckComponent(row[2 * k + 1], reference[k].imag());
    }
}

int main()
{
    for (int sign : {-1, 1}) {
        CheckTransform(3, sign, 1);
        for (int n : {3, 5, 7, 11, 13, 15, 17, 19, 21, 25, 27, 35, 49}) {
            CheckTransform(n, sign, 0);
        }
    }
    OpsFft::ShortC2CScale scale;
    float values[] = {1, 2, 3, 4, 5, 6};
    assert(scale.Prepare(values, 3, 1) == values);
    values[0] = 0x1p127f;
    values[1] = std::numeric_limits<float>::min();
    assert(scale.Prepare(values, 3, 1) == values);
    values[1] = std::numeric_limits<float>::infinity();
    assert(scale.Prepare(values, 3, 1) == values);
}
"""


def test_short_c2c_scale(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the C2C host test")
    source = tmp_path / "driver.cpp"
    source.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "driver"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", HOST, source, "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True)
