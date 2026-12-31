# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise small FFT inputs with FP32 flush-to-zero at intermediate steps."""

import shutil
import subprocess
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[2] / "src/common/host"
DRIVER = r"""
#include "fft_tiny_input.h"
#include <cassert>
#include <limits>

constexpr float S = 0x1p-126f;
constexpr double TAU = 6.283185307179586;

float Flush(float value)
{
    return std::fabs(value) < S ? 0.0f : value;
}

void CheckTwoDimensions()
{
    std::vector<float> values(32 * 32 * 2);
    for (int i = 0; i < 32; ++i) {
        values[2 * i] = 1.5f * S;
        values[2 * (32 + i)] = -1.25f * S;
    }
    OpsFft::TinyFftInput input(values.data(), values.size() * sizeof(float));
    const float* x = input.Data();
    float dc = 0;
    for (int i = 0; i < 32; ++i) {
        dc += Flush(x[2 * i] + x[2 * (32 + i)]);
    }
    input.Restore(&dc, sizeof(dc));
    assert(dc == 8 * S);
}

void CheckRealForward()
{
    constexpr int n = 4096;
    std::vector<float> values(n, S);
    OpsFft::TinyFftInput input(values.data(), n * sizeof(float));
    const float* x = input.Data();
    std::vector<float> output(n + 3);
    output[n + 2] = 42;
    for (int i = 0; i < n; ++i) {
        output[0] += x[i];
        const float phase = std::cos(5 * TAU * i / n);
        const float term = Flush(x[i] * phase);
        if (i == n / 8) {
            assert(term != 0.0f);
        }
        output[10] += term;
    }
    input.Restore(output.data(), (n + 2) * sizeof(float));
    assert(output[0] == n * S && std::fabs(output[10]) < output[0] * 1e-5f);
    assert(output[n + 2] == 42 && values[0] == S);
}

void CheckRealInverse()
{
    constexpr int n = 2048;
    std::vector<float> spectrum(n + 2);
    spectrum[0] = 4 * S;
    spectrum[2] = S;
    OpsFft::TinyFftInput input(spectrum.data(), (n + 2) * sizeof(float));
    const float* x = input.Data();
    for (int i = 0; i < n; ++i) {
        const float phase = std::cos(TAU * i / n);
        spectrum[i] = x[0] + 2 * Flush(x[2] * phase);
    }
    input.Restore(spectrum.data(), n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        assert(std::fabs(spectrum[i] / S - (4 + 2 * std::cos(TAU * i / n))) < 1e-6);
    }
}

void CheckLayout(int n, bool vertical)
{
    constexpr int batch = 8;
    std::vector<float> values(n * batch * 2);
    auto index = [=](int b, int i) { return 2 * (vertical ? i * batch + b : b * n + i); };
    for (int b = 0; b < batch; ++b) {
        values[index(b, 0)] = values[index(b, 0) + 1] = 4 * S;
        values[index(b, 1)] = S;
    }
    OpsFft::TinyFftInput input(values.data(), values.size() * sizeof(float));
    const float* x = input.Data();
    std::vector<float> output(values.size());
    for (int b = 0; b < batch; ++b) {
        for (int k = 0; k < n; ++k) {
            const float c = std::cos(TAU * k / n);
            const float s = std::sin(TAU * k / n);
            output[index(b, k)] = x[index(b, 0)] + Flush(c * x[index(b, 1)]);
            output[index(b, k) + 1] = x[index(b, 0) + 1] - Flush(s * x[index(b, 1)]);
        }
    }
    input.Restore(output.data(), output.size() * sizeof(float));
    for (int b = 0; b < batch; ++b) {
        for (int k = 0; k < n; ++k) {
            assert(std::fabs(output[index(b, k)] / S - (4 + std::cos(TAU * k / n))) < 1e-6);
            assert(std::fabs(output[index(b, k) + 1] / S - (4 - std::sin(TAU * k / n))) < 1e-6);
        }
    }
}

int main()
{
    CheckTwoDimensions();
    CheckRealForward();
    CheckRealInverse();
    for (int n : {4096, 8192, 32768}) {
        CheckLayout(n, false);
        CheckLayout(n, true);
    }
    float values[] = {0, 0};
    assert(OpsFft::TinyFftInput(values, sizeof(values)).Data() == values);
    values[0] = S;
    for (float v : {1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        values[1] = v;
        OpsFft::TinyFftInput input(values, sizeof(values));
        assert(input.Data() == values);
        input.Restore(values, sizeof(values));
        assert(values[0] == S);
    }
}
"""


def test_fft_tiny_input(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the host range checks")
    source = tmp_path / "tiny.cpp"
    source.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "tiny"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", HOST, source, "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True)
