# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: int64_t SIMT index arithmetic in fft1_d_c2c_mix_kernel.h."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_HEADERS = {
    "kernel_operator.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "#define __gm__\n"
        "#define __ubuf__\n"
        "#define __global__\n"
        "#define __vector__\n"
        "#define __aicore__\n"
        "constexpr int PIPE_V = 0;\n"
        "namespace AscendC {\n"
        "template <typename T> struct GlobalTensor {};\n"
        "struct CacheLine { static constexpr int ENTIRE_DATA_CACHE = 0; };\n"
        "struct DcciDst { static constexpr int CACHELINE_OUT = 0; };\n"
        "template <typename T, int A, int B>\n"
        "inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}\n"
        "inline int64_t GetBlockIdx() { return 0; }\n"
        "inline int64_t GetBlockNum() { return 1; }\n"
        "template <int P> inline void PipeBarrier() {}\n"
        "}\n"
    ),
    "simt_api/asc_simt.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "#define __simt_vf__\n"
        "#define __simt_callee__\n"
        "#define __launch_bounds__(x)\n"
        "struct dim3 { unsigned int x; explicit dim3(unsigned int v) : x(v) {} };\n"
        "struct SimtCoord { int64_t x; };\n"
        "inline SimtCoord threadIdx{0};\n"
        "inline SimtCoord blockDim{1};\n"
        "inline void asc_syncthreads() {}\n"
        "template <void (*Fn)(float*, float*, float*, int64_t, int64_t, int64_t,\n"
        "                     int64_t, int64_t, int64_t, int64_t), typename... Args>\n"
        "inline void asc_vf_call(dim3, Args&&...) {}\n"
        "template <void (*Fn)(float*, float*, float*, float*, int64_t, int64_t,\n"
        "                     int64_t, int64_t, int64_t, int64_t, int64_t), typename... Args>\n"
        "inline void asc_vf_call(dim3, Args&&...) {}\n"
        "template <void (*Fn)(float*, float*, float*, float*, int64_t, int64_t,\n"
        "                     int64_t, int64_t, int64_t, int64_t, int64_t, int64_t),\n"
        "          typename... Args>\n"
        "inline void asc_vf_call(dim3, Args&&...) {}\n"
    ),
}

TEST_DRIVER = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sys/mman.h>

#define __NPU_ARCH__ 3510
#include "fft1_d_c2c_mix_kernel.h"

int main() {
    const int64_t N = int64_t(1) << 27;
    const int64_t batch = 32;
    const int64_t len = 2;
    const int64_t prev = 1;
    const int64_t part = N / 2;
    const size_t buf_bytes = static_cast<size_t>(batch) * N * 2 * sizeof(float);
    const size_t tw_bytes = static_cast<size_t>(N) * 2 * sizeof(float);

    auto* in = static_cast<float*>(mmap(
        nullptr, buf_bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    auto* out = static_cast<float*>(mmap(
        nullptr, buf_bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    auto* tw = static_cast<float*>(mmap(
        nullptr, tw_bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (in == MAP_FAILED || out == MAP_FAILED || tw == MAP_FAILED) {
        std::cout << "SKIP_MMAP\n";
        return 0;
    }

    const int64_t per_batch = (N / len) * prev;
    const int64_t bid = 31;
    const int64_t base = bid * N;
    in[base * 2] = 3.0f;
    in[base * 2 + 1] = 0.5f;
    in[(base + part) * 2] = 1.0f;
    in[(base + part) * 2 + 1] = -0.25f;
    tw[prev * 2] = 1.0f;
    tw[prev * 2 + 1] = 0.0f;

    threadIdx.x = bid * per_batch;
    blockDim.x = batch * per_batch;
    stockhamForwardRadix2<false, false>(in, tw, out, batch, 1, N, 0, len, prev, part);

    const float y0_re = out[base * 2];
    const float y0_im = out[base * 2 + 1];
    const float y1_re = out[(base + prev) * 2];
    const float y1_im = out[(base + prev) * 2 + 1];
    assert(std::fabs(y0_re - 4.0f) < 1e-6f);
    assert(std::fabs(y0_im - 0.25f) < 1e-6f);
    assert(std::fabs(y1_re - 2.0f) < 1e-6f);
    assert(std::fabs(y1_im - 0.75f) < 1e-6f);

    munmap(in, buf_bytes);
    munmap(out, buf_bytes);
    munmap(tw, tw_bytes);
    std::cout << "INT64_RADIX2_PASS\n";
    return 0;
}
"""


def test_stockham_radix2_int64_high_batch_offset(tmp_path):
    """batch*perBatch >= 2^31 且元素下标超过 INT32_MAX 时不发生 32 位溢出。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft1d c2c mix int64 index test")
    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_mix_int64"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "src" / "common" / "tiling"),
        "-I" + str(ROOT / "src" / "fft1_d" / "arch35" / "mix"),
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    if "SKIP_MMAP" in run.stdout:
        pytest.skip("Sparse 32 GiB mmap unavailable in container")
    assert "INT64_RADIX2_PASS" in run.stdout, run.stdout + run.stderr
