# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: radix upper bound and divisibility checks in fft1_d_c2c_mix_kernel.h."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

KO_STUB = (
    "#pragma once\n"
    "#include <cstdint>\n"
    "#define __gm__\n#define __ubuf__\n#define __global__\n#define __vector__\n#define __aicore__\n"
    "constexpr int PIPE_V = 0;\n"
    "namespace AscendC {\n"
    "template <typename T> struct GlobalTensor {};\n"
    "struct CacheLine { static constexpr int ENTIRE_DATA_CACHE = 0; };\n"
    "struct DcciDst { static constexpr int CACHELINE_OUT = 0; };\n"
    "template <typename T, int A, int B> inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}\n"
    "inline int64_t GetBlockIdx() { return 0; }\n"
    "inline int64_t GetBlockNum() { return 1; }\n"
    "template <int P> inline void PipeBarrier() {}\n"
    "}\n"
)

SIMT_STUB = (
    "#pragma once\n"
    "#include <cstdint>\n"
    "#define __simt_vf__\n#define __simt_callee__\n#define __launch_bounds__(x)\n"
    "inline int g_mix_vf_count = 0;\n"
    "struct dim3 { unsigned int x; explicit dim3(unsigned int v) : x(v) {} };\n"
    "struct SimtCoord { int64_t x; };\n"
    "inline SimtCoord threadIdx{0}, blockDim{1};\n"
    "inline void asc_syncthreads() {}\n"
    "template <auto Fn, typename... Args> inline void asc_vf_call(dim3, Args&&...) { ++g_mix_vf_count; }\n"
)

CPP_DRIVER = r"""
#include <cassert>
#include <cstdint>
#define __NPU_ARCH__ 3510
#include "fft1_d_c2c_mix_kernel.h"

static int InvokeMix(int64_t fft_n, int32_t radix) {
    FftAllMixTilingData td{};
    td.batchSize = 1;
    td.fftN = fft_n;
    td.radixListLen = 1;
    td.outer = 1;
    int32_t radix_list[1] = {radix};
    float io[64]{};
    g_mix_vf_count = 0;
    fft_c2c_arch35_mix_multi_core(io, io, io, radix_list, io, io, reinterpret_cast<uint8_t*>(&td));
    return g_mix_vf_count;
}

int main() {
    assert(InvokeMix(20, 20) == 0);
    assert(InvokeMix(23, 23) == 0);
    assert(InvokeMix(10, 3) == 0);
    assert(InvokeMix(19, 19) == 1);
    return 0;
}
"""


def test_fft1d_mix_radix_upper_bound_and_divisibility(tmp_path):
    """Ensure radix > 19 or non-dividing radix exits before stockhamForwardGeneral."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft1d mix radix guard test")
    stub_dir = tmp_path / "mix_stubs"
    (stub_dir / "simt_api").mkdir(parents=True)
    (stub_dir / "kernel_operator.h").write_text(KO_STUB, encoding="utf-8")
    (stub_dir / "simt_api/asc_simt.h").write_text(SIMT_STUB, encoding="utf-8")
    drv = tmp_path / "mix_radix_guard.cpp"
    exe = tmp_path / "mix_radix_guard"
    drv.write_text(CPP_DRIVER, encoding="utf-8")
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(stub_dir),
        "-I" + str(ROOT / "src/common/tiling"),
        "-I" + str(ROOT / "src/fft1_d/arch35/mix"),
        str(drv),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
