# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests verifying blockIdx bounds in arch35 R2C and C2R FFT kernels."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

MOCK_ASCEND_HEADER = """#pragma once
#include <cstddef>
#include <cstdint>
#define __gm__
#define __global__
#define __aicore__
#define __simt_vf__
#define __simt_callee__
#define LAUNCH_BOUND(n)
#define KERNEL_TYPE_AIV_ONLY 0
#define KERNEL_TASK_TYPE_DEFAULT(k) ((void)(k))
namespace AscendC {
struct MockRuntime { int64_t bid; int64_t bnum; int64_t launches; };
inline MockRuntime g_rt{0, 1, 0};
inline int64_t GetBlockIdx() { return g_rt.bid; }
inline int64_t GetBlockNum() { return g_rt.bnum; }
template <typename T> struct GlobalTensor {};
struct CacheLine { static constexpr int ENTIRE_DATA_CACHE = 0; };
struct DcciDst { static constexpr int CACHELINE_OUT = 0; };
template <typename T, int C, int D>
inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
namespace Simt {
struct Dim3 { uint32_t x; uint32_t y; uint32_t z; };
template <int Axis> inline int64_t GetThreadIdx() { return 0; }
template <int Axis> inline int64_t GetThreadNum() { return 1; }
template <auto KernelFn, typename... Args>
inline void VF_CALL(Dim3, Args&&...) { ++g_rt.launches; }
}
}
"""

R2C_DRIVER = r"""#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

#define __NPU_ARCH__ 3510
#include "rfft1_d_fft_kernel.h"

static int64_t InvokeR2C(int64_t bid, int64_t bnum)
{
    alignas(8) uint8_t tiling[1024]{};
    int64_t batch = 4;
    int64_t fftN = 4;
    int32_t stages = 1;
    int32_t radix = 2;
    int64_t mVal = 1;
    std::memcpy(tiling + 0, &batch, sizeof(batch));
    std::memcpy(tiling + 8, &fftN, sizeof(fftN));
    std::memcpy(tiling + 16, &stages, sizeof(stages));
    std::memcpy(tiling + 64, &radix, sizeof(radix));
    std::memcpy(tiling + 64 + MAX_FFT_STAGES * 4, &mVal, sizeof(mVal));
    float inB[64]{};
    float dftB[64]{};
    float twB[64]{};
    float postB[64]{};
    float radB[64]{};
    float outB[64]{};
    float wsB[64]{};
    AscendC::g_rt = {bid, bnum, 0};
    FftR2CKernelMultiCore op;
    op.Init(inB, dftB, twB, postB, radB, outB, wsB, tiling);
    op.Process();
    return AscendC::g_rt.launches;
}

int main()
{
    assert(InvokeR2C(0, 2) == 4);
    assert(InvokeR2C(1, 2) == 4);
    assert(InvokeR2C(-1, 2) == 0);
    assert(InvokeR2C(2, 2) == 0);
    assert(InvokeR2C(1, 0) == 0);
    assert(InvokeR2C(1, -2) == 0);
    assert(InvokeR2C(0, 0) == 4);
    std::cout << "R2C_BLOCKIDX_OK\n";
    return 0;
}
"""

C2R_DRIVER = r"""#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

#define __NPU_ARCH__ 3510
#include "irfft1_d_fft_kernel.h"

static int64_t InvokeC2R(int64_t bid, int64_t bnum)
{
    alignas(8) uint8_t tiling[1024]{};
    int64_t batch = 4;
    int64_t fftN = 4;
    int32_t stages = 2;
    int32_t radices[2] = {2, 2};
    int64_t mVals[2] = {2, 1};
    std::memcpy(tiling + 0, &batch, sizeof(batch));
    std::memcpy(tiling + 8, &fftN, sizeof(fftN));
    std::memcpy(tiling + 16, &stages, sizeof(stages));
    for (int32_t i = 0; i < 2; ++i) {
        std::memcpy(tiling + 64 + i * 4, &radices[i], sizeof(int32_t));
        std::memcpy(
            tiling + 64 + MAX_FFT_STAGES * 4 + i * 8, &mVals[i], sizeof(int64_t));
    }
    float inB[64]{};
    float fftB[64]{};
    float twB[64]{};
    float radB[64]{};
    float outB[64]{};
    float wsB[64]{};
    AscendC::g_rt = {bid, bnum, 0};
    FftC2RKernelMultiCore op;
    op.Init(inB, fftB, twB, radB, outB, wsB, tiling);
    op.Process();
    return AscendC::g_rt.launches;
}

int main()
{
    assert(InvokeC2R(0, 2) == 6);
    assert(InvokeC2R(1, 2) == 6);
    assert(InvokeC2R(-1, 2) == 0);
    assert(InvokeC2R(2, 2) == 0);
    assert(InvokeC2R(1, 0) == 0);
    assert(InvokeC2R(1, -3) == 0);
    assert(InvokeC2R(0, 0) == 6);
    std::cout << "C2R_BLOCKIDX_OK\n";
    return 0;
}
"""


def _build_and_run(tmp_path, include_subdir, source_code, tag):
    """Compile a standalone kernel driver with g++ and assert output marker."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch35 blockIdx guard host tests")
    stubs = tmp_path / (tag + "_stubs")
    (stubs / "simt_api").mkdir(parents=True, exist_ok=True)
    (stubs / "kernel_operator.h").write_text(MOCK_ASCEND_HEADER, encoding="utf-8")
    (stubs / "simt_api" / "asc_simt.h").write_text("#pragma once\n", encoding="utf-8")

    cpp_file = tmp_path / (tag + ".cpp")
    cpp_file.write_text(source_code, encoding="utf-8")
    exe_file = tmp_path / (tag + ".out")

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(stubs),
        "-I" + str(REPO_ROOT / include_subdir),
        str(cpp_file),
        "-o",
        str(exe_file),
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(exe_file)], capture_output=True, text=True, check=True)
    assert tag in res.stdout, res.stdout + res.stderr


def test_r2c_kernel_guards_out_of_range_block_idx(tmp_path):
    """Out-of-range blockIdx exits early in arch35 R2C kernel."""
    _build_and_run(tmp_path, "src/rfft1_d/arch35/fft", R2C_DRIVER, "R2C_BLOCKIDX_OK")


def test_c2r_kernel_guards_out_of_range_block_idx(tmp_path):
    """Out-of-range blockIdx exits early in arch35 C2R kernel."""
    _build_and_run(tmp_path, "src/irfft1_d/arch35/fft", C2R_DRIVER, "C2R_BLOCKIDX_OK")
