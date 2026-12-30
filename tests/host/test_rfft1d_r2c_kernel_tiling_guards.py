# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for arch35 R2C kernel tiling stage validation (issue #1154)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

KERNEL_OP_STUB = """#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#define __gm__
#define __global__
#define __aicore__
#define __simt_vf__
#define __simt_callee__
#define LAUNCH_BOUND(x)
#define KERNEL_TYPE_AIV_ONLY 0
#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)(x))
namespace AscendC {
inline int64_t g_block_idx = 0;
inline int64_t g_block_num = 1;
inline int64_t g_vf_calls = 0;
inline int64_t GetBlockIdx() { return g_block_idx; }
inline int64_t GetBlockNum() { return g_block_num; }
template <typename T> struct GlobalTensor {};
enum class CacheLine { ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
template <typename T, CacheLine C, DcciDst D>
inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
namespace Simt {
struct Dim3 { uint32_t x; uint32_t y; uint32_t z; };
template <int D> inline int64_t GetThreadIdx() { return 0; }
template <int D> inline int64_t GetThreadNum() { return 1; }
inline bool WarpAnySync(bool v) { return v; }
template <auto Fn, typename... Args>
inline void VF_CALL(Dim3, Args&&...) { ++g_vf_calls; }
}
inline void asc_syncthreads() {}
}
"""

ASC_SIMT_STUB = "#pragma once\n"

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

#define __NPU_ARCH__ 3510
#include "rfft1_d_fft_kernel.h"

static void FillTiling(
    uint8_t* buf, int64_t batch, int64_t fftN, int32_t isOddN, int32_t stages,
    const int32_t* radices, const int64_t* mVals, int32_t count)
{
    std::memset(buf, 0, 1024);
    std::memcpy(buf + 0, &batch, sizeof(batch));
    std::memcpy(buf + 8, &fftN, sizeof(fftN));
    std::memcpy(buf + 16, &stages, sizeof(stages));
    std::memcpy(buf + 960, &isOddN, sizeof(isOddN));
    int64_t base = 64;
    for (int32_t i = 0; i < count; ++i) {
        std::memcpy(buf + base + i * 4, &radices[i], sizeof(int32_t));
        std::memcpy(
            buf + base + MAX_FFT_STAGES * 4 + i * 8, &mVals[i], sizeof(int64_t));
    }
}

static int64_t RunCase(uint8_t* tiling)
{
    float inBuf[64]{};
    float dftBuf[64]{};
    float twBuf[64]{};
    float twPostBuf[64]{};
    float radixBuf[64]{};
    float outBuf[64]{};
    float wsBuf[128]{};
    AscendC::g_block_idx = 0;
    AscendC::g_block_num = 1;
    AscendC::g_vf_calls = 0;
    FftR2CKernelMultiCore kernel;
    kernel.Init(inBuf, dftBuf, twBuf, twPostBuf, radixBuf, outBuf, wsBuf, tiling);
    kernel.Process();
    return AscendC::g_vf_calls;
}

int main()
{
    alignas(8) uint8_t tiling[1024]{};
    const int32_t goodR[2] = {2, 2};
    const int64_t goodM[2] = {2, 1};

    // Even n=8: decomposition target fftPointCount = n/2 = 4, chain {2,2}/{2,1}.
    FillTiling(tiling, 2, 8, 0, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 6);

    // Odd n=9: decomposition target fftPointCount = n = 9, chain {3,3}/{3,1}.
    const int32_t oddR[2] = {3, 3};
    const int64_t oddM[2] = {3, 1};
    FillTiling(tiling, 2, 9, 1, 2, oddR, oddM, 2);
    assert(RunCase(tiling) == 6);

    FillTiling(tiling, 2, 8, 0, 0, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 8, 0, -1, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 8, 0, MAX_FFT_STAGES + 1, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int32_t zeroR[2] = {2, 0};
    FillTiling(tiling, 2, 8, 0, 2, zeroR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int32_t negR[2] = {-2, 2};
    FillTiling(tiling, 2, 8, 0, 2, negR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int64_t zeroM[2] = {2, 0};
    FillTiling(tiling, 2, 8, 0, 2, goodR, zeroM, 2);
    assert(RunCase(tiling) == 0);

    const int64_t negM[2] = {-1, 1};
    FillTiling(tiling, 2, 8, 0, 2, goodR, negM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 0, 8, 0, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 0, 0, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    // Reject oversized factor product (would overflow workspace buffer).
    const int32_t bigR[2] = {4, 4};
    FillTiling(tiling, 2, 8, 0, 2, bigR, goodM, 2);
    assert(RunCase(tiling) == 0);

    // Reject huge radices (int64 tempBatch multiplication overflow guard).
    const int32_t hugeR[4] = {1000000, 1000000, 1000000, 1000000};
    const int64_t unitM[4] = {1, 1, 1, 1};
    FillTiling(tiling, 2, 8, 0, 4, hugeR, unitM, 4);
    assert(RunCase(tiling) == 0);

    // Reject truncated factorization (final remaining != 1).
    const int64_t truncM[2] = {4, 2};
    FillTiling(tiling, 2, 16, 0, 2, goodR, truncM, 2);
    assert(RunCase(tiling) == 0);

    // Reject mismatched M_arr stride chain.
    const int64_t badM[2] = {1, 1};
    FillTiling(tiling, 2, 8, 0, 2, goodR, badM, 2);
    assert(RunCase(tiling) == 0);

    // Reject chain decomposing the full n instead of fftPointCount for even n.
    const int32_t fullNR[3] = {2, 2, 2};
    const int64_t fullNM[3] = {2, 1, 1};
    FillTiling(tiling, 2, 8, 0, 3, fullNR, fullNM, 3);
    assert(RunCase(tiling) == 0);

    // Reject degenerate radix == 1 and fftPointCount == 1.
    const int32_t oneR[2] = {1, 4};
    const int64_t oneM[2] = {4, 1};
    FillTiling(tiling, 2, 8, 0, 2, oneR, oneM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 1, 1, 1, oneR, oneM, 1);
    assert(RunCase(tiling) == 0);

    // Positive control: valid 3-stage mixed-radix odd factorization (2 * 3 * 5 == 30).
    const int32_t mixR[3] = {2, 3, 5};
    const int64_t mixM[3] = {15, 5, 1};
    FillTiling(tiling, 2, 30, 1, 3, mixR, mixM, 3);
    assert(RunCase(tiling) == 8);

    // Positive control: valid even n=30 (fftPointCount = 15, chain {3,5}/{5,1}).
    const int32_t evenR[2] = {3, 5};
    const int64_t evenM[2] = {5, 1};
    FillTiling(tiling, 2, 30, 0, 2, evenR, evenM, 2);
    assert(RunCase(tiling) == 6);

    std::cout << "R2C_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_r2c_kernel_validates_factorization_chain(tmp_path):
    """Reject inconsistent Stockham factor chains in R2C Init (issue #1154, aligned with C2C 43618f5)."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch35 R2C tiling guard test")
    stub_dir = tmp_path / "stubs"
    (stub_dir / "simt_api").mkdir(parents=True, exist_ok=True)
    (stub_dir / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    (stub_dir / "simt_api" / "asc_simt.h").write_text(ASC_SIMT_STUB, encoding="utf-8")
    (stub_dir / "simt_api" / "device_sync_functions.h").write_text(
        ASC_SIMT_STUB, encoding="utf-8"
    )

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_r2c_tiling"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(stub_dir),
        "-I" + str(ROOT / "src" / "rfft1_d" / "arch35" / "fft"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "R2C_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
