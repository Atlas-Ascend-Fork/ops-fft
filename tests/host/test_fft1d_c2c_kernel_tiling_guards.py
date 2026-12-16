# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for arch35 C2C kernel tiling stage validation."""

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
#include "fft1_d_c2c_kernel.h"

static void FillTiling(
    uint8_t* buf, int64_t batch, int64_t fftN, int32_t stages,
    const int32_t* radices, const int64_t* mVals, int32_t count)
{
    std::memset(buf, 0, 1024);
    std::memcpy(buf + 0, &batch, sizeof(batch));
    std::memcpy(buf + 8, &fftN, sizeof(fftN));
    std::memcpy(buf + 16, &stages, sizeof(stages));
    int64_t base = 64;
    for (int32_t i = 0; i < count; ++i) {
        std::memcpy(buf + base + i * 4, &radices[i], sizeof(int32_t));
        std::memcpy(
            buf + base + MAX_FFT_STAGES * 4 + i * 8, &mVals[i], sizeof(int64_t));
    }
}

static int64_t RunCase(uint8_t* tiling)
{
    float inBuf[32]{};
    float dftBuf[32]{};
    float twBuf[32]{};
    float radBuf[32]{};
    float outBuf[32]{};
    float wsBuf[64]{};
    AscendC::g_block_idx = 0;
    AscendC::g_block_num = 1;
    AscendC::g_vf_calls = 0;
    FftC2CKernelMultiCore kernel;
    kernel.Init(inBuf, dftBuf, twBuf, radBuf, outBuf, wsBuf, tiling);
    kernel.Process();
    return AscendC::g_vf_calls;
}

int main()
{
    alignas(8) uint8_t tiling[1024]{};
    const int32_t goodR[2] = {2, 2};
    const int64_t goodM[2] = {2, 1};

    FillTiling(tiling, 2, 4, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 6);

    FillTiling(tiling, 2, 4, 0, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 4, -1, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 4, MAX_FFT_STAGES + 1, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int32_t zeroR[2] = {2, 0};
    FillTiling(tiling, 2, 4, 2, zeroR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int32_t negR[2] = {-2, 2};
    FillTiling(tiling, 2, 4, 2, negR, goodM, 2);
    assert(RunCase(tiling) == 0);

    const int64_t zeroM[2] = {2, 0};
    FillTiling(tiling, 2, 4, 2, goodR, zeroM, 2);
    assert(RunCase(tiling) == 0);

    const int64_t negM[2] = {-1, 1};
    FillTiling(tiling, 2, 4, 2, goodR, negM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 0, 4, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    FillTiling(tiling, 2, 0, 2, goodR, goodM, 2);
    assert(RunCase(tiling) == 0);

    std::cout << "C2C_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_c2c_kernel_validates_tiling_stages(tmp_path):
    """Reject out-of-range radixListLen or non-positive stage factors in C2C Init."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch35 C2C tiling guard test")
    stub_dir = tmp_path / "stubs"
    (stub_dir / "simt_api").mkdir(parents=True, exist_ok=True)
    (stub_dir / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    (stub_dir / "simt_api" / "asc_simt.h").write_text(ASC_SIMT_STUB, encoding="utf-8")
    (stub_dir / "simt_api" / "device_sync_functions.h").write_text(
        ASC_SIMT_STUB, encoding="utf-8"
    )

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_c2c_tiling"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(stub_dir),
        "-I" + str(ROOT / "src" / "fft1_d" / "arch35" / "fft"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "C2C_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
