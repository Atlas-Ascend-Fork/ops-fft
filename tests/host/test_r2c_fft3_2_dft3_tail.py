# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests for ComputeFft3_2Dft3Tail partition bounds and ComputeFft3_2Dft3 guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_HDR = ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft3_2" / "rfft1_d_r2c_fft3_2_kernel.h"

STUB_HDR = r"""#pragma once
#define RFFT1_D_R2C_SCHEDULE_COMMON_H
#include <algorithm>
#include <cstdint>
#include <vector>

#define __aicore__
#define __global__
#define __gm__
#define KERNEL_TYPE_MIX_AIC_1_2 0
#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)(x))

namespace AscendC {
using std::max;
using std::min;
template <typename T>
struct GlobalTensor {
    int64_t offset = 0;
    GlobalTensor<T> operator[](int64_t idx) const { return GlobalTensor<T>{offset + idx}; }
};
struct TPipe {};
constexpr int PIPE_FIX = 0;
template <int, int>
inline void CrossCoreSetFlag(int) {}
inline void CrossCoreWaitFlag(int) {}
}

namespace Rfft1DR2CCommonKernel {
struct WriteRecord {
    int64_t inReal;
    int64_t inImag;
    int64_t outReal;
    int64_t outImag;
    int compBatch;
};
template <typename T>
struct CMatmulCustom {
    int copy_in_calls = 0;
    int free_calls = 0;
    int64_t lastInReal = 0;
    int64_t lastInImag = 0;
    int64_t lastOutReal = 0;
    int64_t lastOutImag = 0;
    std::vector<WriteRecord> writes;
    void CopyInAReside(AscendC::GlobalTensor<T>, int, int) { ++copy_in_calls; }
    void FreeAReside() { ++free_calls; }
    void SetMatrix(AscendC::GlobalTensor<T> inR, AscendC::GlobalTensor<T> inI,
                   AscendC::GlobalTensor<T> outR, AscendC::GlobalTensor<T> outI,
                   int, int, int, int, int) {
        lastInReal = inR.offset;
        lastInImag = inI.offset;
        lastOutReal = outR.offset;
        lastOutImag = outI.offset;
    }
    void ProcessWithTranspose(int, int, int, int, int, int, int compBatch) {
        writes.push_back({lastInReal, lastInImag, lastOutReal, lastOutImag, compBatch});
    }
};
template <typename T, bool>
struct TransposeTwiddleMul {};
template <typename T>
struct UnpackCustom {};
struct Tiling3 {
    int32_t N = 0;
    int32_t batch = 0;
    int32_t n1 = 0;
    int32_t n2 = 0;
    int32_t n3 = 0;
};
struct Fft3KernelContext {
    Tiling3 tiling;
    int blockNum = 1;
    int blockIdx = 0;
    int blockN = 1;
    int warmupIter = 0;
    int halfBatchCeil = 1;
    int halfN = 0;
    AscendC::GlobalTensor<float> twiddleGlobal;
    AscendC::GlobalTensor<float> workGlobal;
    AscendC::GlobalTensor<float> workGlobal2;
    AscendC::GlobalTensor<float> workGlobal3;
    AscendC::GlobalTensor<float> yGlobal;
    AscendC::GlobalTensor<uint32_t> gatherGlobal;
};
struct Fft3CubeState {
    CMatmulCustom<float> opmm;
    int stageContext = 0;
    Fft3CubeState(Fft3KernelContext&, AscendC::TPipe&) {}
};
template <bool>
inline void WarmupFft3Stages(int&) {}
template <bool>
inline void ProcessFft3FirstStages(int&, int, int, int) {}
template <typename Dispatch>
inline void RunFft3Kernel(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, AscendC::TPipe&) {}
}
"""

DRIVER = r"""#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

static void VerifyDisjointTailCoverage(int32_t n1, int32_t n2, int32_t n3, int32_t batch, int blockNum)
{
    const int32_t n = n1 * n2 * n3;
    const int n2Tiles = n1 * n2 / 128;
    const int halfBatchCeil = (batch + 1) / 2;
    std::vector<int> counts(static_cast<size_t>(n2Tiles), 0);

    AscendC::GlobalTensor<float> tw{}, wg{}, wg2{}, wg3{};
    for (int blk = 0; blk < blockNum; ++blk) {
        Rfft1DR2CCommonKernel::CMatmulCustom<float> opmm;
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(
            n1, n2, 0, blockNum, blk, opmm, tw, n3, 0, wg2, 0, n, halfBatchCeil, wg, batch, 2, wg3);
        assert(opmm.copy_in_calls == 1 && opmm.free_calls == 1);
        for (const auto& rec : opmm.writes) {
            assert(rec.compBatch > 0);
            assert(rec.outImag % 128 == 0);
            int startTile = static_cast<int>(rec.outImag / 128);
            for (int k = 0; k < rec.compBatch; ++k) {
                int tile = startTile + k;
                assert(tile >= 0 && tile < n2Tiles);
                counts[static_cast<size_t>(tile)] += 1;
            }
        }
    }
    for (int c : counts) {
        assert(c == 1);
    }
}

int main()
{
    // Multi-core odd-batch tail partitions: every tile written exactly once with no cross-core overlap
    VerifyDisjointTailCoverage(64, 64, 32, 1, 24);  // N = 131072, _n2 = 32, maxBatch = 2
    VerifyDisjointTailCoverage(64, 32, 32, 3, 24);  // N = 65536, _n2 = 16, maxBatch = 2
    VerifyDisjointTailCoverage(32, 32, 16, 1, 24);  // N = 16384, _n2 = 8, maxBatch = 4
    VerifyDisjointTailCoverage(16, 16, 16, 1, 24);  // N = 4096, _n2 = 2, maxBatch = 4

    // Invalid dimension / core bounds must early-return cleanly without div-by-zero
    AscendC::GlobalTensor<float> tw{}, wg{}, wg2{}, wg3{};
    {
        Rfft1DR2CCommonKernel::CMatmulCustom<float> opmm;
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(8, 8, 0, 24, 0, opmm, tw, 8, 0, wg2, 0, 512, 1, wg, 1, 2, wg3);
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(64, 64, 1, 0, 0, opmm, tw, 32, 0, wg2, 0, 131072, 1, wg, 1, 2, wg3);
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(64, 64, 1, 24, -1, opmm, tw, 32, 0, wg2, 0, 131072, 1, wg, 1, 2, wg3);
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(64, 64, 1, 24, 24, opmm, tw, 32, 0, wg2, 0, 131072, 1, wg, 1, 2, wg3);
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(64, 64, 1, 24, 0, opmm, tw, 0, 0, wg2, 0, 131072, 1, wg, 1, 2, wg3);
        assert(opmm.copy_in_calls == 0 && opmm.writes.empty());
    }

    // Paired calcN > 0 loop covers every (row, tile) exactly once across all cores
    {
        const int32_t n1 = 64, n2 = 32, n3 = 32, n = n1 * n2 * n3;
        const int n2Tiles = n1 * n2 / 128;
        const int calcN = 2;
        const int blockNum = 24;
        std::vector<int> pairedCounts(static_cast<size_t>(calcN * n2Tiles), 0);
        for (int blk = 0; blk < blockNum; ++blk) {
            Rfft1DR2CCommonKernel::CMatmulCustom<float> opmm;
            Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3(
                n1, n2, calcN, blockNum, blk, opmm, tw, n3, 0, wg2, 0, n, 2, wg, 4, 2, wg3);
            assert(opmm.copy_in_calls == 1 && opmm.free_calls == 1);
            for (const auto& rec : opmm.writes) {
                assert(rec.compBatch > 0);
                int row = static_cast<int>(rec.outReal / n);
                int startTile = static_cast<int>((rec.outReal % n) / 128);
                for (int k = 0; k < rec.compBatch; ++k) {
                    int idx = row * n2Tiles + startTile + k;
                    assert(idx >= 0 && idx < calcN * n2Tiles);
                    pairedCounts[static_cast<size_t>(idx)] += 1;
                }
            }
        }
        for (int c : pairedCounts) {
            assert(c == 1);
        }
    }

    // int64_t imagOffset must not wrap around when N * halfBatchCeil > INT32_MAX
    {
        Rfft1DR2CCommonKernel::CMatmulCustom<float> opmm;
        const int32_t n = 1 << 21;  // 2097152
        const int halfBatchCeil = 2048;  // N * halfBatchCeil = 2^32 > INT32_MAX
        Rfft1DR2CFft32Kernel::ComputeFft3_2Dft3Tail(
            4095, 16, 1, 0, 128, 32, opmm, wg2, 0, 0, n, halfBatchCeil, wg, wg3);
        assert(!opmm.writes.empty());
        const int64_t expectedImag = static_cast<int64_t>(n) * halfBatchCeil;
        assert(opmm.writes[0].inImag - opmm.writes[0].inReal == expectedImag);
    }

    std::cout << "R2C_FFT3_2_DFT3_TAIL_PASS\n";
    return 0;
}
"""


def test_r2c_fft3_2_dft3_tail_no_cross_core_overlap(tmp_path):
    """Verify ComputeFft3_2Dft3Tail clamps compBatch to each core's slice and guards invalid args."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft3_2 dft3 tail tests")
    stub = tmp_path / "stub_schedule.h"
    stub.write_text(STUB_HDR, encoding="utf-8")
    binary = tmp_path / "test_r2c_fft3_2_dft3_tail"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-D__DAV_C220_CUBE__",
        "-x",
        "c++",
        "-o",
        str(binary),
        "-include",
        str(stub),
        "-include",
        str(KERNEL_HDR),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "R2C_FFT3_2_DFT3_TAIL_PASS" in proc.stdout, proc.stdout + proc.stderr
