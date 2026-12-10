# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests for r2c tail-wraparound workGlobal core offsets."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCH32_DIR = ROOT / "src" / "rfft1_d" / "arch32"
SCHEDULE_COMMON = ARCH32_DIR / "rfft1_d_r2c_schedule_common.h"
FFT3_STAGES = ARCH32_DIR / "rfft1_d_r2c_fft3_stages.h"
FFT2_KERNEL = ARCH32_DIR / "r2c_fft2" / "rfft1_d_r2c_fft2_kernel.h"
FFT3_1_KERNEL = ARCH32_DIR / "r2c_fft3_1" / "rfft1_d_r2c_fft3_1_kernel.h"

HARNESS_HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <set>

#define __aicore__
#define TWIDDLE_TILE 1024
#define PIPE_MTE3 0
#define PIPE_FIX 0

using std::max;
using std::min;

template <typename T>
struct GlobalTensor {
    int id = 0;
    int64_t offset = 0;
    GlobalTensor<T> operator[](int64_t idx) const {
        return GlobalTensor<T>{id, offset + idx};
    }
};

template <typename T>
struct UnpackCustom {
    int64_t last_src_offset = -1;
    void SetMatrix(GlobalTensor<T> src0, GlobalTensor<T>,
                   GlobalTensor<T>, GlobalTensor<T>) {
        last_src_offset = src0.offset;
    }
    void UnPack2(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {}
    void SetValueBatch(GlobalTensor<T>, GlobalTensor<T>,
                       int32_t, int32_t, int32_t) {}
};

template <typename T>
struct CMatmulCustom {
    int64_t last_out_offset = -1;
    int64_t last_out2_offset = -1;
    void CopyInAReside(GlobalTensor<T>, int32_t, int32_t) {}
    void SetMatrix(GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T> c0,
                   GlobalTensor<T> c1, int32_t, int32_t, int32_t,
                   int32_t = 0, int32_t = 0) {
        last_out_offset = c0.offset;
        last_out2_offset = c1.offset;
    }
    void Process(int, int, int, int, int, int, int = 1) {}
    void ProcessWithTranspose(int, int, int, int, int, int, int = 1) {}
    void FreeAReside() {}
};

template <typename T>
struct MulCustom {
    int64_t base_in_offset = -1;
    int64_t first_in_offset = -1;
    void SetMatrix(GlobalTensor<T> a, GlobalTensor<T>, GlobalTensor<T>,
                   GlobalTensor<T>) {
        base_in_offset = a.offset;
        first_in_offset = -1;
    }
    void SetMatrix(GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T> a,
                   GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T>) {
        base_in_offset = a.offset;
        first_in_offset = -1;
    }
    void LoadTwiddle(GlobalTensor<T>, GlobalTensor<T>, int) {}
    void Process(int64_t in_off, int64_t, int) {
        if (first_in_offset < 0) {
            first_in_offset = base_in_offset + in_off;
        }
    }
    void FreeTwiddle() {}
};

static int64_t g_last_unpack_src = -1;
template <typename T>
inline void UnpackPairRange(
    UnpackCustom<T>&, GlobalTensor<T> src, GlobalTensor<T>,
    GlobalTensor<T>, GlobalTensor<T>, int32_t, int) {
    g_last_unpack_src = src.offset;
}
inline void CrossCoreWaitFlag(int) {}
template <int, int>
inline void CrossCoreSetFlag(int) {}
"""

HARNESS_TAIL = r"""
static void CheckCase(int blockN, int blockNum, int warmupIter, int N, int batch) {
    int i = blockN * (warmupIter + 2);
    int o = i / blockN % (warmupIter + 2) * blockN;
    int calcN = min(blockN, batch / 2 - i);
    assert(calcN > 0 && calcN < blockN);

    GlobalTensor<float> workGlobal{1, 0};
    GlobalTensor<float> workGlobal2{2, 0};
    GlobalTensor<float> workGlobal3{3, 0};
    GlobalTensor<float> twiddle{4, 0};
    GlobalTensor<float> yGlobal{6, 0};

    std::set<int64_t> seen_slots;
    for (int core = 0; core < blockNum; ++core) {
        int avg = calcN / blockNum;
        int rem = calcN % blockNum;
        int startIdx = core * avg + min(core, rem);
        int calcNum = avg + (core < rem);
        if (calcNum == 0) {
            continue;
        }
        UnpackCustom<float> op;
        int sVec = 0, cVec = 0;
        UnpackScheduledPair(op, i, startIdx, calcNum, core * 2, batch, blockN,
                            warmupIter, blockNum, workGlobal, o, N, 64,
                            yGlobal, N / 2, sVec, cVec);
        assert(g_last_unpack_src == static_cast<int64_t>(o + startIdx) * N);
        for (int t = 0; t < calcNum; ++t) {
            int64_t slot = static_cast<int64_t>(o + startIdx + t);
            assert(seen_slots.insert(slot).second);
        }
    }
    assert(static_cast<int>(seen_slots.size()) == calcN);

    int lastCore = blockNum - 1;
    int avg = calcN / blockNum;
    int rem = calcN % blockNum;
    int lastStartIdx = lastCore * avg + min(lastCore, rem);
    int lastCalcNum = avg + (lastCore < rem);
    UnpackCustom<float> tailOp;
    UnpackFft2Tail(batch, i, blockN, warmupIter, tailOp, workGlobal, calcN, o,
                   N, workGlobal2, yGlobal, N / 2, lastStartIdx, lastCalcNum);
    assert(tailOp.last_src_offset == static_cast<int64_t>(o + calcN) * N);

    UnpackFft3_1Tail(batch, i, blockN, warmupIter, tailOp, workGlobal, calcN, o,
                     N, workGlobal3, yGlobal, N / 2, lastStartIdx, lastCalcNum);
    assert(tailOp.last_src_offset == static_cast<int64_t>(o + calcN) * N);

    MulCustom<float> mulOp;
    AdvanceFft2TwiddleTail(batch, i, blockN, warmupIter, mulOp, workGlobal,
                           workGlobal2, N, twiddle, calcN, o, lastStartIdx,
                           lastCalcNum);
    assert(mulOp.first_in_offset == static_cast<int64_t>(o + calcN) * N);

    CMatmulCustom<float> mmOp;
    ProcessFft3ResidentDft2Tail(batch, i, blockN, warmupIter, 1, mmOp, twiddle,
                                8, workGlobal, calcN, o, N, 8, workGlobal3,
                                lastStartIdx, lastCalcNum);
    assert(mmOp.last_out_offset == static_cast<int64_t>(o + calcN) * N);

    ComputeFft3_1Dft3Tail(batch, i, blockN, warmupIter, 1, 128, 8, mmOp,
                          workGlobal2, calcN, o, N, 64, workGlobal, workGlobal3,
                          lastStartIdx, lastCalcNum);
    assert(mmOp.last_out_offset == static_cast<int64_t>(o + calcN) * N);
}

int main() {
    CheckCase(160, 24, 2, 16384, 1599);
    CheckCase(10, 20, 2, 262144, 95);
    return 0;
}
"""


def _extract_fn(text: str, marker: str) -> str:
    start = text.index(marker)
    brace = text.index("{", start)
    depth = 0
    for idx in range(brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
            continue
        if ch != "}":
            continue
        depth -= 1
        if depth == 0:
            return text[start:idx + 1]
    raise ValueError(f"Unbalanced braces for {marker}")


def test_no_blockn_div_blocknum_in_r2c_tail_branches():
    """Verify device-guarded r2c kernels use startIdx; compiled by device CI."""
    device_fns = [
        (FFT3_STAGES, "__aicore__ inline void ProcessFft3ResidentDft1("),
        (FFT3_STAGES, "__aicore__ inline void ProcessFft3ResidentDft2("),
        (FFT2_KERNEL, "__aicore__ inline void AdvanceFft2Twiddle("),
        (FFT2_KERNEL, "__aicore__ inline void ComputeFft2Dft2("),
        (FFT2_KERNEL, "__aicore__ inline void AdvanceFft2Dft1("),
        (FFT3_1_KERNEL, "__aicore__ inline void AdvanceFft3_1Twiddle("),
        (FFT3_1_KERNEL, "__aicore__ inline void ComputeFft3_1Dft3("),
    ]
    for path, marker in device_fns:
        fn_body = _extract_fn(path.read_text(encoding="utf-8"), marker)
        assert "blockN / blockNum" not in fn_body, marker
        assert "startIdx" in fn_body, marker

    for path in (SCHEDULE_COMMON, FFT3_STAGES, FFT2_KERNEL, FFT3_1_KERNEL):
        text = path.read_text(encoding="utf-8")
        assert "blockN / blockNum" not in text, str(path)


def test_r2c_tail_wraparound_offsets_match_start_idx(tmp_path):
    """Compile extracted tail-wraparound helpers and verify disjoint slots."""
    sched = SCHEDULE_COMMON.read_text(encoding="utf-8")
    stages = FFT3_STAGES.read_text(encoding="utf-8")
    fft2 = FFT2_KERNEL.read_text(encoding="utf-8")
    fft3_1 = FFT3_1_KERNEL.read_text(encoding="utf-8")

    parts = [
        HARNESS_HEAD,
        _extract_fn(sched, "__aicore__ inline void UnpackScheduledPair"),
        _extract_fn(stages, "__aicore__ inline void ProcessFft3ResidentDft2Tail"),
        _extract_fn(fft2, "__aicore__ inline void UnpackFft2Tail"),
        _extract_fn(fft2, "__aicore__ inline void AdvanceFft2TwiddleTail"),
        _extract_fn(fft3_1, "__aicore__ inline void UnpackFft3_1Tail"),
        _extract_fn(fft3_1, "__aicore__ inline void ComputeFft3_1Dft3Tail"),
        HARNESS_TAIL,
    ]
    source = "\n\n".join(parts) + "\n"

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c tail-wraparound work offset test")

    src_path = tmp_path / "test_tail_offset.cpp"
    bin_path = tmp_path / "test_tail_offset"
    src_path.write_text(source, encoding="utf-8")
    subprocess.run(
        [compiler, "-std=c++17", str(src_path), "-o", str(bin_path)],
        check=True,
    )
    subprocess.run([str(bin_path)], check=True)
