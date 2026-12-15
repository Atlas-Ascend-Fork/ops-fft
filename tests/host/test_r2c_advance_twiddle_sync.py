# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression for AIV self-synchronization before Advance twiddle writes."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCH32_DIR = ROOT / "src" / "rfft1_d" / "arch32"
KERNELS = (
    (
        ARCH32_DIR / "r2c_fft2" / "rfft1_d_r2c_fft2_kernel.h",
        "__aicore__ inline void AdvanceFft2Twiddle(",
    ),
    (
        ARCH32_DIR / "r2c_fft3_1" / "rfft1_d_r2c_fft3_1_kernel.h",
        "__aicore__ inline void AdvanceFft3_1Twiddle(",
    ),
)

HARNESS_HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

#define __aicore__
#define TWIDDLE_TILE 4
#define PIPE_MTE3 3

using std::min;

static std::vector<std::string> events;

template <typename T>
struct GlobalTensor {
    GlobalTensor<T> operator[](int64_t) const { return {}; }
};

template <typename T>
struct MulCustom {
    void LoadTwiddle(GlobalTensor<T>, GlobalTensor<T>, int) {}
    void SetMatrix(GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T>,
                   GlobalTensor<T>) {}
    void SetMatrix(GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T>,
                   GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T>) {}
    void Process(int64_t, int64_t, int) { events.push_back("process"); }
    void Process(int64_t, int64_t, int, int, int) {
        events.push_back("process");
    }
    void FreeTwiddle() {}
};

inline void CrossCoreWaitFlag(int flag) {
    events.push_back("wait:" + std::to_string(flag));
}

template <int mode, int pipe>
inline void CrossCoreSetFlag(int flag) {
    events.push_back("set:" + std::to_string(mode) + ":" +
                     std::to_string(pipe) + ":" + std::to_string(flag));
}

inline void AdvanceFft2TwiddleTail(
    int32_t, int, int, int, MulCustom<float>&, GlobalTensor<float>&,
    GlobalTensor<float>&, int32_t, GlobalTensor<float>&, int, int, int, int) {
    assert(false && "the regression case must use the regular full-block path");
}

static void CheckBarrierBeforeFirstProcess() {
    const auto process = std::find(events.begin(), events.end(), "process");
    assert(process != events.end());
    const std::vector<std::string> prefix(events.begin(), process);
    const auto wait0 = std::find(prefix.begin(), prefix.end(), "wait:0");
    const auto set3 = std::find(prefix.begin(), prefix.end(), "set:0:3:3");
    const auto wait3 = std::find(prefix.begin(), prefix.end(), "wait:3");
    assert(wait0 != prefix.end());
    assert(set3 != prefix.end());
    assert(wait3 != prefix.end());
    assert(wait0 < set3 && set3 < wait3);
}
"""

HARNESS_TAIL = r"""
int main() {
    GlobalTensor<float> twiddle;
    GlobalTensor<float> work;
    GlobalTensor<float> work2;
    GlobalTensor<float> work3;

    {
        MulCustom<float> op;
        AdvanceFft2Twiddle(8, op, twiddle, 4, 4, 2, 64, 2, 0, work, 32, 0,
                           work2);
        CheckBarrierBeforeFirstProcess();
    }

    events.clear();
    {
        MulCustom<float> op;
        AdvanceFft3_1Twiddle(4, 4, 2, 64, 2, 0, 0, op, 8, 2, 2, 2, work,
                             work2, twiddle, 32, work3);
        CheckBarrierBeforeFirstProcess();
    }
    return 0;
}
"""


def _extract_fn(text: str, marker: str) -> str:
    start = text.index(marker)
    brace = text.index("{", start)
    depth = 0
    for idx in range(brace, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    raise ValueError(f"Unbalanced braces for {marker}")


def test_advance_twiddle_waits_for_aiv_mte3_barrier(tmp_path):
    """Compile the real Advance functions and trace their synchronization order."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c Advance twiddle synchronization test")

    parts = [HARNESS_HEAD]
    parts.extend(
        _extract_fn(path.read_text(encoding="utf-8"), marker)
        for path, marker in KERNELS
    )
    parts.append(HARNESS_TAIL)
    src_path = tmp_path / "test_advance_twiddle_sync.cpp"
    bin_path = tmp_path / "test_advance_twiddle_sync"
    src_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    subprocess.run(
        [compiler, "-std=c++17", str(src_path), "-o", str(bin_path)],
        check=True,
    )
    subprocess.run([str(bin_path)], check=True)
