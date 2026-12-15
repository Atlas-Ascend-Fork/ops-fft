# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests for ProcessFft3DistributedDft2 odd tail execution when calcN == 0."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STAGES_HDR = ROOT / "src" / "rfft1_d" / "arch32" / "rfft1_d_r2c_fft3_stages.h"

CMATMUL_STUB = r"""#pragma once
#define RFFT1_D_R2C_CMATMUL_H
#include <algorithm>
#include <cstdint>
#define __aicore__
namespace AscendC {
using std::max;
using std::min;
template <typename T>
struct GlobalTensor {
    int64_t offset = 0;
    GlobalTensor<T> operator[](int64_t idx) const {
        return GlobalTensor<T>{offset + idx};
    }
};
enum HardEvent { FIX_MTE2 };
struct TPipeMock {
    int32_t FetchEventID(HardEvent) { return 0; }
};
inline TPipeMock* GetTPipePtr() {
    static TPipeMock pipe;
    return &pipe;
}
template <HardEvent>
inline void SetFlag(int32_t) {}
template <HardEvent>
inline void WaitFlag(int32_t) {}
template <int, int>
inline void CrossCoreSetFlag(int) {}
inline void CrossCoreWaitFlag(int) {}
constexpr int PIPE_FIX = 0;
}
template <typename T>
struct CMatmulCustom {
    int copy_in_calls = 0;
    int free_calls = 0;
    int paired_calls = 0;
    int tail_calls = 0;
    void CopyInAReside(AscendC::GlobalTensor<T>, int, int) {
        ++copy_in_calls;
    }
    void FreeAReside() { ++free_calls; }
    // 与 rfft1_d_r2c_cmatmul.h 真实签名对齐：strideBatchB/strideBatchC 带默认值，
    // 内核调用仅传 3 个 stride 实参（否则 -include 探针编译失败）
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   int, int, int, int = 0, int = 0) {}
    void Process(int, int, int, int, int, int, int compBatch) {
        paired_calls += compBatch;
    }
    void Process(int, int, int, int, int, int) { ++tail_calls; }
};
"""

DRIVER = r"""#include <cassert>
#include <cstring>
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    CMatmulCustom<float> opmm;
    AscendC::GlobalTensor<float> tw{}, wg{}, wg3{};
    using Rfft1DR2CCommonKernel::ProcessFft3DistributedDft2;
    if (std::strcmp(mode, "odd_b1_calc0") == 0) {
        ProcessFft3DistributedDft2(0, 128, 2, 0, opmm, tw, 64, 0, 128,
                                   wg, 0, 1048576, 1, 1, 2, wg3);
        assert(opmm.paired_calls == 0);
        assert(opmm.tail_calls == 64);
    } else if (std::strcmp(mode, "odd_b5_calc0") == 0) {
        ProcessFft3DistributedDft2(0, 128, 2, 1, opmm, tw, 64, 2, 128,
                                   wg, 2, 1048576, 3, 5, 2, wg3);
        assert(opmm.paired_calls == 0);
        assert(opmm.tail_calls == 64);
    } else if (std::strcmp(mode, "odd_b3_calc1") == 0) {
        ProcessFft3DistributedDft2(1, 128, 2, 0, opmm, tw, 64, 0, 128,
                                   wg, 0, 1048576, 2, 3, 2, wg3);
        assert(opmm.paired_calls == 64);
        assert(opmm.tail_calls == 64);
    } else if (std::strcmp(mode, "even_b2_calc0") == 0) {
        ProcessFft3DistributedDft2(0, 128, 2, 0, opmm, tw, 64, 2, 128,
                                   wg, 2, 1048576, 1, 2, 2, wg3);
        assert(opmm.paired_calls == 0);
        assert(opmm.tail_calls == 0);
    } else if (std::strcmp(mode, "zero_dim_guard") == 0) {
        ProcessFft3DistributedDft2(0, 128, 0, 0, opmm, tw, 64, 0, 128,
                                   wg, 0, 1048576, 1, 1, 2, wg3);
        ProcessFft3DistributedDft2(0, 128, 2, 0, opmm, tw, 0, 0, 128,
                                   wg, 0, 1048576, 1, 1, 2, wg3);
        assert(opmm.paired_calls == 0 && opmm.tail_calls == 0);
    } else {
        return 2;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def dft2_binary(tmp_path_factory):
    """Compile rfft1_d_r2c_fft3_stages.h onto minimal AscendC stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft3 distributed dft2 tests")
    tmp = tmp_path_factory.mktemp("r2c_fft3_stages_tail")
    stub_h = tmp / "stub_cmatmul.h"
    stub_h.write_text(CMATMUL_STUB, encoding="utf-8")
    out = tmp / "dft2_tail_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-x",
        "c++",
        "-o",
        str(out),
        "-include",
        str(stub_h),
        "-include",
        str(STAGES_HDR),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    return out


def test_distributed_dft2_guard_allows_calc_n_zero():
    """Verify ProcessFft3DistributedDft2 no longer returns on calcN == 0."""
    text = STAGES_HDR.read_text(encoding="utf-8")
    anchor = "ProcessFft3DistributedDft2("
    start = text.index(anchor)
    body = text[start:text.index("ProcessFft3ResidentDft1(", start)]
    assert "if (calcN > 0)" in body


@pytest.mark.parametrize(
    "mode",
    [
        "odd_b1_calc0",
        "odd_b5_calc0",
        "odd_b3_calc1",
        "even_b2_calc0",
        "zero_dim_guard",
    ],
)
def test_distributed_dft2_odd_tail_execution(dft2_binary, mode):
    """验证 calcN == 0 时奇数尾批仍执行 Stage 2 DFT 且无除零或越界。"""
    subprocess.run([dft2_binary, mode], check=True)
