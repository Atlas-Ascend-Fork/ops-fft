# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host regression for FastDFT PrepareTiling Kb alignment against DftGen."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST_H = ROOT / "src" / "rfft1_d" / "arch35" / "fast_dft" / "rfft1_d_fast.h"
FAST_CPP = (
    ROOT / "src" / "rfft1_d" / "arch35" / "fast_dft" / "rfft1_d_fast_dft.cpp"
)

KERNEL_OP_STUB = r"""#pragma once
#include <cstdint>
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
enum { AIV = 0, PIPE_ALL = 0 };
inline int g_coreType = 1;
inline uint32_t GetBlockNum() { return 1; }
inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetSubBlockIdx() { return 0; }
// BatchCoreIndex() 用 GetTaskRation() 把 AIV 物理索引折算成 AIC 逻辑索引
// （commit ff8c9f2 引入），真实编译时由 AscendC 提供，stub 需自行声明。
// arch35 上一个 AIC 配 2 个 AIV，故 ratio=2，与 src/fft1_d/arch32 中
// aiv_num = GetBlockNum() * GetTaskRation() 的口径一致。
inline uint32_t GetTaskRation() { return 2; }
inline void ASSERT(bool) {}
template <int> inline void PipeBarrier() {}
struct TPipe {};
template <typename T>
struct GlobalTensor {
    void SetGlobalBuffer(T*, uint64_t) {}
    GlobalTensor operator[](int64_t) const { return *this; }
};
"""

TILING_STUB = r"""#pragma once
#include <cstdint>
struct TCubeTiling {
    uint32_t usedCoreNum, M, N, Ka, Kb;
    uint32_t singleCoreM, singleCoreN, singleCoreK;
    uint32_t baseM, baseN, baseK, depthA1, depthB1;
    uint32_t stepM, stepN, stepKa, stepKb, isBias;
    uint32_t transLength, iterateOrder, shareMode;
    uint32_t shareL1Size, shareL0CSize, shareUbSize;
    uint32_t batchM, batchN, singleBatchM, singleBatchN;
};
"""

MATMUL_STUB = r"""#pragma once
namespace matmul {
enum class TPosition { GM };
enum class CubeFormat { ND, NZ };
template <TPosition, CubeFormat, typename> struct MatmulType {};
template <typename, typename, typename>
struct Matmul {
    template <typename G> void SetTensorA(G&) {}
    template <typename G> void SetTensorB(G&) {}
    template <typename G> void IterateAll(G&, bool = false) {}
    void End() {}
};
}
"""

DRIVER = r"""#include <cassert>
#include <cstdio>
#include "rfft1_d_fast.h"

static uint32_t HostDftPadRowLen(uint32_t n) {
    return n + (NZ_BLOCK - n % NZ_BLOCK);
}

int main() {
    for (uint32_t k = 1; k <= 1024; ++k) {
        const TCubeTiling tiling = PrepareTiling(8, (k / 2 + 1) * 2, k);
        const bool is_nd = (k % NZ_BLOCK != 0) && (k % NZ_BLOCK <= NZ_BORDER);
        const uint32_t expected_kb = is_nd ? k : HostDftPadRowLen(k);
        if (tiling.Kb != expected_kb) {
            std::fprintf(stderr, "Mismatch at k=%u: Kb=%u expected=%u\n",
                         k, tiling.Kb, expected_kb);
            return 1;
        }
    }
    return 0;
}
"""


def test_prepare_tiling_kb_matches_dft_gen():
    """Verify PrepareTiling Kb matches Rfft1DDftGen for all n in 1..1024."""
    header_text = FAST_H.read_text(encoding="utf-8")
    cpp_text = FAST_CPP.read_text(encoding="utf-8")
    assert "DftMatrPadLen<NZ_BLOCK>(fftLength)" in cpp_text
    match = re.search(
        r"PrepareTiling\([^\)]*\)\s*\{(?P<body>.*?)\n\}",
        header_text,
        re.DOTALL,
    )
    assert match is not None
    body = match.group("body")
    code_lines = []
    for raw in body.splitlines():
        stripped = raw.split("//", 1)[0].strip()
        if stripped:
            code_lines.append(stripped)
    code_body = "\n".join(code_lines)
    assert "tiling.Kb = k + (NZ_BLOCK - k % NZ_BLOCK);" in code_body
    assert "BLOCK_LEN_FP32" not in code_body


def test_prepare_tiling_kb_compiled(tmp_path):
    """Compile rfft1_d_fast.h on host stubs when g++ is available."""
    compiler = shutil.which("g++")
    if compiler is None:
        return
    inc = tmp_path / "stubs"
    (inc / "kernel_tiling").mkdir(parents=True)
    (inc / "lib" / "matrix" / "matmul").mkdir(parents=True)
    (inc / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    (inc / "kernel_tiling" / "kernel_tiling.h").write_text(
        TILING_STUB, encoding="utf-8"
    )
    (inc / "lib" / "matrix" / "matmul" / "matmul.h").write_text(
        MATMUL_STUB, encoding="utf-8"
    )
    (inc / "lib" / "matmul_intf.h").write_text("#pragma once\n", encoding="utf-8")
    (inc / "common_func.h").write_text("#pragma once\n", encoding="utf-8")
    exe = tmp_path / "check_fast_tiling_kb"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(FAST_H.parent),
        "-x",
        "c++",
        "-",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    subprocess.run([str(exe)], check=True)
