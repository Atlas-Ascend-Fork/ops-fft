# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for InitTilingData address-space casts in fft_all_mix_tiling_kernel_utils.h."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_FFT_DIR = ROOT / "src" / "common" / "kernel" / "fft"
TILING_DIR = ROOT / "src" / "common" / "tiling"

NON220_DRIVER_CPP = r"""#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>

#define __aicore__
#define __gm__
#define __ubuf__ volatile
#define PIPE_ALL 0

namespace {
alignas(8) uint8_t g_gm_buf[96]{};
alignas(8) uint8_t g_ub_buf[96]{};
int g_dma_calls = 0;
int32_t g_dma_len_burst = 0;
int g_pipe_barriers = 0;
int g_barriers_before_dma = -1;
}  // namespace

namespace AscendC {
template <int Pipe>
inline void PipeBarrier()
{
    (void)Pipe;
    ++g_pipe_barriers;
}
}  // namespace AscendC

inline uintptr_t get_imm(uint64_t imm)
{
    return reinterpret_cast<uintptr_t>(g_ub_buf) + static_cast<uintptr_t>(imm);
}

inline void copy_gm_to_ubuf(__ubuf__ uint8_t *dst, const __gm__ uint8_t *src, int32_t sid,
                            int32_t nburst, int32_t len_burst, int32_t src_stride, int32_t dst_stride)
{
    assert(dst == g_ub_buf && src == g_gm_buf);
    assert(sid == 0 && nburst == 1 && src_stride == 0 && dst_stride == 0);
    g_barriers_before_dma = g_pipe_barriers;
    ++g_dma_calls;
    g_dma_len_burst = len_burst;
    const size_t bytes = static_cast<size_t>(len_burst) * 32U;
    assert(bytes <= sizeof(g_ub_buf));
    for (size_t i = 0; i < bytes; ++i) {
        dst[i] = src[i];
    }
    std::memset(g_gm_buf, 0x5A, sizeof(g_gm_buf));
}

#include "fft_all_mix_tiling_kernel_utils.h"

int main()
{
    std::memset(g_ub_buf, 0xA5, sizeof(g_ub_buf));
    const OpsFft::FftAllMixTilingData expected = {
        17, 1536, 4, 1, {0, 4096, 8192, 12288, 16384}, 0, 0, 0};
    std::memcpy(g_gm_buf, &expected, sizeof(expected));

    OpsFft::FftAllMixTilingData actual{};
    InitTilingData(g_gm_buf, &actual);

    assert(g_dma_calls == 1);
    assert(g_dma_len_burst == 3);
    assert(g_barriers_before_dma == 0);
    assert(g_pipe_barriers == 2);
    assert(actual.batchSize == expected.batchSize);
    assert(actual.fftN == expected.fftN);
    assert(actual.radixListLen == expected.radixListLen);
    assert(actual.isInverse == expected.isInverse);
    for (int i = 0; i < 5; ++i) {
        assert(actual.workspaceOffsets[i] == expected.workspaceOffsets[i]);
    }
    std::cout << "INIT_TILING_NON220_PASS\n";
    return 0;
}
"""

ARCH220_DRIVER_CPP = r"""#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>

#define __aicore__
#define __gm__ volatile
#define __ubuf__

#include "fft_all_mix_tiling_kernel_utils.h"

int main()
{
    alignas(8) uint8_t gm_buf[96]{};
    const OpsFft::FftAllMixTilingData expected = {
        9, 768, 3, 0, {64, 1024, 2048, 3072, 4096}, 0, 0, 0};
    std::memcpy(gm_buf, &expected, sizeof(expected));

    OpsFft::FftAllMixTilingData actual{};
    InitTilingData(gm_buf, &actual);

    assert(actual.batchSize == expected.batchSize);
    assert(actual.fftN == expected.fftN);
    assert(actual.radixListLen == expected.radixListLen);
    assert(actual.isInverse == expected.isInverse);
    for (int i = 0; i < 5; ++i) {
        assert(actual.workspaceOffsets[i] == expected.workspaceOffsets[i]);
    }
    std::cout << "INIT_TILING_220_PASS\n";
    return 0;
}
"""


def _build_and_run(tmp_path: Path, name: str, source: str, aicore_macro: str) -> str:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for InitTilingData host test")
    driver = tmp_path / f"{name}.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / name
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wcast-qual",
        "-Werror=cast-qual",
        f"-D__CCE_AICORE__={aicore_macro}",
        "-I" + str(KERNEL_FFT_DIR),
        "-I" + str(TILING_DIR),
        str(driver),
        "-o",
        str(binary),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"compile failed:\n{build.stderr}"
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    return proc.stdout


def test_init_tiling_data_non220_preserves_ubuf_qualifier(tmp_path):
    """Non-220 InitTilingData must cast tilingdata_in_ub to const __ubuf__ *, not __gm__."""
    stdout = _build_and_run(tmp_path, "test_init_tiling_non220", NON220_DRIVER_CPP, "200")
    assert "INIT_TILING_NON220_PASS" in stdout, stdout


def test_init_tiling_data_220_preserves_gm_qualifier(tmp_path):
    """220 InitTilingData continues to read tiling fields directly via const __gm__ *."""
    stdout = _build_and_run(tmp_path, "test_init_tiling_220", ARCH220_DRIVER_CPP, "220")
    assert "INIT_TILING_220_PASS" in stdout, stdout
