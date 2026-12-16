# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for InitMixRadixShort and IsMixRadixValid in fft_common_core.h."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "tiling/platform/platform_ascendc.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "acl/acl.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "inline aclError aclrtFree(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtFreeHost(void*) { return ACL_SUCCESS; }\n"
        # issue #715：fft_common_core.h 新增 FftSyncCopyOutput/FftReadLaunchStatus
        # 内联助手引用同步/回拷/线程级错误码 API，stub 须提供声明保证 TU 可解析
        # （对齐 test_r2c_fft3_entry_n_range 口径）
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return ACL_SUCCESS; }\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
    ),
}

TEST_DRIVER = r'''
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "fft_common_core.h"

namespace {

bool Is128Smooth(int64_t n)
{
    if (n <= 0) {
        return false;
    }
    int64_t x = n;
    for (int64_t p = 2; p <= RADIX_ADDR_START && x > 1; ++p) {
        while (x % p == 0) {
            x /= p;
        }
    }
    return x == 1;
}

}  // namespace

int main()
{
    assert(!IsMixRadixValid({}, 0));
    assert(!IsMixRadixValid({0}, 0));
    assert(!IsMixRadixValid({-2}, -2));
    assert(IsMixRadixValid({1}, 1));
    assert(!IsMixRadixValid({1, 1}, 1));
    assert(!IsMixRadixValid({131, 1, 1}, 131));
    assert(!IsMixRadixValid({131, 1, 2}, 262));
    assert(!IsMixRadixValid({169, 169}, 28561));
    assert(!IsMixRadixValid({143, 169}, 24167));

    // Legal RADIX_MIX sizes under 32768 that require 4-stage fallback
    const std::vector<int64_t> fourStageSizes = {24167, 28561, 31603};
    for (int64_t n : fourStageSizes) {
        std::vector<int64_t> radixVec;
        InitMixRadixShort(n, radixVec);
        assert(IsMixRadixValid(radixVec, n));
        for (int64_t r : radixVec) {
            assert(r >= RADIX_ADDR_END && r <= RADIX_ADDR_START);
        }
    }

    // Unsupported inputs containing prime factors > 128 must be rejected
    const std::vector<int64_t> invalidSizes = {131, 257, 262, 17947, 32749};
    for (int64_t n : invalidSizes) {
        std::vector<int64_t> radixVec;
        InitMixRadixShort(n, radixVec);
        assert(!IsMixRadixValid(radixVec, n));
    }

    // Exhaustive check across [1, 32767]
    for (int64_t n = 1; n < 32768; ++n) {
        std::vector<int64_t> radixVec;
        InitMixRadixShort(n, radixVec);
        const bool valid = IsMixRadixValid(radixVec, n);
        if (valid != Is128Smooth(n)) {
            std::cerr << "Mismatch at n=" << n << ": valid=" << valid << "\n";
            return 1;
        }
    }

    return 0;
}
'''


def test_init_mix_radix_short_and_validation(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ host radix test")
    for rel_path, content in STUB_HEADERS.items():
        header = tmp_path / rel_path
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(content, encoding="utf-8")
    source = tmp_path / "test_mix_radix_short.cpp"
    source.write_text(TEST_DRIVER, encoding="utf-8")
    executable = tmp_path / "test_mix_radix_short"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{tmp_path}",
            f"-I{ROOT / 'src/common/host'}",
            f"-I{ROOT / 'src/common/tiling'}",
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(executable)], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
