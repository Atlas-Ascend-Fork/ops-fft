# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: aclfftRfft1DR2CFft31 and Fft32 enforce valid n ranges."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FFT31_SRC = (
    ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft3_1" / "rfft1_d_r2c_fft3_1.cpp"
)
FFT32_SRC = (
    ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft3_2" / "rfft1_d_r2c_fft3_2.cpp"
)

TILING_HDR = (
    "#pragma once\n"
    "#include <cstdint>\n"
    "struct Rfft1DR2CFftTilingData {\n"
    "    uint32_t N{0};\n"
    "    uint32_t batch{0};\n"
    "    uint32_t n1{0};\n"
    "    uint32_t n2{0};\n"
    "    uint32_t n3{0};\n"
    "};\n"
)

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n#define __gm__\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "rfft1_d_r2c_fft3_1_kernel.h": "#pragma once\n",
    "rfft1_d_r2c_fft3_2_kernel.h": "#pragma once\n",
    "rfft1_d_r2c_fft3_1_tilingdata.h": TILING_HDR,
    "rfft1_d_r2c_fft3_2_tilingdata.h": TILING_HDR,
    "tiling/platform/platform_ascendc.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "namespace platform_ascendc {\n"
        "struct PlatformAscendCManager {\n"
        "    static PlatformAscendCManager* GetInstance() {\n"
        "        static PlatformAscendCManager inst;\n"
        "        return &inst;\n"
        "    }\n"
        "    uint32_t GetCoreNumAic() { return 2; }\n"
        "    uint32_t GetCoreNumAiv() { return 4; }\n"
        "};\n"
        "}\n"
    ),
    "acl/acl.h": (
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdlib>\n"
        "#include <cstring>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
        "constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;\n"
        "constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;\n"
        "constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
        "    *p = std::malloc(n ? n : 1);\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtMallocHost(void** p, size_t n) {\n"
        "    *p = std::malloc(n ? n : 1);\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtMemset(void* p, size_t, int v, size_t n) {\n"
        "    if (p && n) std::memset(p, v, n);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtGetHardwareSyncAddr(void** addr) {\n"
        "    *addr = reinterpret_cast<void*>(0x1);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    ),
}

TEST_DRIVER = r"""
#include <cassert>
#include <cstdint>
#include "rfft1_d.h"

int g_kernel_launches = 0;

int main() {
    float dummy_in[4] = {};
    float dummy_out[4] = {};

    const uint32_t fft31_bad[] = {2u, 512u, 131072u, 4194304u};
    for (uint32_t n : fft31_bad) {
        g_kernel_launches = 0;
        assert(aclfftRfft1DR2CFft31(dummy_in, dummy_out, n, 1u, 1, nullptr) ==
               100000);
        assert(g_kernel_launches == 0);
    }

    const uint32_t fft31_ok[] = {1024u, 32768u, 65536u};
    for (uint32_t n : fft31_ok) {
        g_kernel_launches = 0;
        assert(aclfftRfft1DR2CFft31(dummy_in, dummy_out, n, 1u, 1, nullptr) ==
               0);
        assert(g_kernel_launches == 1);
    }

    const uint32_t fft32_bad[] = {2u, 512u, 4194304u};
    for (uint32_t n : fft32_bad) {
        g_kernel_launches = 0;
        assert(aclfftRfft1DR2CFft32(dummy_in, dummy_out, n, 1u, 1, nullptr) ==
               100000);
        assert(g_kernel_launches == 0);
    }

    const uint32_t fft32_ok[] = {1024u, 16384u, 131072u, 2097152u};
    for (uint32_t n : fft32_ok) {
        g_kernel_launches = 0;
        assert(aclfftRfft1DR2CFft32(dummy_in, dummy_out, n, 1u, 1, nullptr) ==
               0);
        assert(g_kernel_launches == 1);
    }
    return 0;
}
"""


def _prepare_host_tu(src_text: str) -> str:
    """Normalize local includes and stub Ascend kernel launch."""
    text = src_text.replace('#include "../rfft1_d.h"', '#include "rfft1_d.h"')
    text = text.replace(
        '#include "../rfft1_d_r2c_host_common.h"',
        '#include "rfft1_d_r2c_host_common.h"',
    )
    text = text.replace(
        "namespace RfftHost = Rfft1DR2CCommonHost;",
        "extern int g_kernel_launches;\nnamespace RfftHost = Rfft1DR2CCommonHost;",
    )
    pattern = re.compile(
        r"Rfft1DR2CFft\w+Kernel::fft3_[12]_r2c<<<.*?>>>\(.*?\);\s*\}",
        re.DOTALL,
    )
    stub = (
        "(void)coreNum;\n"
        "            (void)stream;\n"
        "            (void)dev;\n"
        "            ++g_kernel_launches;\n"
        "        }"
    )
    patched, count = pattern.subn(stub, text, count=1)
    assert count == 1, "kernel launch pattern did not match"
    return patched


def test_r2c_fft3_entry_guards():
    """Verify Fft31 and Fft32 enforce documented n ranges at entry."""
    s1 = FFT31_SRC.read_text(encoding="utf-8")
    s2 = FFT32_SRC.read_text(encoding="utf-8")
    assert "kMinFft3N = 1024u" in s1 and "kMaxFft31N = 65536u" in s1
    assert "if (n < kMinFft3N || n > kMaxFft31N)" in s1
    assert "kMinFft3N = 1024u" in s2 and "kMaxFft32N = 2097152u" in s2
    assert "if (n < kMinFft3N || n > kMaxFft32N)" in s2


def test_aclfft_rfft1d_r2c_fft3_n_ranges(tmp_path):
    """Host compile Fft31 and Fft32 to verify out-of-range n is rejected."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c fft3 entry range test")

    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    tu1 = tmp_path / "fft3_1_host.cpp"
    tu2 = tmp_path / "fft3_2_host.cpp"
    tu1.write_text(
        _prepare_host_tu(FFT31_SRC.read_text(encoding="utf-8")), encoding="utf-8"
    )
    tu2.write_text(
        _prepare_host_tu(FFT32_SRC.read_text(encoding="utf-8")), encoding="utf-8"
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_fft3_ranges"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "src" / "rfft1_d"),
        "-I" + str(ROOT / "src" / "rfft1_d" / "arch32"),
        "-I" + str(ROOT / "src" / "common" / "host"),
        "-I" + str(ROOT / "src" / "common" / "tiling"),
        str(tu1),
        str(tu2),
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
