# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: aclfftIrfft1DC2RFft rejects n < 2 before C2R_odd."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "irfft1_d" / "arch32" / "c2r_fft" / "irfft1_d_c2r_fft.cpp"

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "irfft1_d_c2r_fft_kernel.h": "#pragma once\n",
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
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
        "constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;\n"
        "constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;\n"
        "constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
        "inline int g_malloc_calls = 0;\n"
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
        "    ++g_malloc_calls;\n"
        "    *p = std::malloc(n ? n : 1);\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        # issue #715：fft_common_core.h 的 FftReadLaunchStatus/FftSyncCopyOutput 内联
        # 助手引用线程级错误码 API，stub 补声明保证 TU 可解析
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtGetHardwareSyncAddr(void** addr) {\n"
        "    *addr = reinterpret_cast<void*>(0x1);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    ),
}

TEST_DRIVER = r"""
#include <cassert>
#include "irfft1_d.h"

int main() {
    float dummy_in[4] = {};
    float dummy_out[4] = {};
    assert(aclfftIrfft1DC2RFft(dummy_in, dummy_out, 0, 0, 1, 0, nullptr) ==
           100000);
    assert(aclfftIrfft1DC2RFft(dummy_in, dummy_out, 1, 0, 1, 0, nullptr) ==
           100000);
    return 0;
}
"""


def _prepare_host_tu(src_text: str) -> str:
    """Normalize header include path and stub device kernel launch."""
    text = src_text.replace('#include "../../irfft1_d.h"', '#include "irfft1_d.h"')
    pattern = re.compile(
        r"static aclError LaunchC2RFftKernel\(.*?\n\}\n",
        re.DOTALL,
    )
    stub_fn = (
        "static aclError LaunchC2RFftKernel(int64_t, std::vector<int64_t>&, "
        "int64_t, uint32_t, void*, const FftMixHostCommon::MixFftDevBuffers&) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    )
    patched, count = pattern.subn(stub_fn, text, count=1)
    assert count == 1, "LaunchC2RFftKernel pattern did not match"
    return patched


def test_irfft1d_c2r_rejects_n_lt_2():
    """Verify ValidateIrfft1DC2RFftParams rejects n < 2 rather than n == 0."""
    src = SOURCE.read_text(encoding="utf-8")
    assert "if (n < 2)" in src


def test_aclfft_irfft1d_c2r_fft_rejects_n0_and_n1(tmp_path):
    """编译运行 C2R_fft 入口：n=0 与 n=1 均返回 ACL_ERROR_INVALID_PARAM。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for irfft1d c2r n<2 reject test")
    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    tu = tmp_path / "irfft1_d_c2r_fft_host.cpp"
    tu.write_text(
        _prepare_host_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8"
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_c2r_reject_n1"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "src" / "irfft1_d"),
        "-I" + str(ROOT / "src" / "common" / "host"),
        "-I" + str(ROOT / "src" / "common" / "tiling"),
        str(tu),
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
