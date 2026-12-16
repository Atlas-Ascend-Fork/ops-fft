# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: aclfftIrfft1DC2RFft catches std::bad_alloc at extern C boundary."""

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
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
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
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>

#include "irfft1_d.h"

void* operator new(std::size_t size) {
    if (size > (1u << 24)) {
        throw std::bad_alloc();
    }
    void* ptr = std::malloc(size ? size : 1);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
    float dummy_in[4] = {};
    float dummy_out[4] = {};
    const aclError err = aclfftIrfft1DC2RFft(
        dummy_in, dummy_out, 1u << 27, 0, 1, 0, nullptr);
    std::cout << "STATUS " << err << std::endl;
    assert(err == 500000);
    return 0;
}
"""


def _prepare_host_tu(src_text: str) -> str:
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


def test_aclfft_irfft1d_c2r_fft_catches_bad_alloc(tmp_path):
    """宿主 OOM 抛出 std::bad_alloc 时由 extern C 边界兜底返回 INTERNAL_ERROR。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for irfft1d c2r bad_alloc boundary test")
    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    tu = tmp_path / "irfft1_d_c2r_fft_host.cpp"
    tu.write_text(_prepare_host_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_c2r_bad_alloc"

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
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "STATUS 500000" in run.stdout, run.stdout + run.stderr
