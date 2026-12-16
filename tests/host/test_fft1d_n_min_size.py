# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: aclfftFft1DN rejects n below 32768 threshold."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "fft1_d" / "arch32" / "fft_n" / "fft1_d_n.cpp"
DEVICE_TEST = ROOT / "src" / "fft1_d" / "tests" / "fft1_d_test_arch32.cpp"

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "fft1_d_n_kernel.h": "#pragma once\n",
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
        "#include <cmath>\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdlib>\n"
        "#include <memory>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
        "constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;\n"
        "constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;\n"
        "constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline int g_malloc_calls = 0;\n"
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
        "    ++g_malloc_calls;\n"
        "    *p = std::malloc(n ? n : 1);\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtFree(void* p) {\n"
        "    std::free(p);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtFreeHost(void* p) {\n"
        "    std::free(p);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtMemcpy(\n"
        "    void*, size_t, const void*, size_t, int) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtGetHardwareSyncAddr(void** addr) {\n"
        "    *addr = reinterpret_cast<void*>(0x1);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    ),
}

LAUNCH_RE = re.compile(
    r"FFT1DNKernel::fft_n\s*<<<.*?>>>\s*\([^;]*\)\s*;",
    re.DOTALL,
)

BAD_SIZES_RE = re.compile(
    r"run_fft_n_min_size_reject_test.*?const uint32_t bad_sizes\[\] = \{([^}]+)\}",
    re.DOTALL,
)

TEST_DRIVER_TEMPLATE = r"""
#include <cassert>
#include <vector>
#include "fft1_d.h"

extern int g_malloc_calls;

int main() {
    float dummy_in[4] = {};
    float dummy_out[4] = {};
    const uint32_t bad_sizes[] = {__BAD_SIZES__};
    for (uint32_t n : bad_sizes) {
        assert(aclfftFft1DN(dummy_in, dummy_out, n, 0, 1, 1, nullptr) == 100000);
    }
    assert(g_malloc_calls == 0);

    std::vector<float> valid_in(32768 * 2, 0.0f);
    std::vector<float> valid_out(32768 * 2, 0.0f);
    assert(aclfftFft1DN(
               valid_in.data(), valid_out.data(), 32768u, 0, 1, 1, nullptr) == 0);
    assert(g_malloc_calls > 0);
    return 0;
}
"""


def _load_bad_sizes_literal() -> str:
    """Read bad_sizes list directly from the device test so both stay in sync."""
    match = BAD_SIZES_RE.search(DEVICE_TEST.read_text(encoding="utf-8"))
    assert match is not None, "bad_sizes list not found in device test"
    return " ".join(match.group(1).split())


def _prepare_tu(src_text: str) -> str:
    """Normalize local header include and strip device kernel launch."""
    text = src_text.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
    patched, count = LAUNCH_RE.subn("(void)0;", text, count=1)
    assert count == 1, "FFT1DNKernel::fft_n launch did not match"
    return "#define __gm__\n" + patched


def test_aclfft_fft1d_n_rejects_small_power_of_two(tmp_path):
    """Compile and execute aclfftFft1DN rejecting n below 32768."""
    bad_sizes_literal = _load_bad_sizes_literal()
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft1d_n min-size test")

    stub_dir = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        header = stub_dir / rel
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(content, encoding="utf-8")

    tu_path = tmp_path / "fft1_d_n_tu.cpp"
    tu_path.write_text(
        _prepare_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8"
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        TEST_DRIVER_TEMPLATE.replace("__BAD_SIZES__", bad_sizes_literal),
        encoding="utf-8",
    )

    binary = tmp_path / "test_fft1d_n_min_size"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(stub_dir),
            "-I",
            str(ROOT / "src" / "fft1_d"),
            "-I",
            str(SOURCE.parent),
            "-I",
            str(ROOT / "src" / "common" / "host"),
            "-I",
            str(ROOT / "src" / "common" / "tiling"),
            str(tu_path),
            str(driver),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
