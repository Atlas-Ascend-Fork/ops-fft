# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: arch32 DFT paths avoid zero-byte workspace allocations."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DFT_SPECS = [
    (
        "fft1d_dft",
        ROOT / "src" / "fft1_d" / "arch32" / "dft" / "fft1_d_dft.cpp",
        ROOT / "src" / "fft1_d",
        '#include "../../fft1_d.h"',
        '#include "fft1_d.h"',
        "aclfftFft1DDft(in_buf, out_buf, 4, 0, 1, 1, nullptr)",
    ),
    (
        "irfft1d_dft",
        ROOT / "src" / "irfft1_d" / "arch32" / "dft" / "irfft1_d_dft.cpp",
        ROOT / "src" / "irfft1_d",
        '#include "../irfft1_d.h"',
        '#include "irfft1_d.h"',
        "aclfftIrfft1DDft(in_buf, out_buf, 4, 0, 1, 0, nullptr)",
    ),
    (
        "rfft1d_dft",
        ROOT / "src" / "rfft1_d" / "arch32" / "dft" / "rfft1_d_dft.cpp",
        ROOT / "src" / "rfft1_d",
        '#include "../rfft1_d.h"',
        '#include "rfft1_d.h"',
        "aclfftRfft1DDft(in_buf, out_buf, 4, 0, 1, 1, nullptr)",
    ),
]

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "fft1_d_dft_kernel.h": "#pragma once\n",
    "irfft1_d_dft_kernel.h": "#pragma once\n",
    "rfft1_d_dft_kernel.h": "#pragma once\n",
    "tiling/platform/platform_ascendc.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "namespace platform_ascendc {\n"
        "inline uint32_t g_system_workspace_size = 0;\n"
        "enum class SocVersion { ASCEND910B = 0 };\n"
        "struct PlatformAscendCManager {\n"
        "    static PlatformAscendCManager* GetInstance() {\n"
        "        static PlatformAscendCManager inst;\n"
        "        return &inst;\n"
        "    }\n"
        "    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }\n"
        "    uint32_t GetCoreNumAic() { return 2; }\n"
        "    uint32_t GetCoreNumAiv() { return 4; }\n"
        "    uint32_t GetLibApiWorkSpaceSize() { return g_system_workspace_size; }\n"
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
        "#include <unordered_map>\n"
        "#include <vector>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
        "constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;\n"
        "constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;\n"
        "constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline std::unordered_map<void*, size_t> g_allocations;\n"
        "inline size_t g_workspace_size = 0;\n"
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
        "    if (n == 0) {\n"
        "        return ACL_ERROR_INVALID_PARAM;\n"
        "    }\n"
        "    *p = std::malloc(n);\n"
        "    if (*p) {\n"
        "        g_allocations.emplace(*p, n);\n"
        "    }\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtFree(void* p) {\n"
        "    g_allocations.erase(p);\n"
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
        "template <typename T>\n"
        "inline void ObserveDftLaunch(void*, void*, void*, void* workspace,\n"
        "                             const T&) {\n"
        "    g_workspace_size = g_allocations.at(workspace);\n"
        "}\n"
    ),
}

LAUNCH_RE = re.compile(
    r"(?:Irfft1DDftKernel::dft_c2r|Rfft1DDftKernel::dft_r2c|dft)"
    r"\s*<<<.*?>>>\s*\(([^;]*)\)\s*;",
    re.DOTALL,
)


def _prepare_tu(src_path: Path, old_inc: str, new_inc: str) -> str:
    """Normalize local header include and stub out AscendC kernel launches."""
    text = src_path.read_text(encoding="utf-8").replace(old_inc, new_inc)
    patched, count = LAUNCH_RE.subn(r"ObserveDftLaunch(\1);", text, count=1)
    assert count == 1, f"Failed to strip kernel launch in {src_path}"
    return "#define __gm__\n" + patched


@pytest.mark.parametrize(
    "name,src_path,inc_dir,old_inc,new_inc,call_expr",
    DFT_SPECS,
)
def test_arch32_dft_workspace(tmp_path, name, src_path, inc_dir, old_inc, new_inc,
                              call_expr):
    """Check the allocation passed to each DFT launch."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch32 dft zero-workspace test")

    stub_dir = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        header = stub_dir / rel
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(content, encoding="utf-8")

    tu_path = tmp_path / f"{name}_tu.cpp"
    tu_path.write_text(_prepare_tu(src_path, old_inc, new_inc), encoding="utf-8")

    inc_name = new_inc.split('"')[1]
    driver = tmp_path / f"{name}_driver.cpp"
    driver.write_text(
        f"#include <cassert>\n"
        f"#include <cstdlib>\n"
        '#include "acl/acl.h"\n'
        '#include "tiling/platform/platform_ascendc.h"\n'
        f'#include "{inc_name}"\n'
        "int main(int argc, char** argv) {\n"
        "    assert(argc == 2);\n"
        "    const auto size = static_cast<uint32_t>(std::atoi(argv[1]));\n"
        "    platform_ascendc::g_system_workspace_size = size;\n"
        "    float in_buf[16] = {};\n"
        "    float out_buf[16] = {};\n"
        f"    assert({call_expr} == 0);\n"
        "    assert(g_workspace_size == (size > 0 ? size : 32));\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    binary = tmp_path / f"{name}_test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(stub_dir),
            "-I",
            str(inc_dir),
            "-I",
            str(src_path.parent),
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
    for sys_workspace_size in ("0", "256"):
        subprocess.run([str(binary), sys_workspace_size], check=True)
