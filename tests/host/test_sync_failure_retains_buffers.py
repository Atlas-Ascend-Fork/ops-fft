# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host contract tests for the sync-failure retain policy (issue #811).

When aclrtSynchronizeStream fails the in-flight kernel may still read or write
the device buffers owned by stack RAII guards; freeing them at unwind is a
Use-After-Free. The entries therefore detach their guards (bounded leak) on
sync failure instead of freeing. Each entry below is compiled against host
ACL stubs where aclrtFree is counted and aclrtSynchronizeStream is driven by
the driver:

- "fail" mode: the entry must return the injected sync error and must NOT free
  any device buffer (retained).
- "ok" mode: the entry must succeed and free its device buffers through the
  normal RAII path.

Covered paths: raw unique_ptr guards through FftSyncCopyOutput (the three DFT
entries), aggregate holder Retain through FftSyncCopyOutput (fft1_d_b with
Fft1BDevBuffers, irfft1_d_c2r_fft with MixFftDevBuffers), and the member-side
retain inside DeviceBuffers::CopyOutput (rfft1_d_r2c_fft1).
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SYNC_ERROR_CODE = 500200

# Counted allocator stubs: g_free_count tracks aclrtFree (device) calls and
# g_sync_error injects the stream-sync failure from the driver.
ACL_STUB = """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline int g_free_count = 0;
inline int g_free_host_count = 0;
inline int g_sync_error = 0;
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtFree(void* p) {
    if (p != nullptr) {
        ++g_free_count;
    }
    std::free(p);
    return ACL_SUCCESS;
}
inline aclError aclrtMallocHost(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtFreeHost(void* p) {
    if (p != nullptr) {
        ++g_free_host_count;
    }
    std::free(p);
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemset(void*, size_t, int, size_t) {
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(void*) { return g_sync_error; }
inline aclError aclrtGetHardwareSyncAddr(void** addr) {
    *addr = reinterpret_cast<void*>(0x1);
    return ACL_SUCCESS;
}
"""

PLATFORM_STUB = """#pragma once
#include <cstdint>
namespace platform_ascendc {
inline uint32_t g_system_workspace_size = 0;
enum class SocVersion { ASCEND910B = 0 };
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
    uint32_t GetCoreNumAic() { return 2; }
    uint32_t GetCoreNumAiv() { return 4; }
    uint32_t GetLibApiWorkSpaceSize() { return g_system_workspace_size; }
};
}
"""

KERNEL_HEADER_STUB = "#pragma once\n"

# Each spec: name, source, include dir for the entry header, include rewrite
# pairs, extern call expression, launch-strip pattern, launch replacement
# (None = plain removal). Launch stripping mirrors the bad_alloc tests.
SPECS = [
    (
        "fft1d_dft",
        ROOT / "src" / "fft1_d" / "arch32" / "dft" / "fft1_d_dft.cpp",
        ROOT / "src" / "fft1_d",
        [('#include "../../fft1_d.h"', '#include "fft1_d.h"')],
        "aclfftFft1DDft(in_buf, out_buf, 4, 0, 1, 1, nullptr)",
        re.compile(r"dft\s*<<<.*?>>>\s*\(([^;]*)\)\s*;", re.DOTALL),
        None,
    ),
    (
        "irfft1d_dft",
        ROOT / "src" / "irfft1_d" / "arch32" / "dft" / "irfft1_d_dft.cpp",
        ROOT / "src" / "irfft1_d",
        [('#include "../irfft1_d.h"', '#include "irfft1_d.h"')],
        "aclfftIrfft1DDft(in_buf, out_buf, 4, 0, 1, 0, nullptr)",
        re.compile(r"Irfft1DDftKernel::dft_c2r\s*<<<.*?>>>\s*\(([^;]*)\)\s*;", re.DOTALL),
        None,
    ),
    (
        "rfft1d_dft",
        ROOT / "src" / "rfft1_d" / "arch32" / "dft" / "rfft1_d_dft.cpp",
        ROOT / "src" / "rfft1_d",
        [('#include "../rfft1_d.h"', '#include "rfft1_d.h"')],
        "aclfftRfft1DDft(in_buf, out_buf, 4, 0, 1, 1, nullptr)",
        re.compile(r"Rfft1DDftKernel::dft_r2c\s*<<<.*?>>>\s*\(([^;]*)\)\s*;", re.DOTALL),
        None,
    ),
    (
        "fft1d_b",
        ROOT / "src" / "fft1_d" / "arch32" / "fft_b" / "fft1_d_b.cpp",
        ROOT / "src" / "fft1_d",
        [('#include "../../fft1_d.h"', '#include "fft1_d.h"')],
        "aclfftFft1DB(in_buf, out_buf, 256u, 0, 1, 0, nullptr)",
        re.compile(r"FFT1DBKernel::fft_b\s*<<<.*?>>>\s*\(([^;]*)\)\s*;", re.DOTALL),
        None,
    ),
    (
        "c2r_mix",
        ROOT / "src" / "irfft1_d" / "arch32" / "c2r_fft" / "irfft1_d_c2r_fft.cpp",
        ROOT / "src" / "irfft1_d",
        [('#include "../../irfft1_d.h"', '#include "irfft1_d.h"')],
        "aclfftIrfft1DC2RFft(in_buf, out_buf, 6, 0, 1, 0, nullptr)",
        re.compile(r"static aclError LaunchC2RFftKernel\(.*?\n\}\n", re.DOTALL),
        "static aclError LaunchC2RFftKernel(int64_t, std::vector<int64_t>&, int64_t, "
        "uint32_t, void*, const FftMixHostCommon::MixFftDevBuffers&) { return ACL_SUCCESS; }\n",
    ),
    (
        "r2c_fft1",
        ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft1" / "rfft1_d_r2c_fft1.cpp",
        ROOT / "src" / "rfft1_d",
        [
            ('#include "../rfft1_d.h"', '#include "rfft1_d.h"'),
            ('#include "../rfft1_d_r2c_host_common.h"', '#include "rfft1_d_r2c_host_common.h"'),
        ],
        "aclfftRfft1DR2CFft1(in_buf, out_buf, 4, 1, 1, nullptr)",
        re.compile(r"Rfft1DR2CFft1Kernel::fft1_r2c\s*<<<.*?>>>\s*\(([^;]*)\)\s*;", re.DOTALL),
        None,
    ),
]

STUB_HEADERS = {
    "platform/platform_info.h": KERNEL_HEADER_STUB,
    "log/log.h": KERNEL_HEADER_STUB,
    "kernel_operator.h": KERNEL_HEADER_STUB,
    "kernel_tiling/kernel_tiling.h": KERNEL_HEADER_STUB,
    "lib/matrix/matmul/matmul.h": KERNEL_HEADER_STUB,
    "lib/matmul_intf.h": KERNEL_HEADER_STUB,
    "fft1_d_dft_kernel.h": KERNEL_HEADER_STUB,
    "irfft1_d_dft_kernel.h": KERNEL_HEADER_STUB,
    "rfft1_d_dft_kernel.h": KERNEL_HEADER_STUB,
    "fft1_d_b_kernel.h": KERNEL_HEADER_STUB,
    "rfft1_d_r2c_fft_kernel.h": KERNEL_HEADER_STUB,
    "irfft1_d_c2r_fft_kernel.h": KERNEL_HEADER_STUB,
    "rfft1_d_r2c_fft1_kernel.h": KERNEL_HEADER_STUB,
    "acl/acl.h": ACL_STUB,
    "tiling/platform/platform_ascendc.h": PLATFORM_STUB,
}


def _driver(call_expr: str, entry_header: str) -> str:
    return (
        "#include <cassert>\n"
        "#include <cstring>\n"
        "#include <iostream>\n"
        '#include "acl/acl.h"\n'
        '#include "' + entry_header + '"\n'
        "int main(int argc, char** argv) {\n"
        "    assert(argc == 2);\n"
        '    const bool fail = std::strcmp(argv[1], "fail") == 0;\n'
        "    g_sync_error = fail ? " + str(SYNC_ERROR_CODE) + " : 0;\n"
        "    float in_buf[512] = {};\n"
        "    float out_buf[512] = {};\n"
        "    const aclError err = " + call_expr + ";\n"
        '    std::cout << "STATUS " << err << " FREE " << g_free_count << std::endl;\n'
        "    if (fail) {\n"
        "        assert(err == " + str(SYNC_ERROR_CODE) + ");\n"
        "        assert(g_free_count == 0);\n"
        "    } else {\n"
        "        assert(err == ACL_SUCCESS);\n"
        "        assert(g_free_count > 0);\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )


def _prepare_tu(src_path: Path, rewrites, launch_re, launch_replacement):
    """Rewrite local includes, strip the kernel launch, define __gm__ away."""
    text = src_path.read_text(encoding="utf-8")
    for old, new in rewrites:
        assert old in text, f"include rewrite anchor missing in {src_path}: {old}"
        text = text.replace(old, new)
    replacement = launch_replacement if launch_replacement is not None else ""
    patched, count = launch_re.subn(replacement, text, count=1)
    assert count == 1, f"launch strip failed for {src_path}"
    return "#define __gm__\n" + patched


def _write_stubs(stub_dir: Path) -> None:
    """Materialize the stub header tree under stub_dir."""
    for rel, content in STUB_HEADERS.items():
        header = stub_dir / rel
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(content, encoding="utf-8")


def _gxx_compile_cmd(compiler, name, tmp_path: Path, spec) -> list:
    """Assemble the host g++ command for one entry build."""
    _, _, entry_inc, _, _, _, _ = spec
    return [
        compiler,
        "-std=c++17",
        "-I",
        str(tmp_path / "stubs"),
        "-I",
        str(entry_inc),
        "-I",
        str(spec[1].parent),
        "-I",
        str(ROOT / "src" / "rfft1_d" / "arch32"),
        "-I",
        str(ROOT / "src" / "common" / "host"),
        "-I",
        str(ROOT / "src" / "common" / "tiling"),
        str(tmp_path / f"{name}_tu.cpp"),
        str(tmp_path / f"{name}_driver.cpp"),
        "-o",
        str(tmp_path / f"{name}_check"),
    ]


def _compile_entry(compiler, name, tmp_path: Path, spec) -> Path:
    """Write stubs/TU/driver, compile one entry, return the binary path."""
    _, src_path, _, rewrites, call_expr, launch_re, launch_replacement = spec
    _write_stubs(tmp_path / "stubs")
    tu_path = tmp_path / f"{name}_tu.cpp"
    tu_path.write_text(_prepare_tu(src_path, rewrites, launch_re, launch_replacement), encoding="utf-8")
    driver_path = tmp_path / f"{name}_driver.cpp"
    entry_header = rewrites[0][1][len('#include "'):-1]
    driver_path.write_text(_driver(call_expr, entry_header), encoding="utf-8")
    build = subprocess.run(
        _gxx_compile_cmd(compiler, name, tmp_path, spec),
        check=False,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, f"compile failed for {name}:\n{build.stderr}"
    return tmp_path / f"{name}_check"


def _run_retain_modes(binary: Path, name: str) -> None:
    """Run the fail/ok modes; failures surface driver output for diagnosis."""
    for mode in ("fail", "ok"):
        run = subprocess.run(
            [str(binary), mode],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, f"{name}[{mode}] failed:\n{run.stdout}\n{run.stderr}"


@pytest.mark.parametrize("name", [spec[0] for spec in SPECS])
def test_sync_failure_retains_device_buffers(tmp_path, name):
    """Sync failure retains in-flight buffers; success keeps RAII frees (#811)."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the sync-failure retain test")
    spec = next(s for s in SPECS if s[0] == name)
    binary = _compile_entry(compiler, name, tmp_path, spec)
    _run_retain_modes(binary, name)
