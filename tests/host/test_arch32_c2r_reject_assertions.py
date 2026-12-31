# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests: arch32 C2R reject assertions pass isForward=0 to hit target guards."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "irfft1_d" / "arch32" / "c2r_fft" / "irfft1_d_c2r_fft.cpp"
DEVICE_TEST = ROOT / "src" / "fft1_d" / "tests" / "fft1_d_test_arch32.cpp"

CALL_RE = re.compile(r"aclfftIrfft1DC2RFft\(([^)]+)\)")
LAUNCH_RE = re.compile(r"static aclError LaunchC2RFftKernel\(.*?\n\}\n", re.DOTALL)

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
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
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
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtGetHardwareSyncAddr(void** addr) {\n"
        "    *addr = reinterpret_cast<void*>(0x1);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    ),
}

DRIVER_TEMPLATE = r"""
#include <cassert>
#include <cstdlib>
#include "irfft1_d.h"

extern int g_malloc_calls;

int main(int argc, char** argv) {
    assert(argc == 2);
    float dummy = 0.0f;
    const int idx = std::atoi(argv[1]);
    aclError err = ACL_SUCCESS;
    if (idx == 0) {
        err = aclfftIrfft1DC2RFft(__CALL_0__);
    } else if (idx == 1) {
        err = aclfftIrfft1DC2RFft(__CALL_1__);
    } else if (idx == 2) {
        err = aclfftIrfft1DC2RFft(__CALL_2__);
    } else {
        return 2;
    }
    assert(err == ACL_ERROR_INVALID_PARAM);
    assert(g_malloc_calls == 0);
    return 0;
}
"""


def _extract_function_body(src_text: str, func_name: str) -> str:
    """Return the braced body of a static void function in fft1_d_test_arch32.cpp."""
    anchor = f"static void {func_name}("
    start = src_text.find(anchor)
    assert start != -1, f"Function not found: {func_name}"
    brace_start = src_text.find("{", start)
    assert brace_start != -1, f"Opening brace not found: {func_name}"
    depth = 0
    for idx in range(brace_start, len(src_text)):
        ch = src_text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src_text[brace_start:idx + 1]
    raise AssertionError(f"Unbalanced braces in {func_name}")


def _extract_target_calls() -> list:
    """Read the three non-direction C2R reject calls directly from fft1_d_test_arch32.cpp."""
    src_text = DEVICE_TEST.read_text(encoding="utf-8")
    entry_calls = CALL_RE.findall(_extract_function_body(src_text, "run_entry_reject_regression_test"))
    norm_calls = CALL_RE.findall(_extract_function_body(src_text, "run_norm_gate_reject_test"))
    assert len(entry_calls) == 2, f"Expected 2 C2R calls in run_entry_reject_regression_test, got {entry_calls}"
    assert len(norm_calls) == 1, f"Expected 1 C2R call in run_norm_gate_reject_test, got {norm_calls}"
    return [
        ("entry_reject_n0", entry_calls[0], "n=0 is not supported"),
        ("entry_reject_batches_overflow", entry_calls[1], "batches=2147483648 exceeds INT32_MAX"),
        ("norm_gate_reject", norm_calls[0], "norm=1 is not supported"),
    ]


def _prepare_host_tu(src_text: str) -> str:
    """Normalize local header include and stub device kernel launch."""
    text = src_text.replace('#include "../../irfft1_d.h"', '#include "irfft1_d.h"')
    stub_fn = (
        "static aclError LaunchC2RFftKernel(int64_t, std::vector<int64_t>&, "
        "int64_t, uint32_t, void*, const FftMixHostCommon::MixFftDevBuffers&) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    )
    patched, count = LAUNCH_RE.subn(stub_fn, text, count=1)
    assert count == 1, "LaunchC2RFftKernel pattern did not match"
    return patched


def test_arch32_c2r_reject_calls_use_valid_direction():
    """Verify the three non-direction C2R reject assertions pass isForward=0."""
    failures = []
    for label, raw_args, _ in _extract_target_calls():
        args = [part.strip() for part in raw_args.split(",")]
        assert len(args) == 7, f"{label}: expected 7 arguments, got {args}"
        if args[5] != "0":
            failures.append(f"{label}: expected isForward=0, got {args[5]} in aclfftIrfft1DC2RFft({raw_args})")
    assert not failures, "\n".join(failures)


def test_arch32_c2r_reject_calls_hit_intended_guards(tmp_path):
    """Compile and run the extracted C2R calls; each must reach its target guard, not isForward!=0."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch32 C2R reject assertions test")

    cases = _extract_target_calls()
    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    tu = tmp_path / "irfft1_d_c2r_fft_host.cpp"
    tu.write_text(_prepare_host_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")

    driver_code = DRIVER_TEMPLATE
    for idx, (_, raw_args, _) in enumerate(cases):
        driver_code = driver_code.replace(f"__CALL_{idx}__", raw_args)
    driver = tmp_path / "driver.cpp"
    driver.write_text(driver_code, encoding="utf-8")
    exe = tmp_path / "test_arch32_c2r_reject_assertions"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-DACLFFT_EXPORTS",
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

    failures = []
    for idx, (label, _, expected_msg) in enumerate(cases):
        run = subprocess.run([str(exe), str(idx)], capture_output=True, text=True, check=True)
        if "isForward=" in run.stderr or expected_msg not in run.stderr:
            failures.append(f"{label}: expected {expected_msg!r}, got stderr={run.stderr.strip()!r}")
    assert not failures, "\n".join(failures)
