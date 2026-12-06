# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the Host+Kernel template of the operator guide compilable and reachable through the public API."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "zh" / "develop" / "operator_development_guide.md"
WRAPPER = "<op_name>_kernel_do"
MISLEADING = "由 `lib/` 的 `aclfftExec*` 分发层调用"
DISPATCH_ENTRY = "aclfftExecC2C_1D"

PROBE = """
#include "cann_ops_fft.h"
#include <cstdio>
static int g_exec1d_calls = 0;
extern "C" aclfftResult aclfftExecC2C_1D(aclfftHandle, aclfftComplex*, aclfftComplex*, int)
{
    ++g_exec1d_calls;
    return ACLFFT_SUCCESS;
}
int main() {
    aclfftHandle plan = nullptr;
    aclfftResult created = aclfftPlan1d(&plan, 8, ACLFFT_C2C, 1, ACLFFT_HORIZONTAL);
    aclfftComplex data[8] = {};
    aclfftResult executed = aclfftExecC2C(plan, data, data, ACLFFT_FORWARD);
    std::printf("created=%d executed=%d exec1d_calls=%d\\n", (int)created, (int)executed, g_exec1d_calls);
    aclfftDestroy(plan);
    return 0;
}
"""


def template_block(text):
    """Return the Host+Kernel source template shown under the basic structure section."""
    start = text.index("**基本结构**")
    opening = text.index("```cpp", start)
    end = text.index("```", opening + len("```cpp"))
    return text[opening + len("```cpp"):end]


def test_template_declares_the_kernel_wrapper_before_calling_it():
    block = template_block(GUIDE.read_text(encoding="utf-8"))
    first_call = block.index(WRAPPER + "(inputDevice")

    assert ("void " + WRAPPER + "(") in block[:first_call], (
        "the template calls %s before declaring or defining it, which does not compile" % WRAPPER
    )


def test_template_tiling_struct_declares_every_field_the_kernel_reads():
    block = template_block(GUIDE.read_text(encoding="utf-8"))
    struct_start = block.index("struct <OpName>TilingData {")
    struct_body = block[struct_start:block.index("};", struct_start)]
    declared = set(re.findall(r"int64_t\s+(\w+);", struct_body))
    read_by_kernel = set(re.findall(r"tilingData->(\w+)", block))
    undeclared = sorted(read_by_kernel - declared)

    assert not undeclared, "the template kernel reads tiling fields missing from the template struct: %s" % undeclared


def test_guide_names_the_entries_the_public_api_dispatches_to():
    text = GUIDE.read_text(encoding="utf-8")

    assert MISLEADING not in text, "lib/ aclfftExec* does not call kernel entries such as aclfftRfft1D"
    assert DISPATCH_ENTRY in text


def test_public_api_dispatches_to_the_arch_exec_entry(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for this C++ diagnostic test")
    include = tmp_path / "include/acl"
    include.mkdir(parents=True)
    (include / "acl.h").write_text("#pragma once\ntypedef void* aclrtStream;\n", encoding="utf-8")
    source = tmp_path / "probe.cpp"
    source.write_text(PROBE, encoding="utf-8")
    command = [compiler, "-std=c++17", "-I" + str(include.parent), "-I" + str(ROOT / "include")]
    command += ["-I" + str(ROOT / "lib"), str(source)]
    for path in sorted((ROOT / "lib").glob("*.cpp")):
        command.append(str(path))
    executable = tmp_path / "probe"
    subprocess.run(command + ["-o", str(executable)], check=True, capture_output=True, text=True)
    run = subprocess.run([str(executable)], capture_output=True, text=True, check=True)

    assert run.stdout.strip() == "created=0 executed=0 exec1d_calls=1"
