# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the error-code table of the FFT common interface in line with the library behavior."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "zh" / "API_Reference" / "FFT_Common_Interface.md"
HEADER = ROOT / "include" / "cann_ops_fft.h"
RESERVED = "保留，当前未使用"
INVALID_PLAN = 1
INVALID_VALUE = 4
INVALID_SIZE = 8
NOT_SUPPORTED = 16

PROBE = """
#include "cann_ops_fft.h"
#include <cstdio>
static void report(const char* name, aclfftResult result) {
    std::printf("%s=%d\\n", name, static_cast<int>(result));
}
static void report_2d_size(const char* plan_name, const char* make_name, int nx, int ny) {
    aclfftHandle plan = nullptr;
    report(plan_name, aclfftPlan2d(&plan, 1, nx, ny, ACLFFT_C2C));
    if (plan != nullptr) {
        aclfftDestroy(plan);
    }
    aclfftHandle empty_plan = nullptr;
    if (aclfftCreate(&empty_plan) != ACLFFT_SUCCESS) {
        std::printf("%s=FAILED_CREATE\\n", make_name);
        return;
    }
    report(make_name, aclfftMakePlan2d(empty_plan, 1, nx, ny, ACLFFT_C2C, nullptr));
    aclfftDestroy(empty_plan);
}

int main() {
    aclfftComplex input[2] = {{1.0f, 2.0f}, {3.0f, 4.0f}};
    aclfftComplex output[2] = {};
    aclfftHandle plan = nullptr;
    report("null_handle", aclfftExecC2C(nullptr, input, output, ACLFFT_FORWARD));
    aclfftCreate(&plan);
    report("created_not_initialized", aclfftExecC2C(plan, input, output, ACLFFT_FORWARD));
    aclfftDestroy(plan);
    report("oversized_nx", aclfftPlan1d(&plan, 1 << 28, ACLFFT_C2C, 1, ACLFFT_HORIZONTAL));
    report("vertical_not_power_of_two", aclfftPlan1d(&plan, 300, ACLFFT_C2C, 1, ACLFFT_VERTICAL));
    report_2d_size("plan2d_zero", "make2d_zero", 0, 32);
    report_2d_size("plan2d_negative", "make2d_negative", 32, -1);
    report_2d_size("plan2d_unsupported", "make2d_unsupported", 16, 32);
    report_2d_size("plan2d_supported", "make2d_supported", 32, 64);
    return 0;
}
"""


@pytest.fixture(scope="module")
def library_codes(tmp_path_factory):
    """Compile the real library sources against a stub acl header and run the probe."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for this C++ diagnostic test")
    directory = tmp_path_factory.mktemp("error_codes")
    include = directory / "include/acl"
    include.mkdir(parents=True)
    (include / "acl.h").write_text("#pragma once\ntypedef void* aclrtStream;\n", encoding="utf-8")
    source = directory / "probe.cpp"
    source.write_text(PROBE, encoding="utf-8")
    command = [compiler, "-std=c++17", "-I" + str(include.parent)]
    command += ["-I" + str(ROOT / "include"), "-I" + str(ROOT / "lib"), str(source)]
    for path in sorted((ROOT / "lib").glob("*.cpp")):
        command.append(str(path))
    executable = directory / "probe"
    command += ["-o", str(executable)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    run = subprocess.run([str(executable)], capture_output=True, text=True, check=True)
    codes = {}
    for line in run.stdout.splitlines():
        name, _, value = line.partition("=")
        codes[name] = int(value)
    return codes


def table_descriptions():
    """Return the error-code table as a mapping from enum name to description."""
    descriptions = {}
    text = DOC.read_text(encoding="utf-8")
    table = text[text.index("## 错误码"):]
    for line in table.splitlines():
        match = re.match(r"\| `(ACLFFT_[A-Z_]+)` \| \d+ \| (.*) \|\s*$", line)
        if match:
            descriptions[match.group(1)] = match.group(2)
    return descriptions


def result_enumerators():
    """Return the aclfftResult enumerators declared by the public header."""
    header = HEADER.read_text(encoding="utf-8")
    start = header.index("typedef enum aclfftResult_t")
    block = header[start:header.index("} aclfftResult;", start)]
    return re.findall(r"\b(ACLFFT_[A-Z_]+)\s*=\s*\d+", block)


def returned_enumerators():
    """Return the enumerators that the library or the operator sources can return."""
    returned = set()
    for folder in ("lib", "src"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in (".cpp", ".h") or path.name == "fft_utils_api.cpp":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            returned.update(re.findall(r"\bACLFFT_[A-Z_]+\b", text))
    return returned


def test_null_and_uninitialized_handles_return_different_codes(library_codes):
    assert library_codes["null_handle"] == INVALID_VALUE
    assert library_codes["created_not_initialized"] == INVALID_PLAN


def test_out_of_range_fftsize_is_rejected_as_invalid_size(library_codes):
    assert library_codes["oversized_nx"] == INVALID_SIZE
    assert library_codes["vertical_not_power_of_two"] == INVALID_SIZE


@pytest.mark.parametrize("entry", ["plan2d", "make2d"])
def test_2d_plan_distinguishes_nonpositive_and_unsupported_sizes(library_codes, entry):
    assert library_codes[f"{entry}_zero"] == INVALID_SIZE
    assert library_codes[f"{entry}_negative"] == INVALID_SIZE
    assert library_codes[f"{entry}_unsupported"] == NOT_SUPPORTED
    assert library_codes[f"{entry}_supported"] == 0


def test_invalid_plan_row_names_the_real_trigger():
    row = table_descriptions()["ACLFFT_INVALID_PLAN"]

    assert "未创建" not in row, "a handle that was never created returns ACLFFT_INVALID_VALUE"
    assert "aclfftMakePlan1d" in row and "ACLFFT_INVALID_VALUE" in row


def test_invalid_size_row_covers_out_of_range_fftsize():
    row = table_descriptions()["ACLFFT_INVALID_SIZE"]

    assert "fftSize" in row


def test_reserved_rows_are_exactly_the_codes_never_returned():
    descriptions = table_descriptions()
    names = result_enumerators()
    assert sorted(descriptions) == sorted(names), "table rows and enumerators differ"
    never = sorted(set(names) - returned_enumerators())
    reserved = []
    for name in names:
        if RESERVED in descriptions[name]:
            reserved.append(name)

    assert sorted(reserved) == never
