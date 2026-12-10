#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Host unit tests: 1D R2C/C2R exec entries must validate plan type before rejecting stride > 1."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_HEADERS = {
    "acl/acl.h": (
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "using aclError = int;\n"
        "using aclrtStream = void*;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
    ),
    "tiling/platform/platform_ascendc.h": (
        "#pragma once\n"
        "namespace platform_ascendc {\n"
        "enum class SocVersion {\n"
        "    ASCEND910,\n"
        "    ASCEND910B,\n"
        "    ASCEND950,\n"
        "    ASCEND310P,\n"
        "    ASCEND310B,\n"
        "    ASCEND910_93,\n"
        "};\n"
        "struct PlatformAscendCManager {\n"
        "    static PlatformAscendCManager* GetInstance() {\n"
        "        static PlatformAscendCManager inst;\n"
        "        return &inst;\n"
        "    }\n"
        "    SocVersion GetSocVersion() { return SocVersion::ASCEND950; }\n"
        "};\n"
        "}\n"
    ),
}

KERNEL_STUBS = r"""
#include <cstdint>
#include "acl/acl.h"

extern "C" {
aclError aclfftRfft1D(float*, float*, uint32_t, int32_t, uint32_t, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DFft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DDft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft1(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft2(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft31(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft32(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft4(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftRfft1DR2CFft5(float*, float*, uint32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftIrfft1DFft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftIrfft1DDft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
aclError aclfftIrfft1DC2RFft(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
}
"""

DRIVER_TEMPLATE = r"""
#include <iostream>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"

extern "C" {
aclfftResult aclfftExecR2C_1D(aclfftHandle plan, aclfftReal* idata, aclfftComplex* odata);
aclfftResult aclfftExecC2R_1D(aclfftHandle plan, aclfftComplex* idata, aclfftReal* odata);
}

static int CheckEqual(const char* label, aclfftResult actual, aclfftResult expected) {
    if (actual != expected) {
        std::cerr << "FAIL " << label << ": got=" << static_cast<int>(actual)
                  << " expected=" << static_cast<int>(expected) << std::endl;
        return 1;
    }
    return 0;
}

int main() {
    @IN_TYPE@ idata[4] = {};
    @OUT_TYPE@ odata[4] = {};
    int failures = 0;

    // 1. Mismatched ACLFFT_C2C vertical plan must return ACLFFT_INVALID_TYPE (not NOT_IMPLEMENTED)
    aclfftHandle_t c2c_vertical;
    c2c_vertical.is_initialized = true;
    c2c_vertical.rank = 1;
    c2c_vertical.lengths[0] = 16;
    c2c_vertical.batch = 2;
    c2c_vertical.stride[0] = 2;
    c2c_vertical.type = ACLFFT_C2C;
    failures += CheckEqual(
        "c2c_vertical",
        @ENTRY_FN@(&c2c_vertical, idata, odata),
        ACLFFT_INVALID_TYPE
    );

    // 2. Opposite real/complex vertical plan must also return ACLFFT_INVALID_TYPE
    aclfftHandle_t other_vertical = c2c_vertical;
    other_vertical.type = @OTHER_TYPE@;
    failures += CheckEqual(
        "other_vertical",
        @ENTRY_FN@(&other_vertical, idata, odata),
        ACLFFT_INVALID_TYPE
    );

    // 3. Matched plan type with stride[0] > 1 must return ACLFFT_NOT_IMPLEMENTED
    aclfftHandle_t matched_vertical = c2c_vertical;
    matched_vertical.type = @EXPECTED_TYPE@;
    failures += CheckEqual(
        "matched_vertical",
        @ENTRY_FN@(&matched_vertical, idata, odata),
        ACLFFT_NOT_IMPLEMENTED
    );

    // 4. Uninitialized plan and wrong rank still fail before type/stride checks
    aclfftHandle_t uninit;
    uninit.is_initialized = false;
    uninit.rank = 1;
    uninit.stride[0] = 2;
    uninit.type = ACLFFT_C2C;
    failures += CheckEqual(
        "uninitialized",
        @ENTRY_FN@(&uninit, idata, odata),
        ACLFFT_INVALID_PLAN
    );

    aclfftHandle_t wrong_rank = matched_vertical;
    wrong_rank.rank = 2;
    failures += CheckEqual(
        "wrong_rank",
        @ENTRY_FN@(&wrong_rank, idata, odata),
        ACLFFT_INVALID_VALUE
    );

    return failures == 0 ? 0 : 1;
}
"""

EXEC_API_CASES = [
    pytest.param(
        "src/rfft1_d/arch32/rfft1_d_exec_api.cpp",
        "src/rfft1_d",
        "aclfftExecR2C_1D",
        "aclfftReal",
        "aclfftComplex",
        "ACLFFT_R2C",
        "ACLFFT_C2R",
        id="rfft1_d_arch32",
    ),
    pytest.param(
        "src/rfft1_d/arch35/rfft1_d_exec_api.cpp",
        "src/rfft1_d",
        "aclfftExecR2C_1D",
        "aclfftReal",
        "aclfftComplex",
        "ACLFFT_R2C",
        "ACLFFT_C2R",
        id="rfft1_d_arch35",
    ),
    pytest.param(
        "src/irfft1_d/arch32/irfft1_d_exec_api.cpp",
        "src/irfft1_d",
        "aclfftExecC2R_1D",
        "aclfftComplex",
        "aclfftReal",
        "ACLFFT_C2R",
        "ACLFFT_R2C",
        id="irfft1_d_arch32",
    ),
    pytest.param(
        "src/irfft1_d/arch35/irfft1_d_exec_api.cpp",
        "src/irfft1_d",
        "aclfftExecC2R_1D",
        "aclfftComplex",
        "aclfftReal",
        "ACLFFT_C2R",
        "ACLFFT_R2C",
        id="irfft1_d_arch35",
    ),
]


@pytest.mark.parametrize(
    "src_rel,op_inc_rel,entry_fn,in_type,out_type,expected_type,other_type",
    EXEC_API_CASES,
)
def test_exec_1d_validates_type_before_stride(
    tmp_path,
    src_rel,
    op_inc_rel,
    entry_fn,
    in_type,
    out_type,
    expected_type,
    other_type,
):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to compile 1D exec API tests")

    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    stubs_cpp = tmp_path / "kernel_stubs.cpp"
    stubs_cpp.write_text(KERNEL_STUBS, encoding="utf-8")

    driver_cpp = tmp_path / "driver.cpp"
    driver_cpp.write_text(
        DRIVER_TEMPLATE.replace("@ENTRY_FN@", entry_fn)
        .replace("@IN_TYPE@", in_type)
        .replace("@OUT_TYPE@", out_type)
        .replace("@EXPECTED_TYPE@", expected_type)
        .replace("@OTHER_TYPE@", other_type),
        encoding="utf-8",
    )

    exe = tmp_path / "test_exec_1d"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "lib"),
        "-I" + str(ROOT / "src" / "common" / "host"),
        "-I" + str(ROOT / op_inc_rel),
        str(ROOT / src_rel),
        str(stubs_cpp),
        str(driver_cpp),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
