# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Compile and exercise the real R2C FFT2 extern C exception boundary (issue #791)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/rfft1_d/arch32/r2c_fft2/rfft1_d_r2c_fft2.cpp"

STUBS = r"""
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <new>
#include <stdexcept>

using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;

int failureMode = 0;
struct CustomNonStdError {};

static aclError AclfftRfft1DR2CFft2Inner(float*, float*, uint32_t, uint32_t, int, void*) {
    if (failureMode == 1) throw std::bad_alloc();
    if (failureMode == 2) throw std::runtime_error("injected");
    if (failureMode == 3) throw CustomNonStdError{};
    return ACL_SUCCESS;
}
"""

DRIVER = r"""
int main() {
    float x = 0.0F;
    float y = 0.0F;
    if (aclfftRfft1DR2CFft2(&x, &y, 1024u, 1, 1, nullptr) != ACL_SUCCESS) return 1;
    failureMode = 1;
    if (aclfftRfft1DR2CFft2(&x, &y, 1024u, 1, 1, nullptr) != ACL_ERROR_INTERNAL_ERROR) return 2;
    failureMode = 2;
    if (aclfftRfft1DR2CFft2(&x, &y, 1024u, 1, 1, nullptr) != ACL_ERROR_INTERNAL_ERROR) return 3;
    failureMode = 3;
    if (aclfftRfft1DR2CFft2(&x, &y, 1024u, 1, 1, nullptr) != ACL_ERROR_INTERNAL_ERROR) return 4;
    return 0;
}
"""


def test_r2c_fft2_has_three_stage_boundary():
    """The extern C wrapper keeps bad_alloc / std::exception / catch(...) stages."""
    text = SOURCE.read_text(encoding="utf-8")
    entry = text[text.index('extern "C" aclError aclfftRfft1DR2CFft2'):]
    assert "#include <exception>" in text
    assert "#include <new>" in text
    assert "catch (const std::bad_alloc&" in entry
    assert "catch (const std::exception&" in entry
    assert "catch (...)" in entry
    assert entry.count("return ACL_ERROR_INTERNAL_ERROR;") == 3


def test_r2c_fft2_catches_non_std_exception(tmp_path):
    """A non-std exception escaping the inner call must return a code, not terminate."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c fft2 entry guard compile test")
    text = SOURCE.read_text(encoding="utf-8")
    entry = text[text.index('extern "C" aclError aclfftRfft1DR2CFft2'):]
    tu = tmp_path / "fft2_entry.cpp"
    tu.write_text(STUBS + entry + DRIVER, encoding="utf-8")
    executable = tmp_path / "fft2_entry"
    subprocess.run(
        [compiler, "-std=c++17", str(tu), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True)
