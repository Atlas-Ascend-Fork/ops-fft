# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Compile and exercise the real R2C FFT4 entry with host-only dependencies."""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/rfft1_d/arch32/r2c_fft4/rfft1_d_r2c_fft4.cpp"

STUBS = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>

using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;
#define CHECK_ACL(call) do { aclError status = (call); if (status != ACL_SUCCESS) return status; } while (0)
constexpr int TILE_LENGTH = 4096;
int failureMode = 0;
struct Rfft1DR2CFftTilingData {};
struct DevPtr { void* get() const { return nullptr; } };

namespace RfftHost {
aclError ValidateR2CPowerOfTwoEntry(const char*, uint32_t, uint32_t, int) { return ACL_SUCCESS; }
uint32_t GetCoreNum() { return 2; }
struct HostBuffers {
    DevPtr twiddle, gather, eye;
    aclError Allocate(size_t, size_t, size_t) {
        if (failureMode == 1) throw std::bad_alloc();
        return ACL_SUCCESS;
    }
};
struct BufferSizes { size_t input, output, work, twiddle, gather, tiling, eye; };
struct DeviceBuffers {
    DevPtr output;
    aclError Prepare(const BufferSizes&, float*, void*, void*, const void*, void*) {
        if (failureMode == 2) throw std::runtime_error("injected");
        return ACL_SUCCESS;
    }
};
template <int N>
void InitializeTiling(Rfft1DR2CFftTilingData&, int64_t, uint32_t, int, int, int, int) {}
}

bool GetFft4Factors(uint32_t, int& n1, int& n2, int& n3, int& n4) {
    n1 = n2 = n3 = n4 = 16;
    return true;
}
void GenerateTiling(int, int, int, int, int, int, uint8_t*, uint8_t*, uint8_t*) {}
aclError ExecuteFft4(RfftHost::DeviceBuffers&, uint32_t, void*, float*, size_t) { return ACL_SUCCESS; }
aclError aclrtMemset(void*, size_t, int, size_t) { return ACL_SUCCESS; }
"""

DRIVER = r"""
int main() {
    float x = 0.0F;
    float y = 0.0F;
    if (aclfftRfft1DR2CFft4(nullptr, &y, 1u << 22, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) return 1;
    if (aclfftRfft1DR2CFft4(&x, nullptr, 1u << 22, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) return 2;
    failureMode = 1;
    if (aclfftRfft1DR2CFft4(&x, &y, 1u << 22, 1, 1, nullptr) != ACL_ERROR_INTERNAL_ERROR) return 3;
    failureMode = 2;
    if (aclfftRfft1DR2CFft4(&x, &y, 1u << 22, 1, 1, nullptr) != ACL_ERROR_INTERNAL_ERROR) return 4;
    failureMode = 0;
    if (aclfftRfft1DR2CFft4(&x, &y, 1u << 22, 1, 1, nullptr) != ACL_SUCCESS) return 5;
    return 0;
}
"""


def test_r2c_fft4_null_and_exception_boundaries(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        return
    text = SOURCE.read_text(encoding="utf-8")
    entry = text[text.index("static aclError ValidateFft4Entry"):]
    tu = tmp_path / "fft4_entry.cpp"
    tu.write_text(STUBS + entry + DRIVER, encoding="utf-8")
    executable = tmp_path / "fft4_entry"
    subprocess.run(
        [compiler, "-std=c++17", str(tu), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True)
