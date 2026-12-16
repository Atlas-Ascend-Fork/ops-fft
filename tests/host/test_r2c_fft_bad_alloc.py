# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host regression for aclfftRfft1DR2CFft extern C exception boundary."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft" / "rfft1_d_r2c_fft.cpp"

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void**) { return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {
    return ACL_SUCCESS;
}
inline aclError aclrtFree(void*) { return ACL_SUCCESS; }
"""

PLATFORM_STUB = r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    unsigned GetCoreNumAic() { return 2; }
};
}
"""

CORE_STUB = r"""#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
constexpr double K_PI = 3.14159265358979323846;
constexpr int64_t BIAS_SIZE = 1024;
constexpr int64_t BIASC_SIZE = 2048;
#define CHECK_ACL(call) do { aclError e = (call); if (e) return e; } while (0)
struct AclrtFreeDeleter { void operator()(void*) const {} };
"""

TILING_STUB = r"""#pragma once
namespace OpsFft { struct FftAllMixTilingData {}; }
"""

MIX_COMMON_STUB = r"""#pragma once
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "fft_all_mix_tiling_data.h"
inline int g_throw_mode = 0;
namespace FftMixHostCommon {
struct DevPtr { void* get() const { return nullptr; } };
struct MixFftDevBuffers { DevPtr in, inIdx, a, b, outIdx, dft, tw, radix, out, ws, til; };
inline uint32_t ResolveMixCoreNum(unsigned c, uint32_t) { return c ? c : 1; }
inline aclError BuildMixFftHostData(
    int64_t, int64_t, int64_t, bool, const char*,
    std::vector<int64_t>&, std::vector<float>&, std::vector<float>&,
    std::vector<int32_t>&, int64_t&, int64_t&, int64_t&, int64_t&,
    int64_t&, int64_t&) {
    if (g_throw_mode == 1) throw std::bad_alloc();
    if (g_throw_mode == 2) throw std::runtime_error("injected host error");
    return ACL_SUCCESS;
}
inline void FillMixFftTiling(OpsFft::FftAllMixTilingData&, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int64_t,
                             int64_t, int64_t) {}
inline aclError AllocMixFftDevBuffers(MixFftDevBuffers&, size_t, size_t, size_t,
                                      size_t, size_t, size_t, size_t, size_t,
                                      size_t, int64_t) {
    return ACL_SUCCESS;
}
inline aclError CopyMixFftHostToDevice(MixFftDevBuffers&, const float*, size_t,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int32_t>&,
                                       const std::vector<uint32_t>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<uint32_t>&,
                                       const OpsFft::FftAllMixTilingData&,
                                       bool) {
    return ACL_SUCCESS;
}
}
"""

KERNEL_STUB = r"""#pragma once
#include <cstdint>
#include <vector>
inline int32_t InitAiVSplitWay(int64_t, const std::vector<int64_t>&) {
    return 1;
}
"""

DRIVER = r"""#include <cassert>
#include <cstring>
#include "rfft1_d_r2c_tu.cpp"

int main(int argc, char** argv) {
    float x[8] = {0};
    float y[10] = {0};
    const char* mode = argc > 1 ? argv[1] : "";
    if (std::strcmp(mode, "bad_alloc") == 0) {
        g_throw_mode = 1;
        assert(aclfftRfft1DR2CFft(x, y, 8, 0, 1, 1, nullptr)
               == ACL_ERROR_INTERNAL_ERROR);
    } else if (std::strcmp(mode, "std_exception") == 0) {
        g_throw_mode = 2;
        assert(aclfftRfft1DR2CFft(x, y, 8, 0, 1, 1, nullptr)
               == ACL_ERROR_INTERNAL_ERROR);
    } else {
        g_throw_mode = 0;
        assert(aclfftRfft1DR2CFft(x, y, 8, 0, 1, 1, nullptr) == ACL_SUCCESS);
    }
    return 0;
}
"""


def _prepare_host_tu(src_text):
    """Replace Ascend triple-chevron kernel launch helper with host no-op."""
    cleaned = src_text.replace('#include "../../rfft1_d.h"', "")
    return re.sub(
        r"static aclError LaunchR2CFftKernel\(.*?\n\}\n",
        (
            "static aclError LaunchR2CFftKernel(int64_t, "
            "std::vector<int64_t>&, int64_t, uint32_t, void*, "
            "const FftMixHostCommon::MixFftDevBuffers&) { return ACL_SUCCESS; }\n"
        ),
        cleaned,
        count=1,
        flags=re.DOTALL,
    )


def test_r2c_fft_has_exception_boundary():
    """Verify aclfftRfft1DR2CFft guards extern C with std::bad_alloc catch."""
    text = SOURCE.read_text(encoding="utf-8")
    assert "#include <exception>" in text
    assert "#include <new>" in text
    assert "AclfftRfft1DR2CFftInner" in text
    assert "catch (const std::bad_alloc&" in text
    assert "catch (const std::exception&" in text
    assert "return ACL_ERROR_INTERNAL_ERROR;" in text


def test_r2c_fft_catches_exceptions_compiled(tmp_path):
    """Compile rfft1_d_r2c_fft.cpp with stubs and verify throw safety."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c bad_alloc compile test")
    inc = tmp_path / "stubs"
    (inc / "acl").mkdir(parents=True)
    (inc / "tiling" / "platform").mkdir(parents=True)
    (inc / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (inc / "tiling" / "platform" / "platform_ascendc.h").write_text(
        PLATFORM_STUB, encoding="utf-8"
    )
    (inc / "fft_common_core.h").write_text(CORE_STUB, encoding="utf-8")
    (inc / "fft_all_mix_tiling_data.h").write_text(
        TILING_STUB, encoding="utf-8"
    )
    (inc / "fft_mix_host_common.h").write_text(
        MIX_COMMON_STUB, encoding="utf-8"
    )
    (inc / "rfft1_d_r2c_fft_kernel.h").write_text(
        KERNEL_STUB, encoding="utf-8"
    )
    tu_path = inc / "rfft1_d_r2c_tu.cpp"
    tu_path.write_text(
        _prepare_host_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8"
    )
    exe = tmp_path / "check_r2c_bad_alloc"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-x",
        "c++",
        "-",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    for mode in ("ok", "bad_alloc", "std_exception"):
        subprocess.run([str(exe), mode], check=True)
