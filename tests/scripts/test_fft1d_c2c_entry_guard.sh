# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftExecC2C_1D（arch32，Ascend910B 主 C2C 通道，issue #664 同族口径）：校验链
# （#50/#191/#134/#665）、DispatchC2CHorizontal 的 vector 分配与异常注入路径在全仓
# tests/ 零行为断言。编译真实入口文件（acl/设备依赖打桩），断言入口形态、异常屏障与
# 校验/分发路由不回退。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft1_d/arch32/fft1_d_exec_api.cpp"

grep -q 'static aclfftResult AclfftExecC2C1DInner' "$source_file" \
    || { echo "FAIL: AclfftExecC2C1DInner split missing in ${source_file}" >&2; exit 1; }
grep -qF 'AclfftExecGuardExceptions(' "$source_file" \
    || { echo "FAIL: AclfftExecGuardExceptions wrapper missing in ${source_file}" >&2; exit 1; }
grep -q 'aclfftResult aclfftExecC2C_1D(aclfftHandle plan,' "$source_file" \
    || { echo "FAIL: aclfftExecC2C_1D entry signature changed in ${source_file}" >&2; exit 1; }

if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft1d_c2c_entry_guard: SKIP (g++ required)"
    exit 0
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform"
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
EOF
cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
enum class SocVersion {
    ASCEND910, ASCEND910B, ASCEND950, ASCEND310P, ASCEND310B, ASCEND910_93,
};
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
};
}
EOF
cat > "$tmp_dir/device_stub.cpp" <<'EOF'
#include <cstdint>
#include <new>
#include <stdexcept>
#include "acl/acl.h"

int failureMode = 0;
struct CustomNonStdError {};
int g_dft = 0;
int g_fb = 0;
int g_stride = 0;
uint32_t g_n = 0;
uint32_t g_batch = 0;
int g_fwd = -9;

static void MaybeThrow()
{
    if (failureMode == 1) {
        throw std::bad_alloc();
    }
    if (failureMode == 2) {
        throw std::runtime_error("injected");
    }
    if (failureMode == 3) {
        throw CustomNonStdError{};
    }
}

extern "C" aclError aclfftFft1DDft(float*, float*, uint32_t n, int32_t, uint32_t b, int f, void*) {
    MaybeThrow();
    ++g_dft; g_n = n; g_batch = b; g_fwd = f;
    return ACL_SUCCESS;
}
extern "C" aclError aclfftFft1DB(float*, float*, uint32_t, int32_t, uint32_t, int, void*) {
    MaybeThrow();
    ++g_fb;
    return ACL_SUCCESS;
}
extern "C" aclError aclfftFft1DN(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
extern "C" aclError aclfftFft1DMix(float*, float*, uint32_t, int32_t, uint32_t, int, void*) { return ACL_SUCCESS; }
extern "C" aclError aclfftFft1DStride(float*, float*, uint32_t, int32_t, uint32_t, uint32_t, int, void*) {
    MaybeThrow();
    ++g_stride;
    return ACL_SUCCESS;
}
EOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"

extern int failureMode;
extern int g_dft, g_fb, g_stride;
extern uint32_t g_n, g_batch;
extern int g_fwd;

extern "C" aclfftResult aclfftExecC2C_1D(aclfftHandle plan, aclfftComplex* idata,
                                         aclfftComplex* odata, int direction);

#define CHK(cond, code) do { if (!(cond)) { return code; } } while (0)

static aclfftHandle_t MakePlan(uint32_t n, uint32_t batch, int32_t stride0)
{
    aclfftHandle_t plan;
    plan.is_initialized = true;
    plan.rank = 1;
    plan.lengths[0] = n;
    plan.batch = batch;
    plan.stride[0] = stride0;
    plan.type = ACLFFT_C2C;
    plan.stream = nullptr;
    plan.normMode = 0;
    return plan;
}

int main()
{
    aclfftComplex idata[8] = {};
    aclfftComplex odata[8] = {};
    aclfftHandle_t p = MakePlan(512, 8, 1);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_SUCCESS
        && g_dft == 1 && g_n == 512 && g_batch == 8 && g_fwd == 1, 1);
    p = MakePlan(2048, 8, 1);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_SUCCESS && g_fb == 1, 2);
    p = MakePlan(512, 8, 2);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_SUCCESS && g_stride == 1, 3);
    p = MakePlan(512, 8, 1);
    failureMode = 1;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 4);
    failureMode = 2;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 5);
    failureMode = 3;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 6);
    failureMode = 0;
    p = MakePlan(512, 8, 1);
    p.is_initialized = false;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_PLAN, 7);
    CHK(aclfftExecC2C_1D(nullptr, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 8);
    p = MakePlan(512, 8, 1);
    p.rank = 2;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 9);
    p = MakePlan(512, 8, 1);
    p.type = ACLFFT_R2C;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_TYPE, 10);
    p = MakePlan(0, 8, 1);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 11);
    p = MakePlan(512, 8, 1);
    CHK(aclfftExecC2C_1D(&p, idata, odata, 0) == ACLFFT_INVALID_VALUE, 12);
    p = MakePlan(32, 8, 2);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_NOT_IMPLEMENTED, 13);
    return 0;
}
EOF

g++ -std=c++17 \
    -I"$tmp_dir/stubs" \
    -I"$repo_root/include" \
    -I"$repo_root/lib" \
    -I"$repo_root/src/common/host" \
    -I"$repo_root/src/fft1_d" \
    "$source_file" "$tmp_dir/device_stub.cpp" "$tmp_dir/driver.cpp" \
    -o "$tmp_dir/entry_guard"

rc=0
"$tmp_dir/entry_guard" || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: normal C2C path (Dft routing, n/batch/forward) regressed" >&2; exit 1 ;;
    2) echo "FAIL: FftB config-table routing regressed" >&2; exit 1 ;;
    3) echo "FAIL: vertical stride path regressed" >&2; exit 1 ;;
    4) echo "FAIL: bad_alloc escaped the entry barrier" >&2; exit 1 ;;
    5) echo "FAIL: std::exception escaped the entry barrier" >&2; exit 1 ;;
    6) echo "FAIL: non-std exception escaped the entry barrier" >&2; exit 1 ;;
    7) echo "FAIL: uninitialized plan not rejected (ACLFFT_INVALID_PLAN)" >&2; exit 1 ;;
    8) echo "FAIL: null plan not rejected (ACLFFT_INVALID_VALUE)" >&2; exit 1 ;;
    9) echo "FAIL: rank!=1 plan not rejected" >&2; exit 1 ;;
    10) echo "FAIL: wrong plan type not rejected (ACLFFT_INVALID_TYPE)" >&2; exit 1 ;;
    11) echo "FAIL: zero length not rejected" >&2; exit 1 ;;
    12) echo "FAIL: invalid direction not rejected" >&2; exit 1 ;;
    13) echo "FAIL: vertical size guard (#72) regressed" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc} (exception terminated the process?)" >&2; exit 1 ;;
esac

echo "test_fft1d_c2c_entry_guard: PASS"
