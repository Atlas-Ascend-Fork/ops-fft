# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftExecC2C_2D 的宿主侧异常屏障（!692，issue #664 同族口径）：该入口是
# 六个 extern "C" exec 分发入口之一，宿主侧异常若穿透 extern "C" 边界会使调用方
# 进程 std::terminate。这里编译真实入口文件（acl/设备依赖打桩），注入
# bad_alloc / std::exception / 非 std 异常三类抛出，断言入口返回
# ACLFFT_INTERNAL_ERROR 而不是崩溃；同时静态断言入口保持「inner 拆分 +
# AclfftExecGuardExceptions 公共包装」形态，防止重构时悄悄脱壳。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft2_d/arch32/fft2_d_exec_api.cpp"

grep -q 'static aclfftResult AclfftExecC2C2DInner' "$source_file" \
    || { echo "FAIL: static AclfftExecC2C2DInner split missing in ${source_file}" >&2; exit 1; }
grep -qF 'AclfftExecGuardExceptions("aclfftExecC2C_2D"' "$source_file" \
    || { echo "FAIL: AclfftExecGuardExceptions wrapper for aclfftExecC2C_2D missing in ${source_file}" >&2; exit 1; }
grep -q 'aclfftResult aclfftExecC2C_2D(aclfftHandle plan,' "$source_file" \
    || { echo "FAIL: aclfftExecC2C_2D entry signature changed in ${source_file}" >&2; exit 1; }

if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft2d_c2c_entry_guard: SKIP (g++ required)"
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
    ASCEND910,
    ASCEND910B,
    ASCEND950,
    ASCEND310P,
    ASCEND310B,
    ASCEND910_93,
};
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND950; }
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

extern "C" aclError aclfftFft2DDd(float*, float*, uint32_t, uint32_t, uint32_t, int, void*) {
    if (failureMode == 1) {
        throw std::bad_alloc();
    }
    if (failureMode == 2) {
        throw std::runtime_error("injected");
    }
    if (failureMode == 3) {
        throw CustomNonStdError{};
    }
    return 0;
}
EOF

cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"

extern int failureMode;

extern "C" aclfftResult aclfftExecC2C_2D(aclfftHandle plan, aclfftComplex* idata,
                                         aclfftComplex* odata, int direction);

static aclfftHandle_t MakePlan()
{
    aclfftHandle_t plan;
    plan.is_initialized = true;
    plan.rank = 2;
    plan.lengths[0] = 32;
    plan.lengths[1] = 32;
    plan.batch = 1;
    plan.type = ACLFFT_C2C;
    plan.stream = nullptr;
    return plan;
}

int main()
{
    aclfftComplex idata[4] = {};
    aclfftComplex odata[4] = {};
    aclfftHandle_t plan = MakePlan();
    if (aclfftExecC2C_2D(&plan, idata, odata, ACLFFT_FORWARD) != ACLFFT_SUCCESS) {
        return 1;
    }
    failureMode = 1;
    if (aclfftExecC2C_2D(&plan, idata, odata, ACLFFT_FORWARD) != ACLFFT_INTERNAL_ERROR) {
        return 2;
    }
    failureMode = 2;
    if (aclfftExecC2C_2D(&plan, idata, odata, ACLFFT_FORWARD) != ACLFFT_INTERNAL_ERROR) {
        return 3;
    }
    failureMode = 3;
    if (aclfftExecC2C_2D(&plan, idata, odata, ACLFFT_FORWARD) != ACLFFT_INTERNAL_ERROR) {
        return 4;
    }
    failureMode = 0;
    if (aclfftExecC2C_2D(&plan, idata, odata, 0) != ACLFFT_INVALID_VALUE) {
        return 5;
    }
    return 0;
}
EOF

g++ -std=c++17 \
    -I"$tmp_dir/stubs" \
    -I"$repo_root/include" \
    -I"$repo_root/lib" \
    -I"$repo_root/src/common/host" \
    -I"$repo_root/src/fft2_d" \
    "$source_file" "$tmp_dir/device_stub.cpp" "$tmp_dir/driver.cpp" \
    -o "$tmp_dir/entry_guard"

rc=0
"$tmp_dir/entry_guard" || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: normal path did not return ACLFFT_SUCCESS" >&2; exit 1 ;;
    2) echo "FAIL: bad_alloc escaped the entry barrier" >&2; exit 1 ;;
    3) echo "FAIL: std::exception escaped the entry barrier" >&2; exit 1 ;;
    4) echo "FAIL: non-std exception escaped the entry barrier" >&2; exit 1 ;;
    5) echo "FAIL: direction validation regressed" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc} (exception terminated the process?)" >&2; exit 1 ;;
esac

echo "test_fft2d_c2c_entry_guard: PASS"
