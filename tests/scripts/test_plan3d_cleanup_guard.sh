#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftPlan3d（lib/fft_plan_api.cpp）的失败清理不变量：MakePlan3d 失败时
# 必须 aclfftDestroy(*plan) 并置 *plan=nullptr，否则每次失败的 3D 建 plan 都泄漏
# 一个堆对象且调用方拿到悬空句柄。该校验链（#50 空指针/尺寸/类型）与清理路径在
# 全仓 tests/ 零覆盖（aclfftPlan3d/aclfftMakePlan3d 无任何测试引用）；3D 执行当前
# 为 NOT_IMPLEMENTED 桩，清理分支是确定性可达路径，正适合做回归钉。
# 对照：aclfftPlan1d/2d 的同类清理已有 host 测试覆盖，唯 3D 分支缺钉。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
api_file="${repo_root}/lib/fft_plan_api.cpp"
init_file="${repo_root}/lib/fft_plan_init_api.cpp"

plan3d_body=$(sed -n '/aclfftResult aclfftPlan3d(aclfftHandle\* plan,/,/^}/p' "$api_file")
[ -n "$plan3d_body" ] || { echo "FAIL: aclfftPlan3d entry not found in ${api_file}" >&2; exit 1; }
grep -qF 'aclfftMakePlan3d(*plan, nx, ny, nz, type, nullptr)' <<<"$plan3d_body" \
    || { echo "FAIL: aclfftPlan3d no longer forwards to aclfftMakePlan3d in ${api_file}" >&2; exit 1; }
grep -qF 'aclfftDestroy(*plan);' <<<"$plan3d_body" \
    || { echo "FAIL: aclfftPlan3d failure cleanup (aclfftDestroy) missing in ${api_file}" >&2; exit 1; }
grep -qF '*plan = nullptr;' <<<"$plan3d_body" \
    || { echo "FAIL: aclfftPlan3d leaves dangling handle (no *plan = nullptr) in ${api_file}" >&2; exit 1; }

if ! command -v g++ >/dev/null 2>&1; then
    echo "test_plan3d_cleanup_guard: SKIP (g++ required)"
    exit 0
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/acl"
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
EOF

cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstddef>
#include "cann_ops_fft.h"

extern "C" {
aclfftResult aclfftPlan3d(aclfftHandle* plan, int nx, int ny, int nz, aclfftType type);
}

#define CHK(cond, code) do { if (!(cond)) { return code; } } while (0)

int main()
{
    aclfftHandle plan = nullptr;
    aclfftHandle* pp = &plan;
    CHK(aclfftPlan3d(nullptr, 8, 8, 8, ACLFFT_C2C) == ACLFFT_INVALID_VALUE, 1);
    plan = nullptr;
    CHK(aclfftPlan3d(pp, 0, 8, 8, ACLFFT_C2C) == ACLFFT_INVALID_SIZE, 2);
    CHK(aclfftPlan3d(pp, 8, 0, 8, ACLFFT_C2C) == ACLFFT_INVALID_SIZE, 3);
    CHK(aclfftPlan3d(pp, 8, 8, 0, ACLFFT_C2C) == ACLFFT_INVALID_SIZE, 4);
    CHK(aclfftPlan3d(pp, 8, 8, 8, static_cast<aclfftType>(99)) == ACLFFT_INVALID_TYPE, 5);
    CHK(plan == nullptr, 6);
    CHK(aclfftPlan3d(pp, 8, 8, 8, ACLFFT_C2C) == ACLFFT_NOT_IMPLEMENTED, 7);
    CHK(plan == nullptr, 8);
    return 0;
}
EOF

g++ -std=c++17 \
    -DACLFFT_EXPORTS \
    -I"$tmp_dir/stubs" \
    -I"$repo_root/include" \
    -I"$repo_root/lib" \
    "$api_file" "$repo_root/lib/fft_plan_destroy_api.cpp" "$init_file" "$tmp_dir/driver.cpp" \
    -o "$tmp_dir/plan3d_guard"

rc=0
"$tmp_dir/plan3d_guard" || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: null plan not rejected (ACLFFT_INVALID_VALUE)" >&2; exit 1 ;;
    2) echo "FAIL: non-positive nx not rejected (ACLFFT_INVALID_SIZE)" >&2; exit 1 ;;
    3) echo "FAIL: non-positive ny not rejected (ACLFFT_INVALID_SIZE)" >&2; exit 1 ;;
    4) echo "FAIL: non-positive nz not rejected (ACLFFT_INVALID_SIZE)" >&2; exit 1 ;;
    5) echo "FAIL: invalid type not rejected (ACLFFT_INVALID_TYPE)" >&2; exit 1 ;;
    6) echo "FAIL: plan handle written despite validation failure" >&2; exit 1 ;;
    7) echo "FAIL: 3D plan no longer reports ACLFFT_NOT_IMPLEMENTED" >&2; exit 1 ;;
    8) echo "FAIL: failed init left a dangling handle (plan not reset to nullptr: leak/use-after-free)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac

echo "test_plan3d_cleanup_guard: PASS"
