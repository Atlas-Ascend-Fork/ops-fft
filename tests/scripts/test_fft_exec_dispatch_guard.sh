# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住公共 Exec 分发层 lib/fft_exec_api.cpp 的守卫链与 rank 路由：
# aclfftExecC2C/R2C/C2R 依次校验 plan 初始化态（#191/#270）、idata/odata 空指针、
# plan 类型匹配，C2C 另有 direction 域校验（#134），随后按 rank 1/2 路由到算子层
# weak 入口、其余返回 NOT_IMPLEMENTED；双精度 Z2Z/D2Z/Z2D 为文档承诺的占位
# （implementation.md 状态表）。该文件是用户直调公共 API 中最后一个无宿主钉的生产面
# （test_exec_1d_* 编译的是算子层 <op>_exec_api.cpp）。这里编译真实 lib 源文件，
# 六个 weak 算子入口以「可计数 + 互异哨兵返回码」强符号桩替换，逐一断言守卫错误码、
# 路由哨兵、调用计数、NOT_IMPLEMENTED 回落与双精度占位契约。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/lib/fft_exec_api.cpp"

grep -q 'direction == ACLFFT_FORWARD || direction == ACLFFT_BACKWARD' "$source_file"

if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft_exec_dispatch_guard: SKIP (g++ required)"
    exit 0
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

mkdir -p "$tmp_dir/stubs/acl"

cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
EOF

cat > "$tmp_dir/op_stubs.cpp" <<'EOF'
#include "cann_ops_fft.h"

extern "C" {
int g_c2c_1d = 0, g_c2c_2d = 0, g_r2c_1d = 0, g_r2c_2d = 0, g_c2r_1d = 0, g_c2r_2d = 0;

aclfftResult aclfftExecC2C_1D(aclfftHandle, aclfftComplex*, aclfftComplex*, int) {
    ++g_c2c_1d;
    return static_cast<aclfftResult>(777001);
}
aclfftResult aclfftExecC2C_2D(aclfftHandle, aclfftComplex*, aclfftComplex*, int) {
    ++g_c2c_2d;
    return static_cast<aclfftResult>(777002);
}
aclfftResult aclfftExecR2C_1D(aclfftHandle, aclfftReal*, aclfftComplex*) {
    ++g_r2c_1d;
    return static_cast<aclfftResult>(777003);
}
aclfftResult aclfftExecR2C_2D(aclfftHandle, aclfftReal*, aclfftComplex*) {
    ++g_r2c_2d;
    return static_cast<aclfftResult>(777004);
}
aclfftResult aclfftExecC2R_1D(aclfftHandle, aclfftComplex*, aclfftReal*) {
    ++g_c2r_1d;
    return static_cast<aclfftResult>(777005);
}
aclfftResult aclfftExecC2R_2D(aclfftHandle, aclfftComplex*, aclfftReal*) {
    ++g_c2r_2d;
    return static_cast<aclfftResult>(777006);
}
}
EOF

cat > "$tmp_dir/driver.cpp" <<'EOF'
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"

extern "C" {
extern int g_c2c_1d;
extern int g_c2c_2d;
extern int g_r2c_1d;
extern int g_r2c_2d;
extern int g_c2r_1d;
extern int g_c2r_2d;
}

static aclfftHandle_t MakePlan(aclfftType type, int rank, bool initialized)
{
    aclfftHandle_t plan;
    plan.is_initialized = initialized;
    plan.rank = rank;
    plan.lengths[0] = 32;
    plan.lengths[1] = 32;
    plan.batch = 1;
    plan.type = type;
    plan.stream = nullptr;
    return plan;
}

int main()
{
    aclfftComplex cdata[4] = {};
    aclfftReal rdata[4] = {};
    aclfftDoubleComplex zdata[4] = {};
    aclfftDoubleReal ddata[4] = {};

    aclfftHandle_t c2c = MakePlan(ACLFFT_C2C, 1, true);
    if (aclfftExecC2C(&c2c, cdata, cdata, ACLFFT_FORWARD) != static_cast<aclfftResult>(777001)
        || g_c2c_1d != 1 || g_c2c_2d != 0) {
        return 1;
    }
    c2c.rank = 2;
    if (aclfftExecC2C(&c2c, cdata, cdata, ACLFFT_BACKWARD) != static_cast<aclfftResult>(777002)
        || g_c2c_2d != 1) {
        return 2;
    }
    c2c.rank = 3;
    if (aclfftExecC2C(&c2c, cdata, cdata, ACLFFT_FORWARD) != ACLFFT_NOT_IMPLEMENTED) {
        return 3;
    }

    aclfftHandle_t uninit = MakePlan(ACLFFT_C2C, 1, false);
    if (aclfftExecC2C(&uninit, cdata, cdata, ACLFFT_FORWARD) != ACLFFT_INVALID_PLAN) {
        return 4;
    }
    aclfftHandle_t c2c_ok = MakePlan(ACLFFT_C2C, 1, true);
    if (aclfftExecC2C(&c2c_ok, nullptr, cdata, ACLFFT_FORWARD) != ACLFFT_INVALID_VALUE) {
        return 5;
    }
    aclfftHandle_t wrong_type = MakePlan(ACLFFT_R2C, 1, true);
    if (aclfftExecC2C(&wrong_type, cdata, cdata, ACLFFT_FORWARD) != ACLFFT_INVALID_TYPE) {
        return 6;
    }
    if (aclfftExecC2C(&c2c_ok, cdata, cdata, 0) != ACLFFT_INVALID_VALUE) {
        return 7;
    }

    aclfftHandle_t r2c = MakePlan(ACLFFT_R2C, 1, true);
    if (aclfftExecR2C(&r2c, rdata, cdata) != static_cast<aclfftResult>(777003) || g_r2c_1d != 1) {
        return 8;
    }
    aclfftHandle_t r2c_wrong = MakePlan(ACLFFT_C2C, 1, true);
    if (aclfftExecR2C(&r2c_wrong, rdata, cdata) != ACLFFT_INVALID_TYPE) {
        return 9;
    }
    if (aclfftExecR2C(&r2c, rdata, nullptr) != ACLFFT_INVALID_VALUE) {
        return 10;
    }

    aclfftHandle_t c2r = MakePlan(ACLFFT_C2R, 2, true);
    if (aclfftExecC2R(&c2r, cdata, rdata) != static_cast<aclfftResult>(777006) || g_c2r_2d != 1) {
        return 11;
    }
    aclfftHandle_t c2r_uninit = MakePlan(ACLFFT_C2R, 1, false);
    if (aclfftExecC2R(&c2r_uninit, cdata, rdata) != ACLFFT_INVALID_PLAN) {
        return 12;
    }

    if (aclfftExecZ2Z(nullptr, zdata, zdata, ACLFFT_FORWARD) != ACLFFT_NOT_IMPLEMENTED
        || aclfftExecD2Z(nullptr, ddata, zdata) != ACLFFT_NOT_IMPLEMENTED
        || aclfftExecZ2D(nullptr, zdata, ddata) != ACLFFT_NOT_IMPLEMENTED) {
        return 13;
    }
    return 0;
}
EOF

g++ -std=c++17 -O2 \
    -I"$tmp_dir/stubs" \
    -I"$repo_root/include" \
    -I"$repo_root/lib" \
    "$source_file" "$tmp_dir/op_stubs.cpp" "$tmp_dir/driver.cpp" \
    -o "$tmp_dir/fft_exec_dispatch_guard"

rc=0
"$tmp_dir/fft_exec_dispatch_guard" || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: C2C rank1 did not route to aclfftExecC2C_1D sentinel" >&2; exit 1 ;;
    2) echo "FAIL: C2C rank2 did not route to aclfftExecC2C_2D sentinel" >&2; exit 1 ;;
    3) echo "FAIL: C2C rank3 did not fall back to ACLFFT_NOT_IMPLEMENTED" >&2; exit 1 ;;
    4) echo "FAIL: uninitialized plan not rejected with ACLFFT_INVALID_PLAN" >&2; exit 1 ;;
    5) echo "FAIL: null idata not rejected with ACLFFT_INVALID_VALUE" >&2; exit 1 ;;
    6) echo "FAIL: type-mismatched plan not rejected with ACLFFT_INVALID_TYPE" >&2; exit 1 ;;
    7) echo "FAIL: invalid direction not rejected (issue #134 domain guard)" >&2; exit 1 ;;
    8) echo "FAIL: R2C rank1 did not route to aclfftExecR2C_1D sentinel" >&2; exit 1 ;;
    9) echo "FAIL: R2C type mismatch not rejected with ACLFFT_INVALID_TYPE" >&2; exit 1 ;;
    10) echo "FAIL: R2C null odata not rejected with ACLFFT_INVALID_VALUE" >&2; exit 1 ;;
    11) echo "FAIL: C2R rank2 did not route to aclfftExecC2R_2D sentinel" >&2; exit 1 ;;
    12) echo "FAIL: C2R uninitialized plan not rejected with ACLFFT_INVALID_PLAN" >&2; exit 1 ;;
    13) echo "FAIL: double-precision stub no longer returns ACLFFT_NOT_IMPLEMENTED" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac

echo "test_fft_exec_dispatch_guard: PASS"
