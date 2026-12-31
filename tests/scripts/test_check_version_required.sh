#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# check_version_required.awk 的 require_arr[1] 经 substr 剥离运算符后转为纯字符串，
# 导致 "10.0.0" 与 ">=8.0.0" 退化为字典序比较；这里断言两位数版本段的数值比较正确。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
awk_script="${repo_root}/scripts/package/common/sh/check_version_required.awk"

assert_compat() {
    local version="$1"
    local required="$2"
    local expected="$3"
    local actual
    actual=$(awk -f "${awk_script}" -v version="${version}" -v all_required="${required}" < /dev/null | tr -d '\r')
    if [ "${actual}" != "${expected}" ]; then
        echo "version=${version} required='${required}': expected ${expected}, got ${actual}" >&2
        exit 1
    fi
}

assert_compat "10.0.0" ">=8.0.0" "T"
assert_compat "8.0.0" ">=10.0.0" "F"
assert_compat "10.0.0" ">9.0.0" "T"
assert_compat "10.2.0" "<=10.10.0" "T"
assert_compat "10.10.0" "<=10.2.0" "F"
assert_compat "8.0.10" ">=8.0.0,<=8.0.10" "T"
assert_compat "8.0.1" ">8.0.0,<8.0.10" "T"
assert_compat "10.0.0" "10.0.0" "T"

# 四个算子 × 版本段数（短于/等于/长于需求）的组合契约。回归点：check_compatible_le
# 曾把"版本段数多于需求且需求段全等"误判为兼容——9.0.1 对 <=9.0 放行、多约束
# ">=8.0,<=9.0" 同样穿透，与 version_le/version_valid 区间上界口径相悖（GE 分支
# 同形但方向相反才成立）；GE/GT/LT 各分支复核无误，一并钉住防止后续改动回归。
assert_compat "9.0.1" "<=9.0" "F"
assert_compat "9.0.1" ">=8.0,<=9.0" "F"
assert_compat "8.5" "<=9.0" "T"
assert_compat "8.5" "<=9.0.1" "T"
assert_compat "8.5" "<8.5.1" "T"
assert_compat "8.5.1" "<8.5" "F"
assert_compat "8.5" "<8.5" "F"
assert_compat "8.5.1" ">=8.5" "T"
assert_compat "8.5" ">=8.5.1" "F"
assert_compat "8.5.1" ">8.5" "T"
assert_compat "8.5" ">8.5.1" "F"
assert_compat "8.5" ">8.5" "F"
assert_compat "9.0" ">=9.0.1,>=9.0" "F"
assert_compat "9.0" ">=9.0,>=9.0.1" "F"
assert_compat "9.0" ">=9.0.1,>=9.0,<10.0" "F"
assert_compat "9.0" ">=7,<8,>=9,<10" "T"

assert_compat "9.9007199254740992" "9.9007199254740993" "F"
assert_compat "9.9007199254740993" ">9.9007199254740992" "T"
assert_compat "9.0001" "9.1" "T"

assert_compat "9.5" $'>=8.5,\t<9.0' "F"
assert_compat "8.6" $'>=8.5,\t<9.0' "T"

assert_compat "9.0" ">=" "F"
assert_compat "9.0" ">=8.0,<=" "F"
assert_compat "9.0" ">=8.0,,<8.5" "F"
assert_compat "9.0" ">=8.0,<9.5" "T"

assert_compat "8.0" ">= 9.0" "F"
assert_compat "9.0" "<= 10.0" "T"
assert_compat "8.0" $'>\t8.0' "F"
assert_compat "8.5" ">= 8.0, < 9.0" "T"

# Match the ordering used by Version._segment_key in the XML parser.
assert_compat "8.0.RC1" ">=8.0.2" "F"
assert_compat "8.0.2" ">8.0.RC1" "T"
assert_compat "8.0.RC1" ">=8.0.RC1,<8.0.2" "T"
assert_compat "8.0.RC2" "<8.0.RC1" "F"

echo "test_check_version_required: PASS"
