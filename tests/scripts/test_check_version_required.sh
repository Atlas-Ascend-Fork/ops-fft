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

echo "test_check_version_required: PASS"
