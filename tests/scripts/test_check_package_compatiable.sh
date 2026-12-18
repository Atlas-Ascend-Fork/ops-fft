#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

tr -d '\r' < "${repo_root}/scripts/package/common/sh/version_compatiable.inc" > "${tmp_dir}/version_compatiable.inc"
tr -d '\r' < "${repo_root}/scripts/package/common/sh/check_version_required.awk" > "${tmp_dir}/check_version_required.awk"
tr -d '\r' < "${repo_root}/scripts/package/latest_manager/scripts/manager_func.sh" > "${tmp_dir}/manager_func.sh"

source "${tmp_dir}/version_compatiable.inc"
eval "$(sed -n '/^check_package_compatiable()/,/^}/p' "${tmp_dir}/manager_func.sh")"

mkdir -p "${tmp_dir}/left_pkg" "${tmp_dir}/right_pkg"

get_package_version_info() {
    local outvar="$1"
    local install_path="$2"
    local version_dir="$3"
    local package="$4"
    eval "${outvar}=\"${install_path}/${package}/version.info\""
}

assert_compat_rc() {
    local expected_rc="$1"
    local expected_msg="$2"
    local output actual_rc

    set +e
    output=$(check_package_compatiable "${tmp_dir}" "1.0.0" "v1" "left_pkg" "1.0.0" "v1" "right_pkg" "${tmp_dir}" 2>&1)
    actual_rc=$?
    set -e

    if [ "${actual_rc}" -ne "${expected_rc}" ]; then
        echo "expected rc=${expected_rc}, got rc=${actual_rc}, output=${output}" >&2
        exit 1
    fi
    if [ -n "${expected_msg}" ] && [[ "${output}" != *"${expected_msg}"* ]]; then
        echo "expected output to contain '${expected_msg}', got '${output}'" >&2
        exit 1
    fi
}

# 1. 右侧要求不满足，左侧要求满足 -> 应返回 1
printf 'Version=1.0.0\nrequired_package_right_pkg_version=">=1.0.0"\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\nrequired_package_left_pkg_version=">=2.0.0"\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 1 "right_pkg required left_pkg version >=2.0.0, but left_pkg version is 1.0.0!"

# 2. 左侧要求不满足，右侧要求满足 -> 应返回 1
printf 'Version=1.0.0\nrequired_package_right_pkg_version=">=2.0.0"\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\nrequired_package_left_pkg_version=">=1.0.0"\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 1 "left_pkg required right_pkg version >=2.0.0, but right_pkg version is 1.0.0!"

# 3. 仅单侧有要求且不满足（另一侧为空）-> 应返回 1
printf 'Version=1.0.0\nrequired_package_right_pkg_version=">=2.0.0"\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 1 "left_pkg required right_pkg version >=2.0.0, but right_pkg version is 1.0.0!"

# 4. 仅单侧有要求且满足（另一侧为空）-> 应返回 0
printf 'Version=1.0.0\nrequired_package_right_pkg_version=">=1.0.0"\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 0 ""

# 5. 双向均满足 -> 应返回 0
printf 'Version=1.0.0\nrequired_package_right_pkg_version=">=1.0.0"\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\nrequired_package_left_pkg_version=">=1.0.0"\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 0 ""

# 6. 双向均无要求 -> 应返回 0
printf 'Version=1.0.0\n' > "${tmp_dir}/left_pkg/version.info"
printf 'Version=1.0.0\n' > "${tmp_dir}/right_pkg/version.info"
assert_compat_rc 0 ""

echo "test_check_package_compatiable: PASS"
