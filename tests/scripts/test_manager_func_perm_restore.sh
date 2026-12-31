#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -eo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'chmod -R u+w "$tmp_dir" 2>/dev/null || true; rm -rf "$tmp_dir"' EXIT

# shellcheck disable=SC1090
source "${repo_root}/scripts/package/common/sh/common_func.inc"
# shellcheck disable=SC1090
source "${repo_root}/scripts/package/common/sh/common_func_v2.inc"
# shellcheck disable=SC1090
source "${repo_root}/scripts/package/latest_manager/scripts/manager_func.sh"

mode_of() { stat -c %a "$1"; }
fail() { echo "FAIL: $1" >&2; exit 1; }

setup_latest_bin() {
    local d="$1"
    mkdir -p "${d}/bin"
    chmod 550 "${d}/bin"
}

# 1. add_latest_common_script: add_setenv 失败时必须恢复 550
case1="${tmp_dir}/add_setenv_fail"
setup_latest_bin "${case1}"
add_setenv() { return 11; }
add_prereq_check() { return 0; }
rc=0
add_latest_common_script "${case1}" "ops_fft" "user" "grp" "" || rc=$?
[ "${rc}" -eq 11 ] || fail "add_setenv fail expected rc=11, got ${rc}"
[ "$(mode_of "${case1}/bin")" = "550" ] || fail "add_setenv fail left bin mode $(mode_of "${case1}/bin")"

# 2. add_latest_common_script: add_prereq_check 失败时必须恢复 550
case2="${tmp_dir}/add_prereq_fail"
setup_latest_bin "${case2}"
add_setenv() { return 0; }
add_prereq_check() { return 12; }
rc=0
add_latest_common_script "${case2}" "ops_fft" "user" "grp" "" || rc=$?
[ "${rc}" -eq 12 ] || fail "add_prereq_check fail expected rc=12, got ${rc}"
[ "$(mode_of "${case2}/bin")" = "550" ] || fail "add_prereq_check fail left bin mode $(mode_of "${case2}/bin")"

# 3. del_latest_common_script: del_setenv / del_prereq_check 失败时必须恢复 550，且不污染外层 mod
case3="${tmp_dir}/del_setenv_fail"
setup_latest_bin "${case3}"
del_setenv() { return 21; }
del_prereq_check() { return 0; }
mod="outer_sentinel"
rc=0
del_latest_common_script "${case3}" "ops_fft" "user" "" || rc=$?
[ "${rc}" -eq 21 ] || fail "del_setenv fail expected rc=21, got ${rc}"
[ "$(mode_of "${case3}/bin")" = "550" ] || fail "del_setenv fail left bin mode $(mode_of "${case3}/bin")"
[ "${mod}" = "outer_sentinel" ] || fail "del_latest_common_script leaked mod=${mod}"

case4="${tmp_dir}/del_prereq_fail"
setup_latest_bin "${case4}"
del_setenv() { return 0; }
del_prereq_check() { return 22; }
rc=0
del_latest_common_script "${case4}" "ops_fft" "user" "" || rc=$?
[ "${rc}" -eq 22 ] || fail "del_prereq_check fail expected rc=22, got ${rc}"
[ "$(mode_of "${case4}/bin")" = "550" ] || fail "del_prereq_check fail left bin mode $(mode_of "${case4}/bin")"

# 4. get_file_mod 失败时直接返回非零，不执行 chmod
case5="${tmp_dir}/missing_bin"
mkdir -p "${case5}"
rc=0
add_latest_common_script "${case5}" "ops_fft" "user" "grp" "" || rc=$?
[ "${rc}" -ne 0 ] || fail "missing bin should fail get_file_mod"

echo "test_manager_func_perm_restore: PASS"
