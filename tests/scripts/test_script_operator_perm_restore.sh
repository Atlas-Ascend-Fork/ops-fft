# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -eo pipefail
# 被测库在生产入口（install_common_parser.sh，无 set -u）以无 -u 环境运行，本回归保持一致。

# script_operator.inc prereq_check 权限回归：add/del_prereq_check 编辑
# bin/prereq_check.${shell} 前先 chmod u+w 临时放开写权限，编辑完成后收回。
# 原实现中 sed/重定向/change_mod 任一步失败即直接 return，文件停留在放宽后的
# 权限（550→750）或新建半成品（umask 默认 644），且后续正常安装不会回收——
# 被各 shell 启动时 source 的脚本长期处于可写状态。本回归用 PATH 桩注入
# sed/chmod 失败，断言失败路径回滚权限/清除新建物，且失败状态照常向上传递。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sh_dir="$repo_root/scripts/package/common/sh"

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

mkdir -p "$tmp_dir/shim_sed" "$tmp_dir/shim_chmod"
printf '#!/bin/sh\nexit 7\n' > "$tmp_dir/shim_sed/sed"
printf '#!/bin/sh\nexit 8\n' > "$tmp_dir/shim_chmod/chmod"
chmod +x "$tmp_dir/shim_sed/sed" "$tmp_dir/shim_chmod/chmod"

setup_tree() {
    local root="$1"
    mkdir -p "$root/bin" "$root/share/info/ops_fft/bin"
    echo "/old/ops_fft/bin/prereq_check.bash" > "$root/bin/prereq_check.bash"
    chmod 550 "$root/bin/prereq_check.bash"
    echo "/new/ops_fft/bin/prereq_check.bash" > "$root/share/info/ops_fft/bin/prereq_check.bash"
    chmod 550 "$root/share/info/ops_fft/bin/prereq_check.bash"
}

mode_of() { stat -c %a "$1"; }

# shellcheck disable=SC1090
. "$sh_dir/common_func_v2.inc"
# shellcheck disable=SC1090
. "$sh_dir/script_operator.inc"

USE_SHARE_INFO="y"
INSTALL_FOR_ALL=""
USERNAME=$(id -un)
USERGROUP=$(id -gn)
ENV_SHELL_TYPES="bash"

fail() { echo "FAIL: $1" >&2; exit 1; }

# 场景 1：成功路径对照——条目替换、权限收回 550
root="$tmp_dir/case_happy"
setup_tree "$root"
rc=0
add_prereq_check "$root" "ops_fft" "$USERNAME" "$USERGROUP" "" || rc=$?
[ "$rc" -eq 0 ] || fail "happy add_prereq_check rc=$rc"
got="$(mode_of "$root/bin/prereq_check.bash")"
[ "$got" = "550" ] || fail "happy mode leak: $got"
grep -q "^$root/share/info/ops_fft/bin/prereq_check.bash$" "$root/bin/prereq_check.bash" || fail "happy entry not added"
if grep -q "^/old/ops_fft/bin/prereq_check.bash$" "$root/bin/prereq_check.bash"; then
    fail "happy old entry not removed"
fi

# 场景 2：既有文件分支，sed 失败——权限必须回到原值 550，错误码照常传递
root="$tmp_dir/case_sed_fail"
setup_tree "$root"
saved_path="$PATH"
PATH="$tmp_dir/shim_sed:$saved_path"
rc=0
add_prereq_check "$root" "ops_fft" "$USERNAME" "$USERGROUP" "" || rc=$?
PATH="$saved_path"
[ "$rc" -ne 0 ] || fail "sed-fail add_prereq_check should fail"
got="$(mode_of "$root/bin/prereq_check.bash")"
[ "$got" = "550" ] || fail "sed-fail left mode $got"

# 场景 3：新建文件分支，change_mod 失败——不得留下 umask 默认权限的半成品
root="$tmp_dir/case_chmod_fail"
setup_tree "$root"
rm -f "$root/bin/prereq_check.bash"
saved_path="$PATH"
PATH="$tmp_dir/shim_chmod:$saved_path"
rc=0
add_prereq_check "$root" "ops_fft" "$USERNAME" "$USERGROUP" "" || rc=$?
PATH="$saved_path"
[ "$rc" -ne 0 ] || fail "chmod-fail add_prereq_check should fail"
if [ -e "$root/bin/prereq_check.bash" ]; then
    fail "chmod-fail left file mode $(mode_of "$root/bin/prereq_check.bash")"
fi

# 场景 4：删除路径，sed 失败——权限必须回到原值 550
root="$tmp_dir/case_del_sed_fail"
setup_tree "$root"
saved_path="$PATH"
PATH="$tmp_dir/shim_sed:$saved_path"
rc=0
del_prereq_check "$root" "ops_fft" "" || rc=$?
PATH="$saved_path"
[ "$rc" -ne 0 ] || fail "sed-fail del_prereq_check should fail"
got="$(mode_of "$root/bin/prereq_check.bash")"
[ "$got" = "550" ] || fail "sed-fail del left mode $got"

echo "test_script_operator_perm_restore: PASS"
