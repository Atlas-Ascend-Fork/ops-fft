# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -eo pipefail

# 此前无测试覆盖的高危已修复缺陷回归测试（守护行为被回退时必须变红）：
# 1) cleanup.sh 的 rm -rf 守卫（issue #159）：守卫被回退时安装/卸载清理可能误删
#    用户目录；两处 cleanup.sh（common/sh 与 ops_fft/scripts）内容一致，均须验证。
#    根目录场景用 rm 桩验证"拒绝先于 rm 生效"，避免测试自身触发真实删除。
# 2) eval 二次展开类修复（issue #425/#454：__set_userpath 家目录查询；
#    issue #456：_get_required_package_info 文件派生值赋值）：若被回退为 eval
#    展开，元字符会作为命令执行；用标记文件断言"命令替换未被执行"。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(mktemp -d)
trap 'rm -rf -- "${root}"' EXIT

# ---- cleanup.sh rm -rf 守卫（#159）----
for cleanup_rel in scripts/package/common/sh/cleanup.sh scripts/package/ops_fft/scripts/cleanup.sh; do
    cleanup="${repo_root}/${cleanup_rel}"
    [ -f "${cleanup}" ] || { echo "FAIL: missing ${cleanup_rel}"; exit 1; }

    # 正常使用：脚本位于待删目录内，目标目录被删除
    victim="${root}/victim1"
    mkdir -p "${victim}/sub"
    touch "${victim}/sub/file"
    cp "${cleanup}" "${victim}/cleanup.sh"
    (cd "${victim}" && bash ./cleanup.sh)
    [ ! -d "${victim}" ] || { echo "FAIL: ${cleanup_rel} left target dir in normal use"; exit 1; }

    # 误用：脚本不在待删目录内时拒绝删除，数据原样保留
    victim2="${root}/victim2"
    outside="${root}/outside"
    mkdir -p "${victim2}" "${outside}"
    touch "${victim2}/keepme"
    cp "${cleanup}" "${outside}/cleanup.sh"
    if (cd "${victim2}" && bash "${outside}/cleanup.sh") >/dev/null 2>&1; then
        echo "FAIL: ${cleanup_rel} accepted a script outside the target dir"
        exit 1
    fi
    [ -f "${victim2}/keepme" ] || { echo "FAIL: ${cleanup_rel} deleted data on refusal path"; exit 1; }

    # 根目录：目标为 / 时必须拒绝（rm 桩零调用 = 拒绝先于 rm 生效）
    stub_dir="${root}/stub"
    mkdir -p "${stub_dir}"
    rm_log="${root}/rm.log"
    cat > "${stub_dir}/rm" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${RM_LOG}"
exit 1
STUB
    chmod +x "${stub_dir}/rm"
    cp "${cleanup}" "${stub_dir}/cleanup.sh"
    rc=0
    (cd / && env PATH="${stub_dir}:${PATH}" RM_LOG="${rm_log}" bash "${stub_dir}/cleanup.sh") >/dev/null 2>&1 || rc=$?
    [ "${rc}" -ne 0 ] || { echo "FAIL: ${cleanup_rel} accepted / as cleanup target"; exit 1; }
    [ ! -s "${rm_log}" ] || { echo "FAIL: ${cleanup_rel} reached rm with / before the guard"; cat "${rm_log}"; exit 1; }
done

# ---- eval 注入守卫（#425/#454/#456）----
# __set_userpath：用户名含命令替换时不得被执行，且回退路径按字面量赋值
marker_user="${root}/pwned_user"
bad_user="nosuchuser\$(touch ${marker_user})"
user_out=$(
    . "${repo_root}/scripts/package/common/sh/script_operator.inc"
    __set_userpath "${bad_user}" ""
    printf '%s' "${userpath}"
)
[ ! -e "${marker_user}" ] || { echo "FAIL: __set_userpath eval'd command substitution in username"; exit 1; }
[ "${user_out}" = "/home/${bad_user}" ] || { echo "FAIL: __set_userpath unexpected userpath=${user_out}"; exit 1; }

# _get_required_package_info：version.info 派生值含命令替换时按数据赋值
marker_req="${root}/pwned_req"
expected_req="1.0.0\$(touch ${marker_req})"
ver_dir="${root}/verinfo"
mkdir -p "${ver_dir}"
printf 'required_package_foo_version="%s"\n' "${expected_req}" > "${ver_dir}/version.info"
req_out=$(
    . "${repo_root}/scripts/package/common/sh/version_compatiable.inc"
    _get_required_package_info result "${ver_dir}/version.info" foo
    printf '%s' "${result}"
)
[ ! -e "${marker_req}" ] || { echo "FAIL: _get_required_package_info eval'd file-derived value"; exit 1; }
[ "${req_out}" = "${expected_req}" ] || { echo "FAIL: _get_required_package_info unexpected result=${req_out}"; exit 1; }

echo "test_highrisk_fix_guards: PASS"
