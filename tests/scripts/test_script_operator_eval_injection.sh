# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -eo pipefail
# 被测库在生产入口（install_common_parser.sh，无 set -u）以无 -u 环境运行，本回归保持一致。

# script_operator.inc 残留 eval 注入面回归（#454/#456 同族）：
# get_setenv_path_regex / get_setenv_filepath / remove_path_docker_root /
# get_shell_path_and_shell_path_real 原先以 eval "${outvar}=\"${派生值}\"" 做
# 动态名赋值，派生值（package/install_path/docker_root 等上游入参）含 $( )、
# 反引号等元字符时在安装/卸载期被当作命令执行。用标记文件断言"命令替换未被
# 执行"，并断言值按数据原样保留（含反斜杠正则字面量与首尾空白）。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(mktemp -d)
trap 'rm -rf -- "${root}"' EXIT

# shellcheck source=scripts/package/common/sh/script_operator.inc
. "${repo_root}/scripts/package/common/sh/script_operator.inc"

# get_shell_path_and_shell_path_real 依赖的外部函数桩：目录名按包名原样返回。
get_package_dirpath() {
    printf -v "${1}" "%s" "${2}"
}

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

# ---- get_setenv_filepath：install_path 派生值 ----
m1="${root}/pwned1"
in1='/tmp/ascend$(touch '"${m1}"')_suf'
get_setenv_filepath "out1" "${in1}" "bash"
[ ! -e "${m1}" ] || fail "get_setenv_filepath eval'd command substitution in install_path"
[ "${out1}" = "${in1}/bin/setenv.bash" ] || fail "value not preserved as data: ${out1}"

# 首尾空白按数据保留（eval 双侧引号赋值口径）
get_setenv_filepath "out1b" " /tmp/ lead trail " "bash"
[ "${out1b}" = " /tmp/ lead trail /bin/setenv.bash" ] || fail "leading/trailing space lost: '${out1b}'"

# ---- get_setenv_path_regex：package 派生值 + 正则反斜杠字面量 ----
m2="${root}/pwned2"
in2='pkg$(touch '"${m2}"')x'
get_setenv_path_regex "re2" "${in2}" "fish"
[ ! -e "${m2}" ] || fail "get_setenv_path_regex eval'd command substitution in package"
[ "${re2}" = '\/\(.\+\/\)\?'"${in2}"'\/bin\/setenv.fish' ] || fail "regex literal not preserved: ${re2}"

# ---- remove_path_docker_root：path 派生值，去掉 docker_root 长度个前导字符 ----
m3="${root}/pwned3"
p3='/data/xc$(touch '"${m3}"')/y'
d3='/data'
remove_path_docker_root "rp3" "${p3}" "${d3}"
[ ! -e "${m3}" ] || fail "remove_path_docker_root eval'd command substitution in path"
[ "${rp3}" = "${p3:${#d3}}" ] || fail "prefix strip mismatch: '${rp3}' != '${p3:${#d3}}'"

# ---- get_shell_path_and_shell_path_real：install_path/package 派生值，双值对 ----
m4="${root}/pwned4"
in4='/ascend$(touch '"${m4}"')'
get_shell_path_and_shell_path_real "pair4" "${in4}" "ops_fft" "prereq_check.bash" "/ascend"
[ ! -e "${m4}" ] || fail "get_shell_path_and_shell_path_real eval'd command substitution"
real4="${in4}/ops_fft/bin/prereq_check.bash"
short4="${real4:7}"
[ "${pair4}" = "${short4} ${real4}" ] || fail "pair mismatch: '${pair4}' != '${short4} ${real4}'"

# ---- E2E：add/del_prereq_check 生产消费链 ----
# 上面的单测只覆盖四条函数本身；pair 值还会进入 add/del_prereq_check 的拆分消费。
# 若消费端仍经 __index_list（common_func_v2.inc，内部 eval "${2}=\"${list_item}\""）
# 拆对，本函数保留下来的 $( ) 会在拆分处被二次展开执行——注入只是换了执行点。
# 故引入真实 v2 库做端到端标记文件断言（文件系统允许目录名含 $ ( ) 字符）。
# change_own 自身的 eval 执行点以边界桩隔离，原因见下方桩注释。
# shellcheck source=scripts/package/common/sh/common_func_v2.inc
. "${repo_root}/scripts/package/common/sh/common_func_v2.inc"
# 生产版 get_package_dirpath 依赖 USE_SHARE_INFO/is_package_under_tools，沿用单测段桩
get_package_dirpath() {
    printf -v "${1}" "%s" "${2}"
}

# 边界桩：change_own 本体的 eval chown 拼串（common_func_v2.inc:156）是同族残留执行点，
# 但该文件属超大头文件（1728 行），云端 CodeCheck「超大头文件」规则（level 2）拦截对
# 它的任何改动，本 PR 无法一并修复（详见 PR 说明）。此处将其隔离为桩：记录传入的路径，
# 断言元字符路径按数据抵达边界，本文件上游执行点不对其展开。
CHANGE_OWN_RECORD=""
change_own() {
    CHANGE_OWN_RECORD="${CHANGE_OWN_RECORD}${1}"$'\n'
    return 0
}

INSTALL_FOR_ALL="n"
e_user="$(id -un)"
e_group="$(id -gn)"

# add 链：install_path 含 $(id>marker) 字面目录（无空格载荷，避免 for 分词碎片
# 干扰诊断），prereq_check 公共文件已存在（走替换分支）
m5="${root}/pwned5_add"
printf -v e_inst '%s/ascend%s_suf' "${root}" '$(id>'"${m5}"')'
mkdir -p "${e_inst}/ops_fft/bin" "${e_inst}/bin"
for e_type in bash csh fish; do
    printf '%s\n' "${e_inst}/ops_fft/bin/prereq_check.${e_type}" > "${e_inst}/ops_fft/bin/prereq_check.${e_type}"
    printf 'other_tool_line\n' > "${e_inst}/bin/prereq_check.${e_type}"
done
add_prereq_check "${e_inst}" "ops_fft" "${e_user}" "${e_group}" "" || fail "add_prereq_check rc≠0"
[ ! -e "${m5}" ] || fail "add_prereq_check 消费链 eval'd command substitution (__index_list 残留路径)"
for e_type in bash csh fish; do
    grep -qF "other_tool_line" "${e_inst}/bin/prereq_check.${e_type}" || fail "add 链丢失既有条目 (${e_type})"
    grep -qF "${e_inst}/ops_fft/bin/prereq_check.${e_type}" "${e_inst}/bin/prereq_check.${e_type}" ||
        fail "add 链未按数据写入元字符路径 (${e_type})"
    grep -qF "${e_inst}/bin/prereq_check.${e_type}" <<< "${CHANGE_OWN_RECORD}" ||
        fail "add 链未将元字符路径按数据传给 change_own 边界 (${e_type})"
done

# del 链：公共文件含按数据写入的元字符条目行 + 无关行（无关行不含 prereq_check 关键字）
m6="${root}/pwned6_del"
printf -v d_inst '%s/dsc%s_dir' "${root}" '$(id>'"${m6}"')'
mkdir -p "${d_inst}/ops_fft/bin" "${d_inst}/bin"
for e_type in bash csh fish; do
    # 无关行自带 prereq_check 关键字，del 的条目计数不会波及它（计数删除族另有议题）
    printf 'keep_prereq_check.%s_unrelated\n%s\n' "${e_type}" \
        "${d_inst}/ops_fft/bin/prereq_check.${e_type}" > "${d_inst}/bin/prereq_check.${e_type}"
done
del_prereq_check "${d_inst}" "ops_fft" "" || fail "del_prereq_check rc≠0"
[ ! -e "${m6}" ] || fail "del_prereq_check 消费链 eval'd command substitution (__index_list 残留路径)"
for e_type in bash csh fish; do
    grep -qF "keep_prereq_check.${e_type}_unrelated" "${d_inst}/bin/prereq_check.${e_type}" ||
        fail "del 链丢失无关条目 (${e_type})"
    if grep -qF "ops_fft/bin/prereq_check.${e_type}" "${d_inst}/bin/prereq_check.${e_type}"; then
        fail "del 链未删除目标条目 (${e_type})"
    fi
done

echo "test_script_operator_eval_injection: PASS"
