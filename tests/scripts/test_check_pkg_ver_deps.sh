# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# check_pkg_ver_deps 的回归：原实现按 awk -F'[_=]' 分字段、以 $2=="$req_pkg" 匹配
# required_package_<name>_version=<value> 行，但第 2 字段恒为字面量 "package"，
# 条件永不成立，函数恒输出 SUCC（版本错配永不被检出）。这里用真实 version.info
# 格式（Version= 行 + required_package_*_version="..." 行）断言 SUCC/FAIL 双向。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=/dev/null
. "${repo_root}/scripts/package/common/sh/common_func.inc"

sandbox=$(mktemp -d)
trap 'rm -rf -- "${sandbox}"' EXIT

dep_info="${sandbox}/dependent_version.info"
prov_info="${sandbox}/provider_version.info"

write_dep() {
    cat > "${dep_info}" <<EOF
Version=9.0.0
version_dir=cann
timestamp=20261217_120000
$1
EOF
}

write_prov() {
    printf 'Version=%s\nversion_dir=cann\n' "$1" > "${prov_info}"
}

assert_status() {
    local req_line="$1"
    local prov_ver="$2"
    local req_pkg="$3"
    local expected="$4"
    write_dep "${req_line}"
    write_prov "${prov_ver}"
    VerCheckStatus=""
    ver_check_status=""
    check_pkg_ver_deps "${dep_info}" "${req_pkg}" "${prov_info}" >/dev/null || true
    if [ "${ver_check_status}" != "${expected}" ] || [ "${VerCheckStatus}" != "${expected}" ]; then
        echo "req='${req_line}' provider='${prov_ver}' pkg='${req_pkg}':" >&2
        echo "expected ${expected}, got ${ver_check_status}/${VerCheckStatus}" >&2
        exit 1
    fi
}

# ">=" 需求：低版本必须 FAIL（原实现恒 SUCC），高版本 SUCC；预发布后缀按
# get_package_compat_version 口径归一（9.0.0-beta.2 -> 9.0.0）
assert_status 'required_package_runtime_version=">=8.5"' "8.0.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">=8.5"' "9.0.0-beta.2" "runtime" "SUCC"

# 需求操作数带预发布后缀/超 3 段时，与提供方同口径归一后再比较，兼容场景不得误判 FAIL
assert_status 'required_package_runtime_version=">=9.0.0-beta.2"' "9.0.0-beta.2" "runtime" "SUCC"
assert_status 'required_package_runtime_version=">=9.0.0-beta.2"' "9.0.1" "runtime" "SUCC"
assert_status 'required_package_runtime_version=">=9.0.0.1"' "9.0.0.1" "runtime" "SUCC"
assert_status 'required_package_runtime_version="<=9.0.0-beta.1"' "9.0.0" "runtime" "SUCC"
# 归一不改变真实不兼容方向的判定
assert_status 'required_package_runtime_version=">=9.1.0-beta.1"' "9.0.5" "runtime" "FAIL"

assert_status 'required_package_runtime_version="[9.0.0-beta.1,10.0.0]"' "9.0.0-beta.1" "runtime" "SUCC"
assert_status 'required_package_runtime_version="[8.0.0,9.0.0.1)"' "9.0.0.1" "runtime" "FAIL"
assert_status 'required_package_runtime_version="[9.0.0.1,10.0.0]"' "8.9.9" "runtime" "FAIL"

# 裸需求（无算子前缀）语义为"提供方 >= 需求"
assert_status 'required_package_opbase_version="9.0"' "8.0.0" "opbase" "FAIL"

# 包名含 "-"（ge-compiler 等真实包名）时前缀匹配不受字段切分影响
assert_status 'required_package_ge-compiler_version=">=8.5"' "8.0.0" "ge-compiler" "FAIL"

# 未声明需求的包：无可校验项，保持 SUCC
assert_status 'required_package_runtime_version=">=8.5"' "8.0.0" "atc" "SUCC"

# 空需求值视为无约束
assert_status 'required_package_runtime_version=""' "1.0.0" "runtime" "SUCC"

# 区间需求沿用 version_valid 语义
assert_status 'required_package_runtime_version="[8.0,9.0]"' "8.5.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version="[8.0,9.0]"' "9.5.0" "runtime" "FAIL"

# 上界与不含边界算子（<=、<、>）按语义校验，不再一律放行
assert_status 'required_package_runtime_version=">8.5"' "9.0.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version=">8.5"' "8.5" "runtime" "FAIL"
assert_status 'required_package_runtime_version="<=9.0"' "9.5.0" "runtime" "FAIL"

# 逗号拼接多约束（生成侧 version_info.py _to_required_str 的输出形式）：
# 逐条校验，越任一侧界即 FAIL；带空格与不带空格两种写法等价
assert_status 'required_package_runtime_version=">=8.0, <=9.0"' "8.5.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version=">=8.0, <=9.0"' "9.5.0" "runtime" "FAIL"

assert_status $'required_package_runtime_version=">=8.5"\r' "9.0.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version="<=9.0.0"' $'9.0.0\r' "runtime" "SUCC"
assert_status $'required_package_runtime_version=">=9.0"\r' $'8.5\r' "runtime" "FAIL"

# 算子后无版本数字的乱码需求必须显式 FAIL，不得静默放行
assert_status 'required_package_runtime_version="<=x"' "9.0.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">="' "9.0.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version="*"' "9.0.0" "runtime" "FAIL"

# 提供方 version.info 缺失 Version= 行：显式 FAIL
write_dep 'required_package_runtime_version=">=8.5"'
printf 'version_dir=cann\n' > "${prov_info}"
VerCheckStatus=""
ver_check_status=""
check_pkg_ver_deps "${dep_info}" "runtime" "${prov_info}" >/dev/null || true
if [ "${ver_check_status}" != "FAIL" ]; then
    echo "provider without Version= entry: expected FAIL, got ${ver_check_status}" >&2
    exit 1
fi

write_prov "9.0.0"
check_pkg_ver_deps "${sandbox}/missing.info" "runtime" "${prov_info}" >/dev/null || true
if [ "${ver_check_status}" != "FAIL" ] || [ "${VerCheckStatus}" != "FAIL" ]; then
    echo "unreadable dependency file: ${ver_check_status}/${VerCheckStatus}" >&2
    exit 1
fi

# 算子与版本号之间存在空格时仍按语义比较
assert_status 'required_package_runtime_version=">= 8.5"' "9.0.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version=">= 8.5"' "8.0.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version="> 8.5"' "9.0.0" "runtime" "SUCC"
assert_status 'required_package_runtime_version="<= 9.0"' "9.5.0" "runtime" "FAIL"

# 缺少逗号或包含多余逗号的畸形区间必须显式 FAIL
assert_status 'required_package_runtime_version="[8.0]"' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version="(8.0)"' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version="[8.0,9.0,10.0]"' "8.5.0" "runtime" "FAIL"

assert_status 'required_package_runtime_version=","' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">=8.0,"' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=",<=9.0"' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">=8.0, ,<=9.0"' "8.5.0" "runtime" "FAIL"
assert_status 'required_package_runtime_version=""' "8.5.0" "runtime" "SUCC"

assert_status 'required_package_runtime_version=">=8.0.2"' "8.0.RC1" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">8.0.RC1"' "8.0.2" "runtime" "SUCC"
assert_status 'required_package_runtime_version="[8.0.RC1,8.0.2)"' "8.0.RC1" "runtime" "SUCC"
assert_status 'required_package_runtime_version="[8.0.RC1,8.0.2)"' "8.0.2" "runtime" "FAIL"

assert_status 'required_package_runtime_version=">=8.0.RC2"' "8.0.RC10" "runtime" "FAIL"
assert_status 'required_package_runtime_version=">=8.0.10"' "8.0.2" "runtime" "FAIL"

echo "test_check_pkg_ver_deps: PASS"
