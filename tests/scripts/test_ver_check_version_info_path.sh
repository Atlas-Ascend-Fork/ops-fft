#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# cmake/package.cmake 将脚本安装到 share/info/ops_fft/script/，
# 将 version.info 安装到 share/info/ops_fft/version.info（即脚本目录上一级 ../version.info）。
# ver_check.sh 若查 ../../version.info，会在真实安装包目录结构中始终报错 ERR_NO:0x0080 退出。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmpdir=$(mktemp -d)
trap 'rm -rf "${tmpdir}"' EXIT

pkg_script_dir="${tmpdir}/share/info/ops_fft/script"
pkg_info_dir="${tmpdir}/share/info/ops_fft"
atc_dir="${tmpdir}/target/atc"
mkdir -p "${pkg_script_dir}" "${atc_dir}"

cp "${repo_root}/scripts/package/ops_fft/scripts/ver_check.sh" "${pkg_script_dir}/ver_check.sh"
cp "${repo_root}/scripts/package/ops_fft/scripts/opp_common.sh" "${pkg_script_dir}/opp_common.sh"
cp "${repo_root}/scripts/package/common/sh/common_func.inc" "${pkg_script_dir}/common_func.inc"
cp "${repo_root}/scripts/package/common/sh/version_compatiable.inc" "${pkg_script_dir}/version_compatiable.inc"
cp "${repo_root}/scripts/package/common/sh/check_version_required.awk" "${pkg_script_dir}/check_version_required.awk"
sed -i 's/\r$//' "${pkg_script_dir}/"*
chmod +x "${pkg_script_dir}/ver_check.sh"

cat > "${pkg_info_dir}/version.info" <<'EOF'
Version=1.0.0
EOF

cat > "${atc_dir}/version.info" <<'EOF'
Version=1.0.0
EOF

output=$(bash "${pkg_script_dir}/ver_check.sh" "--checkpath=${atc_dir}" < /dev/null 2>&1)
echo "${output}" | grep -q "check successfully"

# issue #196：自身 version.info 缺失时必须确定性失败，不得静默走交互询问后放行。
# check_opp_version_file 的第三级回退指向 /usr/local/Ascend/ops_fft/version.info，
# 该路径若在执行机上恰好存在则本场景无法构造，显式提示后跳过（不静默）。
if [ -e /usr/local/Ascend/ops_fft/version.info ]; then
    echo "NOTE: /usr/local/Ascend/ops_fft/version.info exists; skip missing-version.info case"
else
    noinfo_script_dir="${tmpdir}/share/info/other/script"
    mkdir -p "${noinfo_script_dir}"
    # 复用完整脚本包（含 common_func.inc）并向 stdin 喂入 "y"，避免缺库提前 exit 1 或
    # read EOF 掩盖 check_opp_version_file 回退后的穿透执行。
    cp "${pkg_script_dir}/"* "${noinfo_script_dir}/"
    rc=0
    noinfo_log="${tmpdir}/noinfo.log"
    bash "${noinfo_script_dir}/ver_check.sh" "--checkpath=${atc_dir}" <<< "y" > "${noinfo_log}" 2>&1 || rc=$?
    [ "${rc}" != "0" ] || { echo "FAIL: ver_check.sh succeeded with own version.info missing"; exit 1; }
    grep -q "version.info not exists" "${noinfo_log}" || { echo "FAIL: missing deterministic error message"; exit 1; }
    if grep -Eq "common_func\.inc|do you want to continue|check successfully" "${noinfo_log}"; then
        echo "FAIL: ver_check.sh fell through past missing own version.info check"
        exit 1
    fi
fi

# issue #779：仅含空白的 checkpath 拆分后没有组件，必须与空路径一样非零失败。
for whitespace_arg in "--checkpath= " "--checkpath=   " $'--checkpath=	'; do
    rc=0
    bash "${pkg_script_dir}/ver_check.sh" "${whitespace_arg}" < /dev/null > "${tmpdir}/whitespace.log" 2>&1 || rc=$?
    [ "${rc}" != "0" ] || { echo "FAIL: whitespace checkpath unexpectedly succeeded"; exit 1; }
    grep -q "please input correct path" "${tmpdir}/whitespace.log" || {
        echo "FAIL: whitespace checkpath missing path warning"
        exit 1
    }
done

# 混入非目标组件目录时应忽略无效项，避免落入 "atc or fwkacllib or compiler" 伪路径；
# 若 checkpath 中完全不含可识别组件目录，则应显式报警告并非零失败而非静默 exit 0。
unrelated_dir="${tmpdir}/target/unrelated_pkg"
mkdir -p "${unrelated_dir}"
mixed_output=$(bash "${pkg_script_dir}/ver_check.sh" "--checkpath=${unrelated_dir} ${atc_dir}" < /dev/null 2>&1)
echo "${mixed_output}" | grep -q "check successfully"

rc=0
bash "${pkg_script_dir}/ver_check.sh" "--checkpath=${unrelated_dir}" < /dev/null > "${tmpdir}/unrelated.log" 2>&1 || rc=$?
[ "${rc}" != "0" ] || { echo "FAIL: unrecognized checkpath unexpectedly succeeded"; exit 1; }
if grep -q "atc or fwkacllib or compiler" "${tmpdir}/unrelated.log"; then
    echo "FAIL: unrecognized checkpath leaked fallback placeholder string"
    exit 1
fi
grep -q "please input correct path" "${tmpdir}/unrelated.log" || {
    echo "FAIL: unrecognized checkpath missing warning message"
    exit 1
}

# Path containing '=' must not be truncated by cut -d"=" -f2.
eq_atc_dir="${tmpdir}/target=v1/atc"
mkdir -p "${eq_atc_dir}"
cat > "${eq_atc_dir}/version.info" <<'EOF'
Version=1.0.0
EOF
eq_output=$(bash "${pkg_script_dir}/ver_check.sh" "--checkpath=${eq_atc_dir}" < /dev/null 2>&1)
echo "${eq_output}" | grep -q "check successfully" || { echo "FAIL: checkpath containing '=' failed: ${eq_output}"; exit 1; }

echo "test_ver_check_version_info_path: PASS"
