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
    cp "${repo_root}/scripts/package/ops_fft/scripts/ver_check.sh" "${noinfo_script_dir}/ver_check.sh"
    cp "${repo_root}/scripts/package/ops_fft/scripts/opp_common.sh" "${noinfo_script_dir}/opp_common.sh"
    rc=0
    noinfo_log="${tmpdir}/noinfo.log"
    bash "${noinfo_script_dir}/ver_check.sh" "--checkpath=${atc_dir}" < /dev/null > "${noinfo_log}" 2>&1 || rc=$?
    [ "${rc}" != "0" ] || { echo "FAIL: ver_check.sh succeeded with own version.info missing"; exit 1; }
    grep -q "version.info not exists" "${noinfo_log}" || { echo "FAIL: missing deterministic error message"; exit 1; }
fi

echo "test_ver_check_version_info_path: PASS"
