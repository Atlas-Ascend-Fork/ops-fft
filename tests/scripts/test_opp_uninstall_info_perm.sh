# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# opp_uninstall.sh 的 get_installed_info 读取路径不得放宽安装元数据文件权限：
# install.sh 与 opp_install.sh 的同名函数已按 issue #428 移除强制 chmod 644 的
# 副作用（非 root 安装写入的 600 权限不再被读取动作放宽），opp_uninstall.sh 的
# 副本仍保留 chmod 644——run 包升级路径（install.sh clean_before_reinstall →
# opp_uninstall.sh upgrade 模式）会保留 ascend_install.info，其权限被从 600
# 放宽到 644，与 #428 口径不一致。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

script_dir="${tmp_dir}/scripts"
mkdir -p "${script_dir}"
touch "${tmp_dir}/version.info" "${tmp_dir}/scene.info"
touch "${script_dir}/filelist.csv" "${script_dir}/install_common_parser.sh"

for stub in common_func.inc opp_common.sh; do
    echo ':' > "${script_dir}/${stub}"
done

sed '/^main "\$@"$/,$d' "${repo_root}/scripts/package/ops_fft/scripts/opp_uninstall.sh" \
    > "${script_dir}/opp_uninstall_lib.sh"

cat > "${script_dir}/case_perm.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
tmp_dir=$(dirname "${script_dir}")
logandprint() { :; }
# shellcheck disable=SC1091
source "${script_dir}/opp_uninstall_lib.sh"
INSTALL_INFO_FILE="${tmp_dir}/ascend_install.info"

printf 'USERNAME=olduser\nUSERGROUP=oldgrp\nOPS_FFT_INSTALL_TYPE=run\n' > "${INSTALL_INFO_FILE}"
chmod 600 "${INSTALL_INFO_FILE}"

value=$(get_installed_info "USERNAME")
if [ "${value}" != "olduser" ]; then
    echo "expected USERNAME=olduser, got '${value}'" >&2
    exit 1
fi

# find 的退出码与是否有条目命中无关（恒 0），须按输出判定
if [ -z "$(find "${INSTALL_INFO_FILE}" -maxdepth 0 -perm 600 2>/dev/null)" ]; then
    echo "expected install info mode to stay 600 after read, got widened" >&2
    exit 1
fi
EOF
bash "${script_dir}/case_perm.sh"

echo "test_opp_uninstall_info_perm: PASS"
