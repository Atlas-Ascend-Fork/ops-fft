#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# 验证 install.sh：
# 1) --uninstall 在目标目录不存在时不应创建 TARGET_INSTALL_PATH；
# 2) clean_before_reinstall 调用 opp_uninstall.sh（upgrade 模式）时应传入
#    TARGET_INSTALL_PATH 而非 TARGET_VERSION_DIR，避免删除版本目录自身。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

pkg_root="${tmp_dir}/pkg"
pkg_scripts="${pkg_root}/scripts"
mkdir -p "${pkg_scripts}"
tr -d '\r' < "${repo_root}/scripts/package/ops_fft/scripts/install.sh" > "${pkg_scripts}/install.sh"

cat > "${pkg_root}/version.info" <<'EOF'
Version=9.0.0
EOF

cat > "${pkg_scripts}/opp_common.sh" <<'EOF'
getdate() { echo "2026-01-01"; }
init_log_dir() { :; }
startlog() { :; }
exitlog() { :; }
logandprint() { echo "$*"; }
get_package_version() {
    eval "$1=\"9.0.0\""
}
get_installed_info() {
    local key="$1"
    if [ -f "${INSTALL_INFO_FILE:-}" ]; then
        awk -F '=' -v k="${key}" '$1 == k {print $2; exit}' "${INSTALL_INFO_FILE}"
    fi
}
EOF

cat > "${pkg_scripts}/opp_install.sh" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "${pkg_scripts}/opp_install.sh"

# Case 1: --uninstall 不应创建不存在的 TARGET_INSTALL_PATH
uninstall_parent="${tmp_dir}/uninstall_parent"
mkdir -p "${uninstall_parent}"
nonexistent_target="${uninstall_parent}/new_target"

HOME="${tmp_dir}/home"
mkdir -p "${HOME}"
export HOME

bash "${pkg_scripts}/install.sh" --aa --aa --uninstall --install-path="${nonexistent_target}"

if [ -d "${nonexistent_target}" ]; then
    echo "FAIL: --uninstall created non-existent install path ${nonexistent_target}" >&2
    exit 1
fi

# Case 2: clean_before_reinstall 应传入 TARGET_INSTALL_PATH 而非 TARGET_VERSION_DIR
reinstall_target="${tmp_dir}/reinstall_target"
version_dir="${reinstall_target}/cann"
info_dir="${version_dir}/share/info/ops_fft"
mkdir -p "${info_dir}/script"

cat > "${info_dir}/ascend_install.info" <<EOF
USERNAME=$(id -nu)
USERGROUP=$(id -ng)
OPS_FFT_INSTALL_PATH_VAL=${version_dir}
OPS_FFT_VERSION=8.0.0
OPS_FFT_INSTALL_TYPE=full
EOF

record_file="${tmp_dir}/opp_uninstall_args.txt"
cat > "${info_dir}/script/opp_uninstall.sh" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$1" "\$2" > "${record_file}"
EOF
chmod +x "${info_dir}/script/opp_uninstall.sh"

bash "${pkg_scripts}/install.sh" --aa --aa --full --quiet --install-path="${reinstall_target}"

if [ ! -f "${record_file}" ]; then
    echo "FAIL: clean_before_reinstall did not invoke opp_uninstall.sh" >&2
    exit 1
fi

arg1=$(sed -n '1p' "${record_file}")
arg2=$(sed -n '2p' "${record_file}")
if [ "${arg1}" != "${reinstall_target}" ] || [ "${arg2}" != "upgrade" ]; then
    echo "FAIL: expected opp_uninstall.sh args (${reinstall_target}, upgrade), got (${arg1}, ${arg2})" >&2
    exit 1
fi

echo "test_install_upgrade_uninstall: PASS"
