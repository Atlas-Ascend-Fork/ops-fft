#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# update_install_infos 连续写 5 个安装元数据键，必须传播前 4 个键的失败而不是仅检查最后一个键；
# update_install_info 重写路径失败时也必须清理 ${INSTALL_INFO_FILE}.tmp.$$，避免残留临时文件。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

script_dir="${tmp_dir}/scripts"
mkdir -p "${script_dir}"
touch "${tmp_dir}/version.info" "${tmp_dir}/scene.info"
touch "${script_dir}/filelist.csv" "${script_dir}/install_common_parser.sh"

for stub in common_func.inc common_func_v2.inc version_cfg.inc opp_common.sh; do
    echo ':' > "${script_dir}/${stub}"
done

sed '/^main "\$@"$/,$d' "${repo_root}/scripts/package/ops_fft/scripts/opp_install.sh" \
    > "${script_dir}/opp_install_lib.sh"

# 1. 验证前导键（USERNAME）写入失败不会被后续 VERSION 写入掩盖，且无 .tmp.* 残留
cat > "${script_dir}/case_awk_fail.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
tmp_dir=$(dirname "${script_dir}")
# shellcheck disable=SC1091
source "${script_dir}/opp_install_lib.sh"
INSTALL_INFO_FILE="${tmp_dir}/ascend_install.info"
INSTALL_INFO_PERM="640"
TARGET_USERNAME="user1"
TARGET_USERGROUP="grp1"
IS_FOR_ALL="n"
KEY_INSTALLED_UNAME="USERNAME"
KEY_INSTALLED_UGROUP="USERGROUP"
KEY_INSTALLED_TYPE="OPS_FFT_INSTALL_TYPE"
KEY_INSTALLED_PATH="OPS_FFT_INSTALL_PATH_VAL"
KEY_INSTALLED_VERSION="OPS_FFT_VERSION"
VERSION_INFO_FILE="${tmp_dir}/version.info"

get_package_version() { version="1.0.0"; }
comm_create_file() { touch "$1"; }
logandprint() { :; }

cat > "${INSTALL_INFO_FILE}" <<'DATA'
USERNAME=olduser
USERGROUP=oldgrp
DATA

awk() {
    local arg
    for arg in "$@"; do
        if [[ "${arg}" == kv=USERNAME=* ]]; then
            return 1
        fi
    done
    command awk "$@"
}

if update_install_infos "newuser" "newgrp" "run" "/opt/cann"; then
    echo "expected update_install_infos to fail when USERNAME rewrite fails" >&2
    exit 1
fi
EOF
bash "${script_dir}/case_awk_fail.sh"

if compgen -G "${tmp_dir}/ascend_install.info.tmp.*" > /dev/null; then
    echo "unexpected temp file left after awk failure" >&2
    exit 1
fi

# 2. 验证回写原文件（cat > INSTALL_INFO_FILE）失败时返回非 0 并保留 .tmp.* 备份
cat > "${script_dir}/case_cat_fail.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
tmp_dir=$(dirname "${script_dir}")
# shellcheck disable=SC1091
source "${script_dir}/opp_install_lib.sh"
INSTALL_INFO_FILE="${tmp_dir}/ascend_install_cat_fail.info"
logandprint() { printf '%s\n' "$1" >> "${tmp_dir}/cat_fail.log"; }

printf 'USERNAME=olduser\n' > "${INSTALL_INFO_FILE}"
cat() { return 1; }

if update_install_info "USERNAME" "newuser"; then
    echo "expected update_install_info to fail when cat fails" >&2
    exit 1
fi
EOF
bash "${script_dir}/case_cat_fail.sh"

tmp_backups=( "${tmp_dir}/ascend_install_cat_fail.info.tmp."* )
if [[ ! -f "${tmp_backups[0]}" ]]; then
    echo "expected backup temp file to be preserved after cat failure" >&2
    exit 1
fi
if ! grep -q '^USERNAME=newuser$' "${tmp_backups[0]}"; then
    echo "expected preserved backup temp file to contain updated content" >&2
    exit 1
fi
if ! grep -Fq -- "Recovery file: ${tmp_backups[0]}" "${tmp_dir}/cat_fail.log"; then
    echo "expected the error log to identify the recovery file" >&2
    exit 1
fi

echo "test_opp_install_info_errors: PASS"
