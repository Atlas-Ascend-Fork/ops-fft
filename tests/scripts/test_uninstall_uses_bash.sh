#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# install.sh 使用 [[ ... =~ ... ]] 等 bash 语法识别版本目录，而 run 包内的卸载脚本
# uninstall.sh 经 sh 调用它。/bin/sh 为 dash 的系统（Debian/Ubuntu）上版本目录识别失效，
# 卸载静默无效却报告成功；这里断言 uninstall.sh 以 bash 调用 install.sh 并透传参数。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

script_dir="${tmp_dir}/inst/cann/share/info/ops_fft/script"
shim_dir="${tmp_dir}/shim"
mkdir -p "${script_dir}" "${shim_dir}"
cp "${repo_root}/scripts/package/ops_fft/scripts/uninstall.sh" "${script_dir}/"

cat > "${script_dir}/opp_common.sh" <<'EOF'
logandprint() { echo "[INFO]: $*"; }
EOF
cat > "${script_dir}/install.sh" <<'EOF'
#!/usr/bin/env bash
{
    echo "interpreter=${BASH_VERSION:+bash}"
    printf '%s\n' "$@"
} > "${RECORD_FILE}"
EOF
cat > "${shim_dir}/sh" <<'EOF'
#!/usr/bin/env bash
touch "${SH_MARKER}"
exec /bin/sh "$@"
EOF
chmod +x "${shim_dir}/sh"

record_file="${tmp_dir}/record.txt"
sh_marker="${tmp_dir}/sh_was_used"
PATH="${shim_dir}:${PATH}" RECORD_FILE="${record_file}" SH_MARKER="${sh_marker}" \
    bash "${script_dir}/uninstall.sh" > "${tmp_dir}/uninstall.log" 2>&1 \
    || { echo "uninstall.sh failed:"; cat "${tmp_dir}/uninstall.log"; exit 1; }

if [ -e "${sh_marker}" ]; then
    echo "uninstall.sh invoked install.sh through sh; use bash like the run package itself does"
    exit 1
fi
expected="${record_file}.expected"
{
    echo "interpreter=bash"
    printf '%s\n' --aa --aa --uninstall "--install-path=${tmp_dir}/inst/cann"
} > "${expected}"
if ! head -n 5 "${record_file}" | cmp -s - "${expected}"; then
    echo "install.sh was not run by bash with the expected arguments:"
    echo "--- expected"; cat "${expected}"
    echo "--- actual"; cat "${record_file}" 2>/dev/null
    exit 1
fi

echo "test_uninstall_uses_bash: PASS"
