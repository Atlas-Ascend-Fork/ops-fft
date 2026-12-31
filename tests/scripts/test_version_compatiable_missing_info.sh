#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# _check_version_compatiable 反向兼容性循环应跳过 share/info 下缺少 version.info
# 的目录或散落文件，而不是直接传给 awk 导致 fatal: cannot open file 报错。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf -- "${tmp_dir}"' EXIT

inst_dir="${tmp_dir}/inst"
script_dir="${inst_dir}/share/info/ops_fft/script"
mkdir -p "${script_dir}" "${inst_dir}/share/info/other_pkg"
cp "${repo_root}/scripts/package/common/sh/check_version_required.awk" "${script_dir}/"

cat > "${inst_dir}/share/info/ops_fft/version.info" <<'EOF'
Version=9.0.0
EOF

# 散落普通文件与缺少 version.info 的子目录都不应触发 awk 报错
: > "${inst_dir}/share/info/stray_file"

mkdir -p "${inst_dir}/share/info/valid_pkg"
cat > "${inst_dir}/share/info/valid_pkg/version.info" <<'EOF'
Version=9.0.0
required_package_ops-fft_version=">=10.0.0"
EOF

tr -d '\r' < "${repo_root}/scripts/package/common/sh/common_func.inc" > "${tmp_dir}/common_func.inc"
tr -d '\r' < "${repo_root}/scripts/package/common/sh/version_compatiable.inc" > "${tmp_dir}/version_compatiable.inc"
# shellcheck disable=SC1091
source "${tmp_dir}/common_func.inc"
# shellcheck disable=SC1091
source "${tmp_dir}/version_compatiable.inc"

comm_log() {
    echo "[$1] $2"
}

set +e
output=$(_check_version_compatiable "ops_fft" "${inst_dir}" "${script_dir}" 2>&1)
rc=$?
set -e

if [ "${rc}" -ne 0 ]; then
    echo "FAIL: _check_version_compatiable returned unexpected status ${rc}:" >&2
    printf '%s\n' "${output}" >&2
    exit 1
fi

if printf '%s\n' "${output}" | grep -qE "awk: fatal:|No such file or directory|cannot open file"; then
    echo "FAIL: _check_version_compatiable invoked awk on missing version.info:" >&2
    printf '%s\n' "${output}" >&2
    exit 1
fi

if ! printf '%s\n' "${output}" | grep -q "valid-pkg required ops-fft version >=10.0.0"; then
    echo "FAIL: expected compatibility warning for valid_pkg was not emitted:" >&2
    printf '%s\n' "${output}" >&2
    exit 1
fi

echo "test_version_compatiable_missing_info: PASS"
