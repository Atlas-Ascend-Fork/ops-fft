#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# issue #696：安装/解压目录含空格时，curpath 提取表达式若未对内层
# $(readlink -f ...) 加双引号，路径会在 dirname 处被拆词（GNU dirname 报
# extra operand，BSD/macOS dirname 输出多行），破坏 latest_manager 通知与
# install_common_parser.sh 的同级路径解析。本测试从真实的
# common_installer.inc / install_common_parser.sh 中提取 curpath 表达式并
# 在含空格目录下执行，断言 curpath 精确等于单一目录路径。
# 表达式必须来自真实文件而非测试本地副本：副本对真实文件的引号回归失明
# （issue #696 回归形态实测：真实文件去引号后副本测试仍 PASS）。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmpdir=$(mktemp -d)
trap 'rm -rf "${tmpdir}"' EXIT

space_dir="${tmpdir}/dir with spaces"
mkdir -p "${space_dir}"
expected_dir=$(readlink -f -- "${space_dir}")

check_curpath_formula() {
    local file="$1" line output count=0
    while IFS= read -r line; do
        count=$((count + 1))
        {
            printf '#!/usr/bin/env bash\n%s\n' "${line}"
            printf 'printf "%%s" "${curpath}"\n'
        } > "${space_dir}/probe.sh"
        output=$(bash "${space_dir}/probe.sh" 2>/dev/null || true)
        if [ "${output}" != "${expected_dir}" ]; then
            echo "expected curpath=${expected_dir}, got: ${output} (expression #${count} from ${file})" >&2
            exit 1
        fi
    done < <(grep 'curpath=' "${file}" | sed 's/^[[:space:]]*//')
    if [ "${count}" -eq 0 ]; then
        echo "curpath extraction expression not found in ${file}" >&2
        exit 1
    fi
}

check_curpath_formula "${repo_root}/scripts/package/common/sh/common_installer.inc"
check_curpath_formula "${repo_root}/scripts/package/common/sh/install_common_parser.sh"

echo "test_readlink_dirname_space_path: PASS"
