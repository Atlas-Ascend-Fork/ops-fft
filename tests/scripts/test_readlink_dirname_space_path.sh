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
# install_common_parser.sh 的同级路径解析。本测试以与
# common_installer.inc / install_common_parser.sh 相同的提取表达式在含空格
# 目录下执行，断言 curpath 精确等于单一目录路径。

tmpdir=$(mktemp -d)
trap 'rm -rf "${tmpdir}"' EXIT

space_dir="${tmpdir}/dir with spaces"
mkdir -p "${space_dir}"

cat > "${space_dir}/probe.sh" <<'EOF'
#!/usr/bin/env bash
curpath="$(dirname -- "$(readlink -f -- "${BASH_SOURCE:-$0}")")"
printf '%s' "${curpath}"
EOF

output=$(bash "${space_dir}/probe.sh")
if [ "${output}" != "${space_dir}" ]; then
    echo "expected curpath=${space_dir}, got: ${output}" >&2
    exit 1
fi

echo "test_readlink_dirname_space_path: PASS"
