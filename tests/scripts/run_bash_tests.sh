#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail
# 依次执行 tests/scripts 与 tests/ci 下的全部 bash 回归脚本（文件名匹配 test_*.sh；
# tests/ci 是 CI 门禁脚本的宿主自测），任一失败则以非零码退出。
# 须在仓库根目录下执行：pre-commit hook 从仓库根目录调用，路径按相对路径解析。

status=0
shopt -s nullglob
scripts=(tests/scripts/test_*.sh tests/ci/test_*.sh)
if [ "${#scripts[@]}" -eq 0 ]; then
    echo "[ERROR] No Bash regression scripts found" >&2
    exit 1
fi
for script in "${scripts[@]}"; do
    bash "$script" || status=1
done
exit "${status}"
