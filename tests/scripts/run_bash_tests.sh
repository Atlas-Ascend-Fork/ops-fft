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
# 依次执行 tests/scripts 下的全部 bash 回归脚本（文件名匹配 test_*.sh），任一失败则以非零码退出。
# 须在仓库根目录下执行：调用方（scripts/ci/run_host_ut.sh）按相对路径解析。
set -u

status=0
for script in tests/scripts/test_*.sh; do
    bash "$script" || status=1
done
exit "${status}"
