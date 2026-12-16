# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# A broken cmake must be attributed as a failed SoC-arch query, not die silently:
# under set -euo pipefail the bare NPU_ARCH assignment used to kill smoke_suite
# with zero diagnostics (cmake stderr was discarded by 2>/dev/null).
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
cd "$sandbox"
mkdir -p scripts/ci src/fft1_d/tests cmake
touch src/fft1_d/tests/fft1_d_test.h
sed 's/\r$//' "$root/scripts/ci/smoke_suite.sh" > scripts/ci/smoke_suite.sh
cp "$root/scripts/ci/select_ops.py" scripts/ci/select_ops.py
cp "$root/cmake/soc_map.cmake" cmake/soc_map.cmake
mkdir -p bin
printf '#!/bin/sh\nexit 1\n' > bin/cmake
chmod +x bin/cmake

set +e
PATH="$sandbox/bin:$PATH" SOC_VERSION=ascend910b DEVICE_ID=0 \
    PYTHON_BIN="$(command -v python3)" SMOKE_TEST_TIMEOUT_SECONDS=420 \
    bash scripts/ci/smoke_suite.sh fft1_d > result 2>&1
rc=$?
set -e
test "$rc" = 1
grep -q 'cmake failed to query the SoC arch mapping' result
# 修复前的两种坏形态都不得出现：零诊断静默退出、或把损坏 cmake 误报成 SoC 无映射
if [ ! -s result ]; then
    echo "smoke_suite exited without any diagnostic" >&2
    exit 1
fi
# 显式 if 而非 `! grep`：set -e 豁免 ! 取反，负断言必须自带 exit
if grep -q 'has no NPU arch mapping' result; then
    echo "broken cmake misattributed as a missing SoC mapping:" >&2
    cat result >&2
    exit 1
fi

# 第二形态：cmake 可运行但中途失败且已向 stdout 输出过内容（如包装/shim 版
# cmake 先打印环境提示行再 exit 1）。tail -n 1 会拿到垃圾 arch 且 stdout 非
# 空，若把退出码判定嵌套在空值分支里，脚本会静默把垃圾串传给 configure。
mkdir -p bin2
printf '#!/bin/sh\necho "env hint line"\nexit 1\n' > bin2/cmake
chmod +x bin2/cmake
set +e
PATH="$sandbox/bin2:$PATH" SOC_VERSION=ascend910b DEVICE_ID=0 \
    PYTHON_BIN="$(command -v python3)" SMOKE_TEST_TIMEOUT_SECONDS=420 \
    bash scripts/ci/smoke_suite.sh fft1_d > result2 2>&1
rc2=$?
set -e
test "$rc2" = 1
grep -q 'cmake failed to query the SoC arch mapping' result2

echo "test_smoke_soc_query: PASS"