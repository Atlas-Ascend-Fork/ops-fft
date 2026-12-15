#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Exercise the real launcher without invoking a compiler or device runtime.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
cd "$sandbox"
mkdir -p scripts/ci src/fft1_d/tests
touch src/fft1_d/tests/fft1_d_test.h
sed 's/\r$//' "$root/scripts/ci/run_smoke.sh" > scripts/ci/run_smoke.sh
cat > scripts/ci/smoke_suite.sh <<'SH'
set -eu
test "$DEVICE_ID" = "$EXPECTED"
test "$NPU_DEVICE_ID" = "$EXPECTED"
test "${OPS_FFT_TEST_DEVICE:-}" = "$EXPECTED"
SH
unset DEVICE_ID OPS_FFT_TEST_DEVICE
export ASCEND_HOME_PATH="$sandbox"
DEVICE_ID=3 EXPECTED=3 bash scripts/ci/run_smoke.sh fft1_d
OPS_FFT_TEST_DEVICE=2 EXPECTED=2 bash scripts/ci/run_smoke.sh fft1_d
EXPECTED=0 bash scripts/ci/run_smoke.sh fft1_d
