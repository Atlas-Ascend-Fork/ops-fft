#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Keep invalid deadline checks independent of the toolkit and Python packages.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
cd "$sandbox"
mkdir -p scripts/ci
for script in run_host_ut run_smoke; do
    sed 's/\r$//' "$root/scripts/ci/$script.sh" > "scripts/ci/$script.sh"
done
unset UT_TIMEOUT_SECONDS SMOKE_TIMEOUT_SECONDS SMOKE_TEST_TIMEOUT_SECONDS
export PYTHON=/bin/false
for key in UT_TIMEOUT_SECONDS SMOKE_TIMEOUT_SECONDS SMOKE_TEST_TIMEOUT_SECONDS; do
    args=(scripts/ci/run_smoke.sh unknown)
    if [ "$key" = UT_TIMEOUT_SECONDS ]; then
        args=(scripts/ci/run_host_ut.sh --skip-install)
    fi
    for val in 0 bad 999999999999999999999999; do
        rc=0
        env "$key=$val" bash "${args[@]}" > result 2>&1 || rc=$?
        test "$rc" = 2
        grep -q "$key must be a positive integer" result
    done
    # A valid number reaches the sentinel command or unknown operator check.
    env "$key=001" bash "${args[@]}" > result 2>&1 || true
    if grep -q "$key must be a positive integer" result; then
        exit 1
    fi
done
