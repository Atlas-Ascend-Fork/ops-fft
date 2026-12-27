#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Internal helper for run_smoke.sh; do not invoke without the required environment.
set -euo pipefail

: "${SOC_VERSION:?required}" "${DEVICE_ID:?required}" "${PYTHON_BIN:?required}"
: "${SMOKE_TEST_TIMEOUT_SECONDS:?required}"
ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
# all_ops_test links every enabled operator library; operator suites also call
# sibling public APIs (fft1_d tests exercise rfft1_d/irfft1_d and vice versa).
# Expand the link closure here without widening the set of executed suites.
BUILD_OPS=$("${PYTHON_BIN}" - "$@" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts/ci").resolve()))
from select_ops import expand_deps, discover_ops

selected = set(sys.argv[1:])
print(",".join(sorted(expand_deps(selected, discover_ops(Path("."))))))
PY
) || exit $?
BUILD_OPS=${BUILD_OPS%$'\r'}
if [ -z "${BUILD_OPS}" ]; then
    echo "[ERROR] No operator available to build for: $*" >&2
    exit 2
fi

# build.sh --run would replay Host pytest/bash suites; the HostUT job already owns
# them, so configure the same build options here and build only the device test.
LOG_DIR=$(mktemp -d)
trap 'rm -rf "${LOG_DIR}"' EXIT
CANN_3RD_LIB_PATH=${CANN_3RD_LIB_PATH:-${ROOT_PATH}/third_party}
# build.sh normalises lowercase input to the CANN canonical form; the
# soc_map.cmake lookup is case-sensitive, so normalise here as well.
case "$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')" in
    ascend950) ASCEND_SOC=Ascend950 ;;
    ascend910b|ascend910_b) ASCEND_SOC=Ascend910B ;;
    ascend910_93) ASCEND_SOC=Ascend910_93 ;;
    ascend910) ASCEND_SOC=Ascend910 ;;
    ascend310p|ascend310_p) ASCEND_SOC=Ascend310P ;;
    *)
        echo "[ERROR] SoC '${SOC_VERSION}' has no NPU arch mapping (see cmake/soc_map.cmake)" >&2
        exit 1
        ;;
esac
# 查询失败与「SoC 无映射」分开归因（set -euo pipefail 下裸赋值的静默死亡）：
# cmake 本身失败（未安装/损坏）时管道经 pipefail 呈非零，命令替换赋值直接终止
# 脚本且 cmake stderr 被 2>/dev/null 吞掉——零诊断退出；soc_map 对未知 SoC 则
# 在 stdout 回传 UNSUPPORTED_SOC 哨兵。两种失败必须给出不同报错。
npu_query_status=0
NPU_ARCH=$(cmake -DSOC_NAME="${ASCEND_SOC}" -P "${ROOT_PATH}/cmake/soc_map.cmake" \
    2>/dev/null | tail -n 1) || npu_query_status=$?
NPU_ARCH=${NPU_ARCH%$'\r'}
if [ "${npu_query_status}" -ne 0 ]; then
    echo "[ERROR] cmake failed to query the SoC arch mapping (is cmake installed and working?)" >&2
    exit 1
fi
if [ -z "${NPU_ARCH}" ] || [ "${NPU_ARCH}" = "UNSUPPORTED_SOC" ]; then
    echo "[ERROR] SoC '${SOC_VERSION}' has no NPU arch mapping (see cmake/soc_map.cmake)" >&2
    exit 1
fi
SOC_LOWER=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')

cmake -S "${ROOT_PATH}" -B "${ROOT_PATH}/build" \
    -DENABLED_OPERATORS="${BUILD_OPS}" -DBUILD_TESTING=ON -DENABLE_PACKAGE=OFF \
    -DSOC_VERSION="${SOC_LOWER}" -DASCEND_NPU_ARCH="${NPU_ARCH}" \
    -DASCEND_SOC="${ASCEND_SOC}" -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DCANN_3RD_LIB_PATH="${CANN_3RD_LIB_PATH}" 2>&1 | tee "${LOG_DIR}/configure.log"
cmake --build "${ROOT_PATH}/build" -j"$(nproc)" 2>&1 | tee "${LOG_DIR}/build.log"

TEST_BINARY="${ROOT_PATH}/build/tests/all_ops_test"
if [ ! -x "${TEST_BINARY}" ]; then
    # tests/CMakeLists.txt skips operators without an arch directory for this
    # SoC; only that declared skip may explain a missing test binary.
    for op in "$@"; do
        if ! grep -Fq "Skipping tests for ${op} (no arch directory)" "${LOG_DIR}/configure.log"; then
            echo "[ERROR] Expected test executable is missing: ${TEST_BINARY} (needed by ${op})" >&2
            exit 1
        fi
    done
    echo "[INFO] Selected operators declare no tests on ${SOC_VERSION}, skip execution."
    exit 0
fi

# Suite registration names are CamelCase of the operator segments, e.g.
# fft1_d -> Fft1DApiIntegration, irfft1_d -> Irfft1DApiIntegration.
suite_filter() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import sys

op = sys.argv[1]
parts = [p for p in op.split("_") if p]
camel = "".join(p[0].upper() + p[1:].lower() for p in parts)
print(f"{camel}ApiIntegration")
PY
}

export OPS_FFT_TEST_DATA_ROOT="${ROOT_PATH}/src"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
echo "==== smoke execute: ops=${BUILD_OPS}, soc=${SOC_VERSION}, device=${DEVICE_ID} ===="
for op in "$@"; do
    if grep -Eq "Skipping tests for ${op} " "${LOG_DIR}/configure.log"; then
        echo "[INFO] ${op}: no tests compiled for ${SOC_VERSION}, skip."
        continue
    fi
    filter=$(suite_filter "${op}")
    filter=${filter%$'\r'}
    # The zero-match guard in all_tests.cpp fails the run, so a stale or
    # mis-normalised filter cannot silently report success.
    echo "==== ${op}: OPS_FFT_TEST_FILTER=${filter} ===="
    timeout --signal=TERM --kill-after=30s "${SMOKE_TEST_TIMEOUT_SECONDS}s" \
        env OPS_FFT_TEST_FILTER="${filter}" "${TEST_BINARY}"
    echo "[PASS] ${op}"
done
