#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Select PR-related operator tests, build once, then run each with an execution deadline.
set -euo pipefail

# Keep the caller's SDK selection when switching to the repository root (issue #1087).
sdk_path="${ASCEND_HOME_PATH:-}"
case "${sdk_path//\\//}" in
    ""|/*|[a-zA-Z]:/*) ;;
    *) export ASCEND_HOME_PATH="$PWD/$ASCEND_HOME_PATH" ;;
esac

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON_BIN=${PYTHON:-python3}
if [[ "${PYTHON_BIN}" == */* && "${PYTHON_BIN}" != /* && "${PYTHON_BIN}" != [a-zA-Z]:* ]]; then
    PYTHON_BIN="${PWD}/${PYTHON_BIN}"
fi
cd "${ROOT_PATH}"
SOC_VERSION=${SOC_VERSION:-ascend910b}
DEVICE_ID=${DEVICE_ID:-${OPS_FFT_TEST_DEVICE:-0}}
SMOKE_TIMEOUT_SECONDS=${SMOKE_TIMEOUT_SECONDS:-2340}
SMOKE_TEST_TIMEOUT_SECONDS=${SMOKE_TEST_TIMEOUT_SECONDS:-420}
declare -a SELECTED_OPS=()

for name in SMOKE_TIMEOUT_SECONDS SMOKE_TEST_TIMEOUT_SECONDS; do
    value=${!name}
    case "${value}" in
        ''|*[!0-9]*)
            echo "[ERROR] ${name} must be a positive integer" >&2
            exit 2
            ;;
    esac
    if ! [ "${value}" -gt 0 ] 2>/dev/null; then
        echo "[ERROR] ${name} must be a positive integer" >&2
        exit 2
    fi
done

# 单算子截止下限 420s：golden 生成在 all_ops_test 进程内进行并计入该预算，
# rfft1_d 套件 30 个用例含多个亿级点数用例，CI runner 上仅 golden 生成即需
# 约 120s；调用方传入更小值（如流水线环境变量）时按 420 兜底，避免用例尚未
# 开始执行即被 kill。
if [ "${SMOKE_TEST_TIMEOUT_SECONDS}" -lt 420 ]; then
    SMOKE_TEST_TIMEOUT_SECONDS=420
fi

all_ops() {
    "${PYTHON_BIN}" -c \
        'from pathlib import Path
ops = (p for p in Path("src").iterdir() if p.name != "common")
print("\n".join(sorted(p.name for p in ops if (p / "tests" / (p.name + "_test.h")).is_file())))'
}

# The initial cd made OLDPWD the caller's directory. Resolve a relative
# manifest there without treating an operator name as a caller-side file.
if [[ $# -eq 1 && "$1" != all && "$1" != /* && -f "$OLDPWD/$1" &&
      ! -f "src/$1/tests/${1}_test.h" ]]; then
    set -- "$OLDPWD/$1"
fi

if [ $# -eq 0 ] || { [ $# -eq 1 ] && [ "$1" = all ]; }; then
    ops_list=$(all_ops) || exit $?
    # Python writes CRLF line endings on Windows; strip them for uniform parsing.
    ops_list=${ops_list//$'\r'/}
    if [ -n "${ops_list}" ]; then
        mapfile -t SELECTED_OPS <<< "${ops_list}"
    fi
    reason=all
elif [[ $# -eq 1 && ( "$1" = /* || "$1" = [a-zA-Z]:* ) && -f "$1" ]]; then
    filelist=$(realpath "$1")
    # A blank-only list must not be mistaken for a documentation-only change.
    if ! LC_ALL=C grep -q '[^[:space:]]' -- "${filelist}"; then
        echo "[ERROR] PR changed-file list is empty: ${filelist}" >&2
        exit 2
    fi
    selection=$("${PYTHON_BIN}" scripts/ci/select_ops.py "${filelist}") || exit $?
    selection=${selection//$'\r'/}
    mapfile -t selection <<< "${selection}"
    reason=${selection[0]#reason=}
    IFS=',' read -r -a SELECTED_OPS <<< "${selection[1]#ops=}"
    if [ -z "${SELECTED_OPS[0]:-}" ]; then
        SELECTED_OPS=()
    fi
else
    reason=selected
    SELECTED_OPS=("$@")
fi

if [ ${#SELECTED_OPS[@]} -eq 0 ]; then
    if [ "${reason}" = none ]; then
        echo "[INFO] No device smoke test is needed for these changes (reason=none)."
        exit 0
    fi
    echo "[ERROR] Smoke selection produced no operator (reason=${reason}); refusing to report success" >&2
    exit 2
fi
for op in "${SELECTED_OPS[@]}"; do
    if [ ! -f "src/${op}/tests/${op}_test.h" ]; then
        echo "[ERROR] Unknown operator '${op}': src/${op}/tests/${op}_test.h not found" >&2
        exit 2
    fi
done
BUILD_OPS=$(IFS=,; echo "${SELECTED_OPS[*]}")
export NPU_DEVICE_ID="${DEVICE_ID}"
export OPS_FFT_TEST_DEVICE="${DEVICE_ID}"
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-2}
export ASCEND_SLOG_PRINT_TO_STDOUT=${ASCEND_SLOG_PRINT_TO_STDOUT:-0}

# 冒烟在带 NPU 的 CANN 编译镜像内现场编译算子，需要先加载 CANN 环境变量
# （提供 find_package(ASC) 所需的工具链路径）。镜像内安装位置不唯一，逐个探测。
load_cann_env() {
    # 注意：本脚本 set -u，CANN 环境变量默认可能未定义，一律用 ${VAR:-} 读取。
    if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -d "${ASCEND_HOME_PATH:-}" ]; then
        echo "[INFO] using pre-set ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
        return 0
    fi
    local candidate
    # setenv.bash / set_env.sh 内部会引用未定义变量，source 期间临时关闭 -u。
    set +u
    for candidate in \
        /home/jenkins/Ascend/cann/bin/setenv.bash \
        /usr/local/Ascend/cann/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
        [ -f "${candidate}" ] || continue
        # shellcheck disable=SC1090
        source "${candidate}" >/dev/null 2>&1 || true
        echo "[INFO] sourced CANN environment: ${candidate}"
        break
    done
    set -u
    if [ ! -d "${ASCEND_HOME_PATH:-}" ]; then
        for candidate in \
            /home/jenkins/Ascend/cann \
            /usr/local/Ascend/cann \
            /usr/local/Ascend/ascend-toolkit/latest; do
            if [ -d "${candidate}" ]; then
                export ASCEND_HOME_PATH="${candidate}"
                echo "[INFO] detected ASCEND_HOME_PATH=${candidate}"
                break
            fi
        done
    fi
    if [ ! -d "${ASCEND_HOME_PATH:-}" ]; then
        echo "[ERROR] CANN toolkit not found in this image; need an image with" \
             "Ascend C toolchain (find_package(ASC)) on the NPU runner." >&2
        exit 1
    fi
    export ASCEND_HOME_PATH
}
load_cann_env

echo "==== ops-fft smoke: reason=${reason}, ops=${BUILD_OPS}, soc=${SOC_VERSION}, device=${DEVICE_ID} ===="
echo "==== total deadline=${SMOKE_TIMEOUT_SECONDS}s, per-operator execution deadline=${SMOKE_TEST_TIMEOUT_SECONDS}s ===="

set +e
timeout --signal=TERM --kill-after=30s "${SMOKE_TIMEOUT_SECONDS}s" \
    env SOC_VERSION="${SOC_VERSION}" DEVICE_ID="${DEVICE_ID}" PYTHON_BIN="${PYTHON_BIN}" \
    SMOKE_TEST_TIMEOUT_SECONDS="${SMOKE_TEST_TIMEOUT_SECONDS}" \
    bash scripts/ci/smoke_suite.sh "${SELECTED_OPS[@]}"
status=$?
set -e
if [ "${status}" -eq 124 ] || [ "${status}" -eq 137 ]; then
    echo "[ERROR] Smoke exceeded ${SMOKE_TIMEOUT_SECONDS}s or an operator exceeded ${SMOKE_TEST_TIMEOUT_SECONDS}s" >&2
elif [ "${status}" -ne 0 ]; then
    echo "[ERROR] Smoke failed with exit code ${status}" >&2
fi
exit "${status}"
