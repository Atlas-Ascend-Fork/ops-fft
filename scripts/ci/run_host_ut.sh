#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Run all Host pytest/bash regressions without an NPU, bounded by a wall-clock deadline.
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON_BIN=${PYTHON:-python3}
case "$PYTHON_BIN" in
    /*|[a-zA-Z]:/*) ;;
    */*) PYTHON_BIN="$PWD/$PYTHON_BIN" ;;
esac
cd "${ROOT_PATH}"
SKIP_INSTALL=OFF
EXTRA_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-install)
            SKIP_INSTALL=ON
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

UT_TIMEOUT_SECONDS=${UT_TIMEOUT_SECONDS:-2340}
case "${UT_TIMEOUT_SECONDS}" in
    ''|*[!0-9]*)
        echo "[ERROR] UT_TIMEOUT_SECONDS must be a positive integer" >&2
        exit 2
        ;;
esac
if ! [ "${UT_TIMEOUT_SECONDS}" -gt 0 ] 2>/dev/null; then
    echo "[ERROR] UT_TIMEOUT_SECONDS must be a positive integer" >&2
    exit 2
fi

# 依赖准备属于测试脚本职责：镜像已备齐时零安装，缺件时只走国内镜像补装，
# 不读取 requirements.txt 里的 --extra-index-url download.pytorch.org（海外 184MB）。
PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
PYTORCH_WHEEL_MIRROR=${PYTORCH_WHEEL_MIRROR:-https://mirrors.aliyun.com/pytorch-wheels/cpu/}

pip_install() {
    # Ubuntu 24.04 的发行版 Python 受 PEP 668 保护，容器内直装会被拒绝，需回退加 flag。
    if ! "${PYTHON_BIN}" -m pip install --no-input --index-url "${PIP_INDEX_URL}" "$@"; then
        "${PYTHON_BIN}" -m pip install --no-input --index-url "${PIP_INDEX_URL}" \
            --break-system-packages "$@"
    fi
}

ensure_python_deps() {
    local missing=()
    # 探测必须关闭 torch 设备后端自动加载：镜像内的 torch 与 torch-npu 配套，
    # 而 Host 容器不含 CANN 运行库，裸 import torch 会因 libhccl.so 缺失而失败，
    # 从而被误判为“未安装 torch”并触发覆盖安装，破坏镜像内版本配套。
    local -a probe=(env -u LD_LIBRARY_PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0)
    "${probe[@]}" "${PYTHON_BIN}" -c 'import pytest' >/dev/null 2>&1 || missing+=("pytest")
    "${probe[@]}" "${PYTHON_BIN}" -c 'import numpy' >/dev/null 2>&1 || missing+=("numpy")
    "${probe[@]}" "${PYTHON_BIN}" -c 'import torch' >/dev/null 2>&1 || missing+=("torch")
    if [ "${#missing[@]}" -eq 0 ]; then
        echo "[INFO] host UT deps already present in environment, nothing to install"
        return 0
    fi
    echo "[INFO] missing host UT deps: ${missing[*]} (installing from domestic mirrors)"
    if printf '%s\n' "${missing[@]}" | grep -Eq '^(pytest|numpy)$'; then
        pip_install pytest numpy
    fi
    if printf '%s\n' "${missing[@]}" | grep -qx 'torch'; then
        local torch_spec
        torch_spec=$(awk '/^torch([=<>~]|$)/{print; exit}' requirements.txt 2>/dev/null)
        [ -n "${torch_spec}" ] || torch_spec="torch"
        # 先按 requirements 精确版本（+cpu wheel 在阿里云镜像），失败再退 PyPI 通用版本。
        pip_install --find-links "${PYTORCH_WHEEL_MIRROR}" "${torch_spec}" \
            || pip_install torch
    fi
}

if [ "${SKIP_INSTALL}" != ON ]; then
    ensure_python_deps
fi
env -u LD_LIBRARY_PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${PYTHON_BIN}" -c 'import pytest' >/dev/null

# Run both suites inside one timeout. A pytest assertion failure still leaves
# the remaining time available for the independent packaging regressions.
run_suites() {
    local python_bin=$1 status=0 pytest_status=0 bash_status=0
    shift
    env -u LD_LIBRARY_PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        "${python_bin}" -m pytest -q tests/host tests/python --tb=short "$@" || pytest_status=$?
    if [ "${pytest_status}" -ne 0 ]; then
        echo "[ERROR] Host pytest failed with exit code ${pytest_status}" >&2
        status=1
    fi
    bash tests/scripts/run_bash_tests.sh || bash_status=$?
    if [ "${bash_status}" -ne 0 ]; then
        echo "[ERROR] Bash regression failed with exit code ${bash_status}" >&2
        status=1
    fi
    return "${status}"
}
export -f run_suites

status=0
timeout --signal=TERM --kill-after=30s "${UT_TIMEOUT_SECONDS}s" \
    bash -c 'run_suites "$@"' host-ut "${PYTHON_BIN}" "${EXTRA_ARGS[@]}" || status=$?
if [ "${status}" -eq 124 ] || [ "${status}" -eq 137 ]; then
    echo "[ERROR] Host UT exceeded ${UT_TIMEOUT_SECONDS}s (including collection and execution)" >&2
    exit 1
fi
exit "${status}"
