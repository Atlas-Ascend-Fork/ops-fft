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

# build.sh --pkg prints the archive it just built; build_out may still hold packages built
# for another SoC, and the reported path must not point at one of those stale archives.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
build_sh="${repo_root}/build.sh"
tmp_dir=$(mktemp -d)
trap 'rm -rf "${tmp_dir}"' EXIT

awk '/^build_package\(\) \{/ {active=1} active {print} active && /^\}/ {exit}' "${build_sh}" \
    > "${tmp_dir}/function.sh"
grep -q 'Package file:' "${tmp_dir}/function.sh"

cat > "${tmp_dir}/harness.sh" <<'HARNESS'
set -euo pipefail
log_info() { echo "[INFO] $*"; }
log_success() { echo "[SUCCESS] $*"; }
log_error() { echo "[ERROR] $*"; }
cpack() { return "${CPACK_RESULT:-0}"; }
BUILD_DIR="${TMP_DIR}/build"
SCRIPT_DIR="${TMP_DIR}"
mkdir -p "${BUILD_DIR}"
# CPack writes this file into the build dir; build_package reads the archive directory from it
echo "set(CPACK_PACKAGE_DIRECTORY \"${BUILD_DIR}\")" > "${BUILD_DIR}/CPackConfig.cmake"
source "${TMP_DIR}/function.sh"
build_package
HARNESS

mkdir -p "${tmp_dir}/build"
touch -d '2020-01-01 00:00:00' "${tmp_dir}/build/cann-910b-ops-fft_9.0.0_linux-aarch64.run"
touch -d '2021-01-01 00:00:00' "${tmp_dir}/build/cann-950-ops-fft_9.0.0_linux-aarch64.run"

env TMP_DIR="${tmp_dir}" bash "${tmp_dir}/harness.sh" > "${tmp_dir}/out.txt" 2>&1
grep 'Package file:' "${tmp_dir}/out.txt" | grep -q 'cann-950-ops-fft' \
    || { echo "reported a stale archive:"; grep 'Package file:' "${tmp_dir}/out.txt"; exit 1; }

# a cpack failure must abort loudly (issue #109's failure prompt); a stale archive
# sitting in the build dir must not be reported as a successful package instead
set +e
env TMP_DIR="${tmp_dir}" CPACK_RESULT=1 bash "${tmp_dir}/harness.sh" > "${tmp_dir}/out_fail.txt" 2>&1
status=$?
set -e
[[ "${status}" == "1" ]]
grep -q 'Package creation failed' "${tmp_dir}/out_fail.txt"
# an explicit if, not `! grep -q`: set -e exempts commands inverted with ! from
# exiting, so a stale "Package file:" report would sail through to PASS
if grep -q 'Package file:' "${tmp_dir}/out_fail.txt"; then
    echo "reported a package on cpack failure:"
    grep 'Package file:' "${tmp_dir}/out_fail.txt"
    exit 1
fi

# no archive at all is still an error
rm -f "${tmp_dir}"/build/*.run
set +e
env TMP_DIR="${tmp_dir}" bash "${tmp_dir}/harness.sh" > "${tmp_dir}/out.txt" 2>&1
status=$?
set -e
[[ "${status}" == "1" ]]
grep -q 'Package file not found' "${tmp_dir}/out.txt"

echo "test_build_package_selection: PASS"
