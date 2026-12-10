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

for tool in cmake cpack ninja; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'SKIP: %s is required for the multi-config CPack fixture\n' "$tool"
        exit 0
    fi
done

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/src/scripts/package" "$tmp/src/makeself"

cat > "$tmp/src/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(PackageConfigFixture NONE)
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/marker-$<CONFIG>.txt" CONTENT "$<CONFIG>\n")
install(FILES "${CMAKE_BINARY_DIR}/marker-$<CONFIG>.txt" DESTINATION . RENAME marker)
set(CPACK_GENERATOR External)
set(CPACK_EXTERNAL_ENABLE_STAGING TRUE)
set(CPACK_EXTERNAL_PACKAGE_SCRIPT "${PACKAGING_SCRIPT}")
set(CPACK_CMAKE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
set(CPACK_PROJECT_PYTHON bash)
set(CPACK_MAKESELF_PATH "${CMAKE_CURRENT_SOURCE_DIR}/makeself")
include(CPack)
CMAKE

# Keep the real CPack script and both installs. Stub the unrelated file list
# and archive tooling so the final package records the installed marker.
cat > "$tmp/src/scripts/package/package.py" <<'PACKAGE'
printf 'fixture\n' > filelist.csv
printf '%s\n' '--quiet cann-config.run fixture' > makeself.txt
PACKAGE

cat > "$tmp/src/makeself/makeself.sh" <<'MAKESELF'
set -e
cp marker cann-config.run
MAKESELF

cmake -S "$tmp/src" -B "$tmp/build" -G 'Ninja Multi-Config'     "-DPACKAGING_SCRIPT=$repo_root/cmake/makeself_built_in.cmake"
for config in Debug Release; do
    output="$tmp/output/$config"
    cpack --config "$tmp/build/CPackConfig.cmake" -C "$config" -B "$output"
    printf '%s\n' "$config" > "$tmp/expected"
    diff -u "$tmp/expected" "$output/cann-config.run"
    printf 'PASS: cpack -C %s produced a %s package marker\n' "$config" "$config"
done
