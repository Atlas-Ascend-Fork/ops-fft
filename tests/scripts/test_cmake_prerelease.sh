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

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/install_deps.sh"

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
export CMAKE_VERSION_FILE="$tmp_dir/version"
export PATH="$tmp_dir:$PATH"

cat > "$tmp_dir/cmake" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 && "$1" == --version ]]
printf 'cmake version %s\n' "$(< "$CMAKE_VERSION_FILE")"
EOF
chmod +x "$tmp_dir/cmake"

# Guard: sourcing install_deps.sh must not execute main "$@"
source_log="$tmp_dir/source.log"
bash -c 'source "$1"' _ "$repo_root/install_deps.sh" > "$source_log" 2>&1
if [[ -s "$source_log" ]]; then
    printf 'FAIL sourcing install_deps.sh produced unexpected output:\n%s\n' "$(< "$source_log")" >&2
    exit 1
fi

check_version() (
    local version="$1" expected_install="$2" installed_version="${3:-3.16.0}"
    local status=0 calls=0 output final_version
    OS=macos
    printf '%s\n' "$version" > "$CMAKE_VERSION_FILE"

    # Use the macOS branch, where all installation commands go through run_command.
    run_command() {
        [[ "$*" == "brew install cmake" ]] || return 97
        calls=$((calls + 1))
        printf '%s\n' "$installed_version" > "$CMAKE_VERSION_FILE"
    }

    # Run in a subshell so the installer's rejected-version exit is observable.
    (
        trap 'printf "%s\n" "$calls" > "$tmp_dir/calls"' EXIT
        install_cmake
    ) > "$tmp_dir/result" 2>&1 || status=$?
    output=$(< "$tmp_dir/result")
    final_version=$(< "$CMAKE_VERSION_FILE")
    calls=$(< "$tmp_dir/calls")
    if [[ "$calls" != "$expected_install" ]]; then
        printf 'FAIL CMake %s: expected calls=%s, got=%s\n%s\n' "$version" "$expected_install" "$calls" "$output" >&2
        return 1
    fi
    if [[ "$expected_install" == 0 ]]; then
        if [[ $status != 0 || "$final_version" != "$version" || "$output" != *"CMake meets requirements"* ]]; then
            printf 'FAIL CMake %s: expected meet requirements (exit=%s, final=%s)\n%s\n' "$version" "$status" "$final_version" "$output" >&2
            return 1
        fi
    elif [[ "$installed_version" == "3.16.0-rc1" || "$installed_version" == "invalid" ]]; then
        if [[ $status != 1 || "$output" != *"CMake version still doesn't meet requirements"* ]]; then
            printf 'FAIL CMake %s: expected post-install rejection (exit=%s)\n%s\n' "$version" "$status" "$output" >&2
            return 1
        fi
    else
        if [[ $status != 0 || "$final_version" != "$installed_version" || "$output" != *"CMake installed successfully"* ]]; then
            printf 'FAIL CMake %s: expected install success (exit=%s, final=%s)\n%s\n' "$version" "$status" "$final_version" "$output" >&2
            return 1
        fi
    fi
    printf 'PASS CMake %s -> %s (fake installs=%s, exit=%s)\n' "$version" "$final_version" "$calls" "$status"
)

check_version 3.16.0-rc1 1
check_version 3.16-rc1 1
check_version 3.16.0 0
check_version 3.16 0
check_version 3.16.0.1 0
check_version 3.17.0-rc1 0
check_version 3.25.20221010-g1a2b3c 0
check_version 3.16.0-4ubuntu1 0
check_version 3.16.0-rc1 1 3.16.0-rc1
check_version unknown 1 invalid
