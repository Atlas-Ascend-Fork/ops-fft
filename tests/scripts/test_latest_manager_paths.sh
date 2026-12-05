#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

make_latest_manager_fixture() {
    local scripts_dir="$1"
    mkdir -p "$scripts_dir"
    cp "$repo_root/scripts/package/latest_manager/scripts/install.sh" "$scripts_dir/"
    cp "$repo_root/scripts/package/latest_manager/scripts/uninstall.sh" "$scripts_dir/"
    cp "$repo_root/scripts/package/common/sh/common_func.inc" "$scripts_dir/"

    cat > "$scripts_dir/manager_func.sh" <<'EOF'
remove_manager_refs() { return 0; }
remove_dir_if_empty() { return 0; }
EOF
    cat > "$scripts_dir/install_common_parser.sh" <<'EOF'
#!/usr/bin/env sh
exit 0
EOF
}

assert_install_entrypoint_finds_helpers() {
    local scripts_dir="$1"
    local output

    if output=$(COMM_LOGFILE="$tmp_dir/install.log" bash "$scripts_dir/install.sh" 2>&1); then
        echo "install.sh unexpectedly accepted a missing --install-path"
        return 1
    fi
    [[ "$output" == *"--install-path parameter is required!"* ]]
    [[ "$output" != *"common_func.inc: No such file"* ]]
}

assert_uninstall_entrypoint_finds_helpers() {
    local scripts_dir="$1"
    local output

    if ! output=$(COMM_LOGFILE="$tmp_dir/uninstall.log" bash "$scripts_dir/uninstall.sh" 2>&1); then
        echo "uninstall.sh failed: $output"
        return 1
    fi
    [[ "$output" != *"common_func.inc: No such file"* ]]
}

normal_dir="$tmp_dir/normal/latest_manager/scripts"
space_dir="$tmp_dir/manager path with spaces/latest_manager/scripts"
make_latest_manager_fixture "$normal_dir"
make_latest_manager_fixture "$space_dir"

assert_install_entrypoint_finds_helpers "$normal_dir"
assert_install_entrypoint_finds_helpers "$space_dir"
assert_uninstall_entrypoint_finds_helpers "$normal_dir"
assert_uninstall_entrypoint_finds_helpers "$space_dir"

upgrade_root="$tmp_dir/upgrade install with spaces"
marker_file="$tmp_dir/uninstall-args.txt"
mkdir -p "$upgrade_root/manager"
cat > "$upgrade_root/manager/uninstall.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$MARKER_FILE"
EOF
chmod +x "$upgrade_root/manager/uninstall.sh"
export MARKER_FILE="$marker_file"
source "$repo_root/scripts/package/common/sh/multi_version.inc"
uninstall_latest_manager_for_upgrade "$upgrade_root"
[[ "$(cat "$marker_file")" == "--upgrade" ]]

echo "latest_manager paths with spaces passed"
