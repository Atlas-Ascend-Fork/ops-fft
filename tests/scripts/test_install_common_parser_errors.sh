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

repo_root=$(cd "$(dirname ${BASH_SOURCE[0]})/../.." && pwd)
tmp=$(mktemp -d)
cleanup_tmp() {
    rm -rf -- $tmp
}
trap cleanup_tmp EXIT

sed 's/\r$//' $repo_root/scripts/package/common/sh/install_common_parser.sh > $tmp/icp.sh
eval "$(awk '/^do_copy_files\(\) \{/{f=1} f{print} f&&/^\}/{f=0}' $tmp/icp.sh)"
eval "$(awk '/^_do_remove_with_tmp_filelist\(\) \{/{f=1} f{print} f&&/^\}/{f=0}' $tmp/icp.sh)"
eval "$(awk '/^do_remove\(\) \{/{f=1} f{print} f&&/^\}/{f=0}' $tmp/icp.sh)"

log() {
    return 0
}

# 1) USE_MOVE=true must fail when the "move" foreach_filelist step fails.
foreach_filelist() {
    if [[ $5 == "move" ]]; then
        return 1
    fi
    return 0
}

PARALLEL="false"
USE_MOVE="true"
SET_CANN_UNINSTALL="n"
if do_copy_files "all" $tmp/inst $tmp/fl.csv "" ""; then
    echo "FAIL: do_copy_files ignored failed move step" >&2
    exit 1
fi

# 2) do_remove must clean up tmp_filelist_path when an early step fails.
touch $tmp/fl.csv
tmp_created=$tmp/leaked_filelist
get_tmp_file() {
    eval "$1=$tmp_created"
    touch $tmp_created
}
del_cann_uninstall_package() {
    return 1
}
REMOVE_INSTALL_INFO="n"
STASH_MOD_PATH="none"

if do_remove "all" $tmp/inst $tmp/fl.csv "pkg" ""; then
    echo "FAIL: do_remove should fail when del_cann_uninstall_package fails" >&2
    exit 1
fi
if [ -e $tmp_created ]; then
    echo "FAIL: do_remove leaked tmp_filelist_path on early error" >&2
    exit 1
fi

# 3) do_remove success path also cleans up tmp_filelist_path.
del_cann_uninstall_package() {
    return 0
}
del_blocks_info_pkg() {
    return 0
}
foreach_filelist() {
    return 0
}
do_remove "all" $tmp/inst $tmp/fl.csv "pkg" ""
if [ -e $tmp_created ]; then
    echo "FAIL: do_remove leaked tmp_filelist_path on success" >&2
    exit 1
fi

echo "test_install_common_parser_errors: PASS"
