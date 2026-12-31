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
# shellcheck source=/dev/null
. "${repo_root}/scripts/package/common/sh/common_func.inc"

sandbox=$(mktemp -d)
trap 'rm -rf -- "${sandbox}"' EXIT

filelist="${sandbox}/filelist.csv"
cat > "${filelist}" <<'EOF'
id,op,pkg,inst,cfg,mod,owner,type,link,feature,common,conf,hash,block,inner,chip
NA,copy,a,a,FALSE,640,r:r,all,NA,dvpp,FALSE,FALSE,NA,blk,NA,all
NA,copy,b,b,FALSE,640,r:r,all,NA,common,FALSE,FALSE,NA,blk,NA,all
NA,copy,c,c,FALSE,640,r:r,all,NA,hccl_comm;audio,FALSE,FALSE,NA,blk,NA,all
NA,copy,d,d,FALSE,640,r:r,all,NA,comm,FALSE,FALSE,NA,blk,NA,all
EOF

assert_remove_comm() {
    local input="$1"
    local expected="$2"
    local actual=""
    _remove_comm_feature actual "${input}"
    if [ "${actual}" != "${expected}" ]; then
        echo "_remove_comm_feature('${input}'): expected '${expected}', got '${actual}'" >&2
        exit 1
    fi
}

assert_contain_feature() {
    local feature="$1"
    local expected="$2"
    local actual=""
    local rc=0
    set +e
    contain_feature actual "${feature}" "${filelist}"
    rc=$?
    set -e
    if [ "${rc}" -ne 0 ] || [ "${actual}" != "${expected}" ]; then
        echo "contain_feature('${feature}'): expected '${expected}' (rc=0), got '${actual}' (rc=${rc})" >&2
        exit 1
    fi
}

# Exact token filtering preserves feature names containing "comm" as a substring
assert_remove_comm "common" "common"
assert_remove_comm "hccl_comm,comm,comm_ops" "hccl_comm,comm_ops"
assert_remove_comm "dvpp,audio" "dvpp,audio"

# Repeated comm and consecutive/leading/trailing commas collapse completely
assert_remove_comm "comm" ""
assert_remove_comm "comm,comm,comm,comm,comm,comm" ""
assert_remove_comm "foo,comm,comm,bar" "foo,bar"
assert_remove_comm "foo,,,bar" "foo,bar"
assert_remove_comm ",comm,dvpp," "dvpp"
assert_remove_comm ",,," ""
assert_remove_comm "" ""

# End-to-end contain_feature assertions against filelist.csv
assert_contain_feature "common" "true"
assert_contain_feature "hccl_comm" "true"
assert_contain_feature "on" "false"
assert_contain_feature "comm" "false"
assert_contain_feature "comm,comm,comm,comm,comm,comm" "false"
assert_contain_feature "foo,comm,comm,bar" "false"
assert_contain_feature "foo,,,bar" "false"
assert_contain_feature "foo,comm,dvpp" "true"
assert_contain_feature "comm,audio" "true"

echo "PASS: common_func contain_feature and _remove_comm_feature regression"
