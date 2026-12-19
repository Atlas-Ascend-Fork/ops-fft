# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -eo pipefail

# migrate_conf_files_from_latest_to_version（manager_func.sh）latest/conf 迁移回归测试，
# 以下契约被回退时必须变红：
# 原迁移用 mv -f "${latest_conf_path}"/* —— * glob 不匹配隐藏文件/目录；迁移后
# remove_dir_icp（rm -fr）整体删除 latest/conf，未迁移的隐藏条目（用户点文件、
# .git 等）在升级安装时被静默销毁。迁移必须覆盖目录内全部条目（含隐藏条目）；
# 空目录、latest/conf 为符号链接、latest/conf 不存在三种场景的行为保持不变。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
. "${repo_root}/scripts/package/common/sh/common_func_v2.inc"
. "${repo_root}/scripts/package/common/sh/common_func.inc"

# foreach_filelist 仅做目录权限/模式准备，与迁移 glob 路径正交；
# 沿用 test_latest_manager_paths.sh 的 stub 先例置为空操作，聚焦迁移本身。
foreach_filelist() { return 0; }

. "${repo_root}/scripts/package/latest_manager/scripts/manager_func.sh"

root=$(mktemp -d)
trap 'rm -rf -- "${root}"' EXIT

migrate_case() {
    local inst="$1"
    rc=0
    migrate_conf_files_from_latest_to_version "full" "${inst}" "8.0.0" "latest" \
        "${root}/filelist.csv" "all n all" || rc=$?
    [ "${rc}" -eq 0 ] || { echo "FAIL: migrate rc=${rc} (inst=${inst})"; exit 1; }
}

# ---- 核心：隐藏文件/隐藏目录必须随迁，不得被后续删除销毁 ----
inst="${root}/install"
mkdir -p "${inst}/latest/conf/.hiddendir" "${inst}/latest/conf/sub" "${inst}/8.0.0/conf"
printf 'visible-data\n' > "${inst}/latest/conf/visible.conf"
printf 'hidden-data\n' > "${inst}/latest/conf/.hidden_cfg"
printf 'nested\n' > "${inst}/latest/conf/.hiddendir/inner"
printf 'sub-data\n' > "${inst}/latest/conf/sub/file"

migrate_case "${inst}"
[ ! -e "${inst}/latest/conf" ] || { echo "FAIL: latest/conf 迁移后未被移除"; exit 1; }
for expect in visible.conf .hidden_cfg sub/file .hiddendir/inner; do
    [ -f "${inst}/8.0.0/conf/${expect}" ] || {
        echo "FAIL: 8.0.0/conf/${expect} 缺失（隐藏条目在迁移中被销毁?）"
        exit 1
    }
done
[ "$(cat "${inst}/8.0.0/conf/.hidden_cfg")" = "hidden-data" ] || {
    echo "FAIL: 迁移后的 .hidden_cfg 内容不符"
    exit 1
}

# ---- 空 latest/conf：无数据可迁，目录仍被清理，rc=0 ----
inst2="${root}/install2"
mkdir -p "${inst2}/latest/conf" "${inst2}/8.0.0/conf"
migrate_case "${inst2}"
[ ! -e "${inst2}/latest/conf" ] || { echo "FAIL: 空 latest/conf 未被移除"; exit 1; }

# ---- latest/conf 为符号链接：守卫原样跳过，链接与目标数据均不动 ----
inst3="${root}/install3"
mkdir -p "${inst3}/latest" "${inst3}/8.0.0/conf" "${root}/realconf"
printf 'keep\n' > "${root}/realconf/data"
ln -s "${root}/realconf" "${inst3}/latest/conf"
migrate_case "${inst3}"
[ -L "${inst3}/latest/conf" ] || { echo "FAIL: latest/conf 符号链接被消费"; exit 1; }
[ -f "${root}/realconf/data" ] || { echo "FAIL: 符号链接目标数据丢失"; exit 1; }

# ---- latest/conf 不存在：空操作，rc=0 ----
inst4="${root}/install4"
mkdir -p "${inst4}/8.0.0/conf"
migrate_case "${inst4}"
[ ! -e "${inst4}/latest" ] || { echo "FAIL: 不存在场景创建了意外目录"; exit 1; }

echo "test_migrate_conf_dotfiles: PASS"
