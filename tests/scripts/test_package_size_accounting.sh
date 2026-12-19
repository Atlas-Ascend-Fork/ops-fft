# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# checksum_value 的回归：--check_size 打包门禁按 limit.csv 的 KB 上限校验组件
# 产物体积。旧实现对 os.walk 每层目录执行 getsize 并计入总量——目录项的
# getsize 是文件系统元数据（ext4/xfs 上每目录 4096B，随文件系统而异），不是
# 包内容；目录越多虚高越大，真实内容未超限也报 "size exceeds maximum" 使打包
# 失败，且与符号链接文件的排除口径自相矛盾。修复后目录场景只累加其中非符号
# 链接常规文件的大小，常规文件路径直接实测，空目录/空文件体积为 0。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

if ! command -v python3 >/dev/null 2>&1; then
    echo "SKIP: python3 is required for the limit.csv size accounting regression"
    exit 0
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

python3 - "${repo_root}" "${tmp_dir}" <<'PYEOF'
import importlib.util
import os
import sys

repo_root, tmp_dir = sys.argv[1], sys.argv[2]
pkg_dir = os.path.join(repo_root, "scripts", "package")
if pkg_dir not in sys.path:
    sys.path.insert(0, pkg_dir)
spec = importlib.util.spec_from_file_location(
    "ops_fft_package_under_test", os.path.join(pkg_dir, "package.py"))
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


def limit_row(rel_path, limit_kb):
    # 列位与 processing_csv_file 契约一致：[1]=相对路径，[4]=KB 上限，共 8 列
    return ["component", rel_path, "x", "x", str(limit_kb), "chip", "product", "release"]


def scenario(name):
    root = os.path.join(tmp_dir, name)
    os.makedirs(root, exist_ok=True)
    return root


def write_file(root, rel_path, size_bytes):
    full = os.path.join(root, rel_path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "wb") as stream:
        stream.write(b"\0" * size_bytes)


# 红用例：10KiB 真实内容 + 30 层空子目录，限额 12KiB。修复前目录元数据被计入
# （本机 +4KB 起，ext4 上 30 层目录虚增 120KB 以上），误报超限。
root = scenario("dirs")
write_file(root, os.path.join("real", "data.bin"), 10 * 1024)
for i in range(30):
    os.makedirs(os.path.join(root, "real", "sub%02d" % i), exist_ok=True)
assert package.checksum_value(limit_row("real", 12), root), "directory metadata counted"

# 真实内容超限仍应拒绝
root = scenario("oversize")
write_file(root, os.path.join("real", "data.bin"), 200 * 1024)
assert not package.checksum_value(limit_row("real", 50), root), "oversized content passed"

# 空目录：内容为 0，应通过
root = scenario("empty")
os.makedirs(os.path.join(root, "emptydir"), exist_ok=True)
assert package.checksum_value(limit_row("emptydir", 1), root), "empty directory failed"

# 目标是常规文件时直接实测
root = scenario("single")
write_file(root, "single.bin", 5 * 1024)
assert package.checksum_value(limit_row("single.bin", 6), root), "file under limit failed"
assert not package.checksum_value(limit_row("single.bin", 4), root), "file over limit passed"

# 符号链接文件维持排除：树外 1MB 目标不计入限额
root = scenario("symlink")
outside = os.path.join(tmp_dir, "outside.bin")
with open(outside, "wb") as stream:
    stream.write(b"\0" * (1024 * 1024))
write_file(root, os.path.join("real", "data.bin"), 10 * 1024)
os.symlink(outside, os.path.join(root, "real", "link.bin"))
assert package.checksum_value(limit_row("real", 12), root), "symlink target counted"

print("checksum_value: 6 assertions passed (directory metadata and symlinks excluded)")
PYEOF

echo "test_package_size_accounting: PASS"
