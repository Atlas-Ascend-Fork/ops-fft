# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# parse_package_info/parse_package_attr 的回归：Python 3.12 起对
# xml.etree.ElementTree.Element 做真值测试会触发 DeprecationWarning
# （"Testing an element's truth value will always return True in future
# versions"，未来版本恒为 True），-W error 场景直接抛错；旧实现
# `if not package_info_ele:` 对任何含 <package_info> 节点的真实打包配置
# 都会抛错。修复按 `is None` 判定，缺失元素与空 <package_info/> 仍得到
# 默认属性字典，且全程不触发告警。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

if ! command -v python3 >/dev/null 2>&1; then
    echo "SKIP: python3 is required for the package_info parsing regression"
    exit 0
fi

python3 -W error::DeprecationWarning - "${repo_root}" <<'PYEOF'
import sys
import xml.etree.ElementTree as ET
from argparse import Namespace

sys.path.insert(0, sys.argv[1] + "/scripts/package")

from common.py import pkg_parser


def parse(body):
    root = ET.fromstring("<config>" + body + "</config>")
    args = Namespace(chip_name=None, suffix=None, func_name=None)
    return pkg_parser.parse_package_attr(root, args)


assert parse("") == {"gen_version_info": True}
assert parse("<package_info/>") == {"gen_version_info": True}
body = "<package_info><suffix>run</suffix><parallel>t</parallel></package_info>"
assert parse(body) == {"gen_version_info": True, "suffix": "run", "parallel": True}
assert pkg_parser.parse_package_info(None) == {}
print("parse_package_info: 4 assertions passed (no DeprecationWarning)")
PYEOF

echo "test_pkg_parser_element_truthvalue: PASS"
