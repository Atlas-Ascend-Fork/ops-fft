#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Check package directory coverage against release-relative manifest entries."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
SPEC = importlib.util.spec_from_file_location(
    "package_manifest_tool", ROOT / "scripts/package/package.py"
)
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


def test_top_level_allowance_does_not_cover_nested_namesake(tmp_path):
    release = tmp_path / "release"
    nested = release / "plugins" / "lib"
    nested.mkdir(parents=True)
    (nested / "extra.so").touch()
    (release / "lib").mkdir()
    (release / "lib" / "listed.so").touch()
    root = str(release) + "/"
    assert not PACKAGE.check_add_dir(root, str(release), ["lib"])
    assert PACKAGE.check_add_dir(root, str(release), ["lib", "plugins/lib"])
