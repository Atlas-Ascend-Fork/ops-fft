# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the Host test hook triggered by every file its tests consume."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".pre-commit-config.yaml"
HOOK_ID = "fft-comparison-host-tests"
# tests/host 与 tests/python 的用例直接读取/导入/编译的仓库文件（改动它们必须触发该 hook）
CONSUMED = [
    "tests/test_common.h",
    "tests/test_common.cpp",
    "tests/all_tests.cpp.in",
    "cmake/func.cmake",
    "version.cmake",
    "scripts/check_build_dependencies.py",
    "scripts/package/package.py",
    "scripts/package/common/py/packer.py",
    "scripts/package/ops_fft/ops_fft.xml",
    "src/fft2_d/tests/fft2_d_data/gen_data.py",
    "docs/zh/API_Reference/FFT_1D.md",
]


def hook_files_pattern():
    """Return the files regex of the Host test hook, read line by line."""
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    inside = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- id:"):
            inside = stripped == "- id: " + HOOK_ID
        elif inside and stripped.startswith("files:"):
            return stripped.split("files:", 1)[1].strip()
    raise AssertionError(HOOK_ID + " hook or its files regex is missing")


def test_hook_pattern_matches_consumed_files():
    pattern = hook_files_pattern()
    unanchored = []
    for relative in CONSUMED:
        if (ROOT / relative).exists() and re.search(pattern, relative) is None:
            unanchored.append(relative)
    assert unanchored == [], "changes to these files do not trigger %s: %s" % (
        HOOK_ID,
        unanchored,
    )
