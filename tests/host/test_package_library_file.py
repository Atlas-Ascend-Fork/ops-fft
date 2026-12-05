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


"""The installed library file must be the real library, not a dangling version symlink."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIBRARY_NAME = "libcann_ops_fft.so"


def read_text(relative_path):
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_ops_fft_target_is_not_versioned():
    # The package file list only ships LIBRARY_NAME; with VERSION/SOVERSION that name is a
    # symlink to libcann_ops_fft.so.1, whose target is not installed (dangling after install).
    cmake = read_text("CMakeLists.txt")
    match = re.search(
        r"set_target_properties\(\$\{OPS_FFT\} PROPERTIES(.*?)\n\)", cmake, re.S
    )
    assert match, "ops_fft target properties not found"
    properties = match.group(1)
    assert not re.search(r"^\s*(VERSION|SOVERSION)\b", properties, re.M), (
        "ops_fft must stay unversioned: the install list only ships " + LIBRARY_NAME
    )
    assert 'OUTPUT_NAME "cann_ops_fft"' in properties


def test_package_file_list_ships_the_library_name():
    manifest = ET.fromstring(read_text("scripts/package/module/ascend/OpsFft.xml"))
    shipped = [element.get("value") for element in manifest.iter("file")]
    assert shipped.count(LIBRARY_NAME) == 1
    leftovers = [
        name
        for name in shipped
        if name.startswith(LIBRARY_NAME) and name != LIBRARY_NAME
    ]
    assert leftovers == []


@pytest.mark.parametrize(
    "properties",
    [
        '    VERSION 9.0.0\n    SOVERSION 1\n    OUTPUT_NAME "cann_ops_fft"',
        '    SOVERSION 1\n    OUTPUT_NAME "cann_ops_fft"',
    ],
)
def test_versioned_properties_are_rejected(properties):
    assert re.search(r"^\s*(VERSION|SOVERSION)\b", properties, re.M)
