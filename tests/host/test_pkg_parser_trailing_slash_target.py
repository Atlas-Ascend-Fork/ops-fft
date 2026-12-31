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
"""Verify get_dst_target and expand_dir normalize trailing slashes in manifest values."""

from functools import partial
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
from common.py import pkg_parser as PKG_PARSER  # noqa: E402


def test_get_dst_target_handles_trailing_slashes(tmp_path):
    """Trailing slashes must resolve to the named target rather than its parent dir."""
    env = PKG_PARSER.ParseEnv({}, None, str(tmp_path), str(tmp_path))
    expected = os.path.join(str(tmp_path), "pkg", "mydir")
    for value in ("mydir", "mydir/", "src/mydir/", "src/mydir//"):
        info = {"value": value, "dst_path": "pkg"}
        assert PKG_PARSER.get_dst_target(info, env) == expected


def test_expand_file_info_trailing_slash_isolates_target_directory(tmp_path):
    """Expanding a trailing-slash directory must not pull in sibling delivery files."""
    delivery = tmp_path / "delivery"
    (delivery / "pkg" / "mydir").mkdir(parents=True)
    (delivery / "pkg" / "mydir" / "inside.txt").write_text("ok", encoding="utf-8")
    (delivery / "pkg" / "unrelated.txt").write_text("sibling", encoding="utf-8")

    env = PKG_PARSER.ParseEnv({}, None, str(delivery), str(tmp_path))
    get_target = partial(PKG_PARSER.get_dst_target, env=env)

    for value in ("src/mydir/", "src/mydir//"):
        info = {"value": value, "src_path": "src", "dst_path": "pkg", "install_path": "opt"}
        parsed = PKG_PARSER.FileInfoParsedResult(info, [], [], [])
        expanded = PKG_PARSER.expand_file_info(parsed, use_move=False, get_dst_target_func=get_target)
        assert [entry["value"] for entry in expanded.expand_infos] == ["inside.txt"]
        assert [os.path.normpath(entry["install_path"]) for entry in expanded.expand_infos] == [
            os.path.normpath("opt/mydir")
        ]
        assert [os.path.normpath(entry["value"]) for entry in expanded.dir_infos] == [
            os.path.normpath("opt/mydir")
        ]


def test_need_expand_missing_trailing_slash_dir_returns_false(tmp_path):
    """A nonexistent trailing-slash directory must not match its existing parent dir."""
    delivery = tmp_path / "delivery"
    (delivery / "pkg").mkdir(parents=True)
    (delivery / "pkg" / "sibling.txt").write_text("sibling", encoding="utf-8")

    env = PKG_PARSER.ParseEnv({}, None, str(delivery), str(tmp_path))
    missing = {"value": "src/missing/", "src_path": "src", "dst_path": "pkg", "install_path": "opt"}
    assert not PKG_PARSER.need_expand(missing, partial(PKG_PARSER.get_dst_target, env=env))


@pytest.mark.parametrize("bad_value", ["", "/", "///", None])
def test_get_dst_target_and_expand_dir_reject_empty_target_name(tmp_path, bad_value):
    """Slash-only or empty target values must raise PackageError instead of walking dst_prefix."""
    env = PKG_PARSER.ParseEnv({}, None, str(tmp_path), str(tmp_path))
    info = {"value": bad_value, "dst_path": "pkg", "install_path": "opt"}
    with pytest.raises(PKG_PARSER.PackageError, match="Invalid target value"):
        PKG_PARSER.get_dst_target(info, env)
    with pytest.raises(PKG_PARSER.PackageError, match="Invalid target value"):
        PKG_PARSER.expand_dir(info, lambda _: str(tmp_path))
