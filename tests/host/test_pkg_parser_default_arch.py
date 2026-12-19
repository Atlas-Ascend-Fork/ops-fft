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
"""Verify default_arch derives TARGET_ENV when --os_arch is omitted (#688)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
from common.py import pkg_parser as PKG_PARSER  # noqa: E402


def _make_config(tmp_path: Path, default_arch: str) -> Path:
    arch_tag = f"\n            <default_arch>{default_arch}</default_arch>" if default_arch else ""
    cfg = tmp_path / f"package_{default_arch or 'none'}.xml"
    cfg.write_text(
        f"""<config>
          <package_info>
            <suffix>run</suffix>
            <install_script>script/install.sh</install_script>{arch_tag}
          </package_info>
          <dir_info value="directories">
            <path value="$(TARGET_ENV)/bin"/>
          </dir_info>
        </config>""",
        encoding="utf-8",
    )
    (tmp_path / "version.info").write_text(
        "Version=9.0.0\nversion_dir=cann\n", encoding="utf-8"
    )
    return cfg


def test_default_arch_derives_target_env_when_os_arch_empty(tmp_path):
    pkg_attr = {"default_arch": "x86_64"}
    env = PKG_PARSER.parse_env_dict("", pkg_attr, "9.0.0", "cann", "20260101")
    assert env["ARCH"] == "x86_64"
    assert env["TARGET_ENV"] == "x86_64-linux"
    assert PKG_PARSER.replace_env(env, "$(TARGET_ENV)/lib64") == "x86_64-linux/lib64"

    cfg = _make_config(tmp_path, "x86_64")
    opts = PKG_PARSER.ParseOption(
        os_arch="", pkg_version="9.0.0", build_type="", package_check=False
    )
    parsed = PKG_PARSER.parse_xml_config(
        str(cfg), str(tmp_path), opts, PKG_PARSER.Namespace(disable_multi_version=False)
    )
    assert parsed.package_attr["default_arch"] == "x86_64"
    assert parsed.packer_config.fill_is_common_path.keywords["target_env"] == "x86_64-linux"


def test_explicit_os_arch_overrides_default_arch(tmp_path):
    pkg_attr = {"default_arch": "x86_64"}
    env = PKG_PARSER.parse_env_dict(
        "linux-aarch64", pkg_attr, "9.0.0", "cann", "20260101"
    )
    assert env["ARCH"] == "aarch64"
    assert env["TARGET_ENV"] == "aarch64-linux"


def test_missing_both_keeps_placeholder_target_env(tmp_path):
    env = PKG_PARSER.parse_env_dict(
        "", {}, "9.0.0", "cann", "20260101"
    )
    assert env["TARGET_ENV"] == "$(TARGET_ENV)"
