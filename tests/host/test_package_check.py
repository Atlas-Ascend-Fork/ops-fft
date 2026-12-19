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


"""Exercise the XML and CLI package checks through the real parser."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
SPEC = importlib.util.spec_from_file_location(
    "package_check_tool", ROOT / "scripts/package/package.py"
)
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


@pytest.mark.parametrize(
    "filename,guard",
    [("ops-fft.h", "OPS_FFT_H"), ("2d.h", "CANN_2D_H"), ("fft.h", "FFT_H")],
)
def test_version_header_uses_valid_macro_name(filename, guard):
    config = {"value": filename, "content": {"FFT_FEATURE": "1"}}
    lines = list(PACKAGE.generate_version_header_content(config))
    assert lines[:2] == [f"#ifndef {guard}", f"#define {guard}"]
    assert lines[-2] == f"#endif /* {guard} */"


@pytest.mark.parametrize("value", ["linux-x86_64 extra", "linux-aarch64 ", "linux\t-x86_64"])
def test_os_arch_rejects_whitespace(value):
    from common.py.pkg_parser import ParseOsArchError, parse_os_arch

    with pytest.raises(ParseOsArchError):
        parse_os_arch(value)


@pytest.mark.parametrize("empty_file", [True, False])
def test_size_check_handles_missing_csv_content(tmp_path, monkeypatch, empty_file):
    monkeypatch.setattr(PACKAGE, "CONFIG_SCRIPT_PATH", str(tmp_path))
    config = tmp_path / "common" / "limit.csv"
    config.parent.mkdir()
    release = tmp_path / "product" / "fft"
    release.mkdir(parents=True)
    (release / "large").write_bytes(b"x" * 1025)
    rows = (
        "name,path,a,b,max,chip,product,type\n"
        "fft,,,,1,soc,product,release\n"
        "fft,large,,,1,soc,product,release\n"
    )
    config.write_text("" if empty_file else rows, encoding="utf-8")
    result = PACKAGE.processing_csv_file(str(release), "fft", "soc", "release")
    assert result == (([], True) if empty_file else (["large"], False))


@pytest.mark.parametrize(
    "xml_check,cli_check",
    [
        pytest.param(True, False, id="xml-only"),
        pytest.param(False, True, id="cli-only"),
        pytest.param(False, False, id="both-off"),
    ],
)
def test_directory_check_uses_xml_or_cli(tmp_path, monkeypatch, xml_check, cli_check):
    config = tmp_path / "package.xml"
    config.write_text(
        f"""<config>
          <package_info>
            <suffix>run</suffix>
            <install_script>script/install.sh</install_script>
            <package_check>{str(xml_check).lower()}</package_check>
          </package_info>
          <dir_info value="directories"><path value="data*"/></dir_info>
        </config>""",
        encoding="utf-8",
    )
    (tmp_path / "version.info").write_text(
        "Version=9.0.0\nversion_dir=cann\n", encoding="utf-8"
    )
    argv = ["package.py", "--os_arch=linux-aarch64"]
    if cli_check:
        argv.append("--package-check")
    monkeypatch.setattr(sys, "argv", argv)
    args = PACKAGE.args_parse()
    options = PACKAGE.make_parse_option(args)
    if xml_check or cli_check:
        with pytest.raises(PACKAGE.ContainAsteriskError) as error:
            PACKAGE.parse_xml_config(str(config), str(tmp_path), options, args)
        assert error.value.value == "data*"
    else:
        parsed = PACKAGE.parse_xml_config(str(config), str(tmp_path), options, args)
        assert parsed.dir_install_list[0]["value"] == "data*"
