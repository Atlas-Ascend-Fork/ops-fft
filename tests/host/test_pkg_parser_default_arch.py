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


def test_duplicate_package_sections_do_not_drop_settings():
    import xml.etree.ElementTree as ET
    from argparse import Namespace

    import pytest

    root = ET.fromstring(
        "<root><package_info><parallel>true</parallel></package_info>"
        "<package_info><package_check>true</package_check></package_info></root>"
    )
    with pytest.raises(PKG_PARSER.PackageError, match="package_info"):
        PKG_PARSER.parse_package_attr(root, Namespace())
    root.remove(root[0])
    assert PKG_PARSER.parse_package_attr(root, Namespace())["package_check"]


def test_expand_wildcard_uses_literal_delivery_directory(tmp_path):
    delivery = tmp_path / "build[1]"
    for folder, filename in [(delivery, "expected.so"), (tmp_path / "build1", "other.so")]:
        (folder / "lib").mkdir(parents=True)
        (folder / "lib" / filename).touch()
    env = PKG_PARSER.ParseEnv({}, None, str(delivery), str(tmp_path))
    info = PKG_PARSER.FileInfoParsedResult({"value": "*.so", "dst_path": "lib"}, [], [], [])
    files = PKG_PARSER.expand_file_info_asterisk(info, env)
    assert [entry.file_info["value"] for entry in files] == ["expected.so"]


def test_wildcard_rename_requires_one_remaining_target(tmp_path):
    import pytest

    (tmp_path / "a.so").touch()
    (tmp_path / "b.so").touch()
    env = PKG_PARSER.ParseEnv({}, None, str(tmp_path), str(tmp_path))
    data = {"value": "*.so", "dst_path": "", "rename": "fft.so"}
    info = PKG_PARSER.FileInfoParsedResult(data, [], [], [])
    with pytest.raises(PKG_PARSER.PackageError, match="fft.so"):
        list(PKG_PARSER.expand_file_info_asterisk(info, env))
    data["exclude"] = "b.so"
    files = list(PKG_PARSER.expand_file_info_asterisk(info, env))
    assert [item.file_info["value"] for item in files] == ["a.so"]


def test_package_hash_uses_bounded_reads(monkeypatch):
    import hashlib
    import io

    class LimitedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            return super().read(size)

    for data in (b"", b"x" * (2 * 1024 * 1024) + b"tail"):
        reader = LimitedReader(data)
        monkeypatch.setattr(PKG_PARSER, "open", lambda *_, _reader=reader: _reader, raising=False)
        assert PKG_PARSER.make_hash("file") == hashlib.sha256(data).hexdigest()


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


def test_manifest_children_cannot_inherit_module_name_as_path(tmp_path):
    import xml.etree.ElementTree as ET

    import pytest

    opts = PKG_PARSER.ParseOption(os_arch="", pkg_version="", build_type="", package_check=False)
    env = PKG_PARSER.ParseEnv({}, opts, str(tmp_path), str(tmp_path))
    for tag, child, parse in (
        ("dir_info", "path", PKG_PARSER.parse_dir_info_elements),
        ("file_info", "file", PKG_PARSER.parse_file_info_elements),
    ):
        for attrs in ("", 'value="  "'):
            root = ET.fromstring(f'<root><{tag} value="ops_fft"><{child} {attrs}/></{tag}></root>')
            block = PKG_PARSER.make_loaded_block_element(root)
            with pytest.raises(PKG_PARSER.PackageError, match="value"):
                list(parse(block, {}, {}, env))


def test_directory_deduplication_preserves_install_scopes():
    runtime = {"value": "lib", "install_type": "run"}
    development = dict(runtime, install_type="devel")
    scoped = dict(runtime, chip={"950"}, feature={"fft"})
    entries = [development, runtime, scoped, runtime.copy()]
    assert PKG_PARSER.unique_infos(entries) == [development, runtime, scoped]


def test_expand_dir_rejects_partial_manifest(tmp_path, monkeypatch):
    import os

    import pytest

    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "fft.so").touch()
    info = {"value": "lib", "src_path": "src", "dst_path": "dst"}
    entries, _ = PKG_PARSER.expand_dir(info, lambda _: str(tmp_path))
    assert [entry["value"] for entry in entries] == ["fft.so"]
    scan = os.scandir

    def deny_nested(path):
        if path == str(nested):
            raise PermissionError("cannot scan nested")
        return scan(path)

    monkeypatch.setattr(os, "scandir", deny_nested)
    with pytest.raises(PKG_PARSER.PackageError, match="cannot scan nested"):
        PKG_PARSER.expand_dir(info, lambda _: str(tmp_path))


def test_explicit_false_preserves_directory_link(tmp_path, monkeypatch):
    target = str(tmp_path)
    monkeypatch.setattr(PKG_PARSER.os.path, "islink", lambda path: path == target)

    def expand(info):
        return PKG_PARSER.need_expand(info, lambda _: target)

    assert not expand({})
    assert expand({"dereference": "true"})
    assert not expand({"dereference": "false"})
    assert not expand({"dereference": "0"})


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


def test_environment_substitution_preserves_literal_replacement_values():
    env = {"VERSION_DIR": "dir-$(ARCH)", "ARCH": "x86_64", "EMPTY": None}
    replace = PKG_PARSER.replace_env
    assert replace(env, "$(VERSION_DIR)/$(ARCH)") == "dir-$(ARCH)/x86_64"
    assert replace(env, "$(ARCH)/$(VERSION_DIR)") == "x86_64/dir-$(ARCH)"
    assert replace(env, "$(EMPTY)$(FILE)") == "$(FILE)"


def test_version_directory_override_in_install_paths(tmp_path):
    cfg = _make_config(tmp_path, "x86_64")
    xml = cfg.read_text(encoding="utf-8").replace("$(TARGET_ENV)", "$(VERSION_DIR)")
    cfg.write_text(xml, encoding="utf-8")
    opts = PKG_PARSER.ParseOption(os_arch="", pkg_version="", build_type="", package_check=False)
    for override, expected in (("", "cann"), ("custom", "custom")):
        args = PKG_PARSER.Namespace(disable_multi_version=False, version_dir=override)
        parsed = PKG_PARSER.parse_xml_config(str(cfg), str(tmp_path), opts, args)
        assert parsed.dir_install_list[0]["value"] == f"{expected}/bin"
    args.disable_multi_version = True
    parsed = PKG_PARSER.parse_xml_config(str(cfg), str(tmp_path), opts, args)
    assert parsed.packer_config.fill_is_common_path is iter


def test_config_hash_tracks_the_delivered_file(tmp_path):
    import hashlib

    env = PKG_PARSER.ParseEnv({}, None, str(tmp_path), str(tmp_path))
    info = {"value": "raw.ini", "rename": "fft.ini", "dst_path": "", "configurable": "TRUE"}
    (tmp_path / "raw.ini").write_bytes(b"old")
    (tmp_path / "fft.ini").write_bytes(b"installed")
    result = PKG_PARSER.FileInfoParsedResult(info, [], [], [])
    assert PKG_PARSER.config_hash(result, env).file_info["hash"] == hashlib.sha256(b"installed").hexdigest()
    optional = dict(info, optional="true", rename="missing.ini")
    optional.pop("hash")
    assert "hash" not in PKG_PARSER.config_hash(result._replace(file_info=optional), env).file_info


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


def test_generated_fields_reject_conflicting_xml_values():
    import xml.etree.ElementTree as ET

    import pytest

    node = ET.fromstring("<generate_info><abi>1</abi><abi>2</abi></generate_info>")
    with pytest.raises(PKG_PARSER.PackageError, match="abi"):
        PKG_PARSER.extract_generate_info_content(node, {})
    node[1].text = "$(ABI)"
    result = PKG_PARSER.extract_generate_info_content(node, {"ABI": "1"})
    assert result["content"] == {"abi": "1"}


def test_read_version_info_with_utf8_bom(tmp_path):
    info = tmp_path / "version.info"
    info.write_text("Version=9.0.0\nversion_dir=cann\n", encoding="utf-8-sig")
    attrs = {"install_script": "script/install.sh"}
    assert PKG_PARSER.read_version_info(str(tmp_path), attrs) == ("9.0.0", "cann")


def test_read_version_info_rejects_misidentified_fields(tmp_path):
    import pytest

    info = tmp_path / "version.info"
    attrs = {"install_script": "script/install.sh"}
    for data in ("version_dir=cann\nVersion=9.0.0", "Version=9.0.0\ntimestamp=123",
                 "Version=9.0.0=extra\nversion_dir=cann"):
        info.write_text(data, encoding="utf-8")
        with pytest.raises(PKG_PARSER.VersionFormatNotMatch):
            PKG_PARSER.read_version_info(str(tmp_path), attrs)
    info.write_text("Version=9.0.0\nversion_dir=cann", encoding="utf-8")
    assert PKG_PARSER.read_version_info(str(tmp_path), attrs) == ("9.0.0", "cann")


def test_conflicting_package_checks_do_not_silently_disable_validation():
    import xml.etree.ElementTree as ET

    import pytest

    info = ET.fromstring("<package_info><package_check>true</package_check>"
                         "<package_check>false</package_check></package_info>")
    with pytest.raises(PKG_PARSER.PackageError, match="package_check"):
        PKG_PARSER.parse_package_info(info)
    info[1].text = "yes"
    assert PKG_PARSER.parse_package_info(info)["package_check"] is True


def test_package_tag_requires_a_real_timestamp():
    from argparse import Namespace

    import pytest

    for value in ("20260229_123456000", "20261201_240000000", "20261201_1200000001"):
        with pytest.raises(PKG_PARSER.PackageError):
            PKG_PARSER.get_timestamp(Namespace(tag=f"fft_{value}_release"))
    assert PKG_PARSER.get_timestamp(Namespace(tag="fft_20240229_235959999")) == "20240229_235959999"


def test_directory_link_to_ancestor_stops_expansion(tmp_path, monkeypatch):
    import os
    import pytest

    alias = tmp_path / "nested" / "back"
    alias.mkdir(parents=True)
    monkeypatch.setattr(os.path, "islink", lambda path: Path(path) == alias)
    monkeypatch.setattr(os.path, "samefile", lambda left, right: Path(left) == alias and Path(right) == tmp_path)
    with pytest.raises(PKG_PARSER.PackageError, match="Directory link cycle"):
        PKG_PARSER.expand_dir({"value": "lib", "dereference": "true"}, lambda _: str(tmp_path))


def test_indented_package_checks_stay_enabled():
    import xml.etree.ElementTree as ET

    info = ET.fromstring(
        "<package_info><package_check>\n  True\n</package_check>"
        "<check_features> YES </check_features><parallel> false </parallel></package_info>"
    )
    parsed = PKG_PARSER.parse_package_info(info)
    assert parsed == {"package_check": True, "check_features": True, "parallel": False}


def test_install_script_requires_a_file_name(tmp_path):
    import xml.etree.ElementTree as ET

    import pytest

    (tmp_path / "version.info").write_text("Version=9.0.0\nversion_dir=cann\n", encoding="utf-8")
    for path in ("", "script/", "script/."):
        node = ET.fromstring(f"<package_info><install_script>{path}</install_script></package_info>")
        with pytest.raises(PKG_PARSER.InstallScriptFormatError):
            PKG_PARSER.read_version_info(str(tmp_path), PKG_PARSER.parse_package_info(node))
    assert PKG_PARSER.read_version_info(str(tmp_path), {"install_script": "script/install.sh"}) == ("9.0.0", "cann")


def test_install_version_directory_stays_relative(tmp_path):
    import pytest

    cfg = _make_config(tmp_path, "x86_64")
    xml = cfg.read_text(encoding="utf-8").replace("$(TARGET_ENV)", "$(VERSION_DIR)")
    cfg.write_text(xml, encoding="utf-8")
    opts = PKG_PARSER.ParseOption(os_arch="", pkg_version="", build_type="", package_check=False)
    for override in ("../other", "/opt/sdk", "sdk/../../other", r"..\other", r"C:\sdk"):
        args = PKG_PARSER.Namespace(disable_multi_version=False, version_dir=override)
        with pytest.raises(PKG_PARSER.IllegalVersionDir, match="Invalid relative version directory"):
            PKG_PARSER.parse_xml_config(str(cfg), str(tmp_path), opts, args)


def test_wildcard_filename_cannot_split_inner_link(tmp_path):
    import pytest

    (tmp_path / "lib;extra.so").touch()
    env = PKG_PARSER.ParseEnv({}, None, str(tmp_path), str(tmp_path))
    data = {"value": "*.so", "dst_path": "", "pkg_inner_softlink": "lib/$(FILE)"}
    info = PKG_PARSER.FileInfoParsedResult(data, [], [], [])
    with pytest.raises(PKG_PARSER.PackageError, match="lib;extra.so"):
        list(PKG_PARSER.expand_file_info_asterisk(info, env))
    data["pkg_inner_softlink"] = "lib/a;lib/b"
    result = list(PKG_PARSER.expand_file_info_asterisk(info, env))
    assert result[0].file_info["pkg_inner_softlink"] == "lib/a;lib/b"


def test_invalid_boolean_cannot_disable_package_checks():
    import xml.etree.ElementTree as ET

    import pytest

    for field in ("package_check", "check_features", "parallel_limit"):
        node = ET.fromstring(f"<package_info><{field}>treu</{field}></package_info>")
        with pytest.raises(PKG_PARSER.PackageError, match=field):
            PKG_PARSER.parse_package_info(node)
        for value, expected in ((" TRUE ", True), ("no", False), ("1", True), ("0", False), (None, False)):
            node[0].text = value
            assert PKG_PARSER.parse_package_info(node)[field] is expected


def test_generated_fields_do_not_silently_truncate_nested_text():
    import xml.etree.ElementTree as ET

    import pytest

    node = ET.fromstring("<generate_info><arch>arm<variant>v8</variant>64</arch></generate_info>")
    with pytest.raises(PKG_PARSER.PackageError, match="arch"):
        PKG_PARSER.extract_generate_info_content(node, {})
    node = ET.fromstring("<generate_info><arch>$(ARCH)</arch></generate_info>")
    result = PKG_PARSER.extract_generate_info_content(node, {"ARCH": "aarch64"})
    assert result["content"]["arch"] == "aarch64"
