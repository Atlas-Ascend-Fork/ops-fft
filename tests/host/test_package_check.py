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


@pytest.mark.parametrize("separator", [",", "\n", "\r"])
def test_filelist_rejects_paths_that_shift_installer_fields(separator):
    from common.py.filelist import FileItem, FilelistError, file_item_to_string

    item = FileItem("fft", "copy", "lib", "lib/a.so", "N", "755", "root", "all",
                    [], set(), "N", "N", "NA", "NA", [], set(), False)
    assert len(file_item_to_string(item).split(",")) == 16
    with pytest.raises(FilelistError, match="column 4"):
        file_item_to_string(item._replace(relative_install_path=f"lib/a{separator}b.so"))


@pytest.mark.parametrize(
    "filename,guard",
    [("ops-fft.h", "OPS_FFT_H"), ("2d.h", "CANN_2D_H"), ("fft.h", "FFT_H")],
)
def test_version_header_uses_valid_macro_name(filename, guard):
    config = {"value": filename, "content": {"FFT_FEATURE": "1"}}
    lines = list(PACKAGE.generate_version_header_content(config))
    assert lines[:2] == [f"#ifndef {guard}", f"#define {guard}"]
    assert lines[-2] == f"#endif /* {guard} */"


@pytest.mark.parametrize("key", ["bad\nkey", "bad\rkey", "bad\x00key"])
def test_info_key_cannot_create_extra_package_field(key):
    with pytest.raises(ValueError, match="Invalid package info field name"):
        PACKAGE.generate_info_content({"content": {key: "value"}}, "")


@pytest.mark.parametrize("separator", ["\n", "\r", "\r\n"])
def test_info_value_cannot_create_extra_toolchain_field(separator):
    config = {"content": {"name": f"fft{separator}toolchain=gcc"}}
    with pytest.raises(ValueError, match="name"):
        PACKAGE.generate_info_content(config, "llvm")
    config["content"]["name"] = "fft=1"
    assert PACKAGE.generate_info_content(config, "llvm") == ["name=fft=1", "toolchain=llvm"]


def test_move_requires_destination_directory():
    from common.py.filelist import FileItem, get_missing_dir_set

    item = FileItem("fft", "move", "src/lib.so", "lib/fft.so", "N", "755", "root", "all",
                    [], set(), "N", "N", "NA", "NA", [], set(), False)
    assert get_missing_dir_set([item]) == {"lib"}
    directory = item._replace(operation="mkdir", relative_install_path="lib", is_dir=True)
    assert get_missing_dir_set([directory, item]) == set()


@pytest.mark.parametrize("second", ["./fft.info", "fft.info/nested.h"])
def test_conflicting_generated_files_leave_existing_output_intact(tmp_path, monkeypatch, second):
    from types import SimpleNamespace

    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    build = tmp_path / "build"
    build.mkdir()
    output = build / "fft.info"
    output.write_bytes(b"previous")
    items = [{"value": "fft.info", "content": {"arch": "arm"}},
             {"value": second, "content": {"arch": "x86"}}]
    config = SimpleNamespace(default_config={}, generate_infos=items)
    args = SimpleNamespace(check_size="False", pkg_output_dir="")
    monkeypatch.setattr(PACKAGE, "get_compress_cmd", lambda *_: "fft.run")
    option = SimpleNamespace(ext_name="")
    result = PACKAGE.execute_repack_process(config, str(tmp_path), args, None, option)
    assert result == PACKAGE.FAIL
    assert output.read_bytes() == b"previous"


def test_repack_without_options_drops_previous_installer_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    (tmp_path / "build").mkdir()
    settings = tmp_path / "build/config.inc"
    PACKAGE.generate_config_inc({})
    assert not settings.exists()
    PACKAGE.generate_config_inc({"parallel": True, "use_move": True})
    assert "USE_MOVE=true" in settings.read_text(encoding="utf-8")
    PACKAGE.generate_config_inc({})
    content = settings.read_text(encoding="utf-8")
    assert "PARALLEL=" not in content and "USE_MOVE=" not in content


@pytest.mark.parametrize("value", ["linux-x86_64 extra", "linux-aarch64 ", "linux\t-x86_64"])
def test_os_arch_rejects_whitespace(value):
    from common.py.pkg_parser import ParseOsArchError, parse_os_arch

    with pytest.raises(ParseOsArchError):
        parse_os_arch(value)


@pytest.mark.parametrize("version", [
    "9.0.1_0", "9. 1.0", "9.0.２", "9.0.0-rc1_0", "9.0.0-rc１", "9.0.0-rc.1_0", "9.0.0-rc.１",
])
def test_version_header_rejects_non_ascii_decimal_fields(version):
    from common.py.pkg_parser import IllegalVersionDir, render_semver

    with pytest.raises(IllegalVersionDir):
        dict(render_semver("FFT", version))


@pytest.mark.parametrize(
    "version",
    [
        "9.0.0-",
        "9.0.0.",
        "9.0.0-+123",
        "9.0.0-.",
        "9.0.0-.1",
        "9.0.0-rc.",
        "9.0.0-rc..1",
        '9.0.0-rc"x',
        '9.0.0-rc"1.0',
        "9.0.0-rc\n#error",
        "9.0.0-rc\n#error.1",
        "9.0.0-rc .1",
        "9.0.0-rc\\x.1",
    ],
)
def test_version_header_rejects_empty_prerelease(version):
    from common.py.pkg_parser import IllegalVersionDir, render_semver

    with pytest.raises(IllegalVersionDir):
        next(render_semver("FFT", version))


@pytest.mark.parametrize("version", ["9.0.100", "9.100.0", "9.1.101-rc.1"])
def test_version_header_rejects_overlapping_numeric_fields(version):
    from common.py.pkg_parser import IllegalVersionDir, render_semver

    with pytest.raises(IllegalVersionDir, match="VERSION_NUM"):
        dict(render_semver("FFT", version))
    fields = dict(render_semver("FFT", "9.99.99"))
    assert fields["FFT_MINOR"] == fields["FFT_PATCH"] == "99"


def test_selected_chip_and_feature_must_share_a_parent_directory():
    from common.py.filelist import FileItem, check_filelist_features

    folder = FileItem("fft", "mkdir", "NA", "lib", "N", "755", "root", "all",
                      [], {"fft"}, "N", "N", "NA", "NA", [], {"a"}, True)
    other = folder._replace(feature={"other"}, chip={"b"})
    library = folder._replace(operation="copy", relative_install_path="lib/fft.so",
                              chip={"b"}, is_dir=False)
    assert check_filelist_features([folder, other, library])
    shared = folder._replace(feature=set(), chip=set())
    assert not check_filelist_features([shared, library])


def test_feature_validation_includes_unrestricted_directories():
    from common.py.filelist import FileItem, check_features_in_filelist

    directory = FileItem("fft", "mkdir", "NA", "lib", "N", "755", "root", "all",
                         [], set(), "N", "N", "NA", "NA", [], set(), True)
    library = directory._replace(operation="copy", relative_install_path="lib/fft.so",
                                 feature={"fft"}, is_dir=False)
    assert not check_features_in_filelist({"fft", "comm"}, [directory, library])
    other = directory._replace(feature={"other"})
    assert check_features_in_filelist({"fft", "comm"}, [other, library]) == {"lib"}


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


@pytest.mark.parametrize("entry", ["./lib", "lib//", "lib/./fft.so"])
def test_size_manifest_matches_equivalent_relative_paths(tmp_path, monkeypatch, entry):
    monkeypatch.setattr(PACKAGE, "CONFIG_SCRIPT_PATH", str(tmp_path))
    config = tmp_path / "common" / "limit.csv"
    config.parent.mkdir()
    config.write_text(f"name,path,a,b,max,chip,product,type\nfft,{entry},,,1,soc,product,release\n",
                      encoding="utf-8")
    release = tmp_path / "product" / "fft"
    (release / "lib").mkdir(parents=True)
    (release / "lib" / "fft.so").write_bytes(b"x")
    paths, ok = PACKAGE.processing_csv_file(str(release), "fft", "soc", "release")
    assert ok and PACKAGE.check_add_dir(str(release), str(release), paths)
    (release / "extra.so").touch()
    assert not PACKAGE.check_add_dir(str(release), str(release), paths)


def test_size_budget_matches_release_directory_with_trailing_separator(tmp_path, monkeypatch):
    monkeypatch.setattr(PACKAGE, "CONFIG_SCRIPT_PATH", str(tmp_path))
    config = tmp_path / "common" / "limit.csv"
    config.parent.mkdir()
    config.write_text("name,path,a,b,max,chip,product,type\nfft,lib,,,1,soc,product,release\n",
                      encoding="utf-8")
    release = tmp_path / "product" / "fft"
    release.mkdir(parents=True)
    (release / "lib").write_bytes(b"x" * 1025)
    for directory in (str(release), f"{release}/"):
        assert PACKAGE.processing_csv_file(directory, "fft", "soc", "release") == (["lib"], False)


def test_unknown_generator_preserves_header(tmp_path, monkeypatch):
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    header = tmp_path / "build" / "fft.h"
    header.parent.mkdir()
    header.write_bytes(b"original")
    config = {"generator": "version_heder", "value": "fft.h", "content": {"FFT": "1"}}
    with pytest.raises(ValueError, match="version_heder"):
        PACKAGE.generate_customized_file(config, "")
    assert header.read_bytes() == b"original"


def test_size_check_fails_when_subdirectory_cannot_be_scanned(tmp_path, monkeypatch):
    import os

    nested = tmp_path / "lib" / "nested"
    nested.mkdir(parents=True)
    (nested / "large").write_bytes(b"x" * 1025)
    scan = os.scandir

    def deny_nested(path):
        if Path(path) == nested:
            raise PermissionError("cannot scan nested")
        return scan(path)

    monkeypatch.setattr(os, "scandir", deny_nested)
    assert not PACKAGE.checksum_value(["fft", "lib", "", "", "1", "soc", "product"], str(tmp_path))


@pytest.mark.parametrize("content,duplicate", [
    ({"FFT_VERSION": "9.0.0", "FFT_MAJOR": "8"}, "FFT_MAJOR"),
    ({"FFT_MAJOR": "8", "FFT_VERSION": "9.0.0"}, "FFT_MAJOR"),
    ({"FFT_H": "1"}, "FFT_H"),
])
def test_version_header_rejects_macro_name_collisions(content, duplicate):
    config = {"value": "fft.h", "content": content}
    with pytest.raises(ValueError, match=duplicate):
        list(PACKAGE.generate_version_header_content(config))


@pytest.mark.parametrize("value", ["linux-", "linux8.2.", "linux--x86_64", "linux.-"])
def test_explicit_arch_separator_requires_arch(value):
    from common.py.pkg_parser import ParseOsArchError, parse_os_arch

    with pytest.raises(ParseOsArchError):
        parse_os_arch(value)
    assert parse_os_arch("linux")[2] == "aarch64"
    assert parse_os_arch("linux8.2-x86_64")[2] == "x86_64"


def test_llvm_package_emits_one_toolchain_field():
    config = {"content": {"name": "fft"}}
    expected = ["name=fft", "toolchain=llvm"]
    assert PACKAGE.generate_info_content(config, "llvm") == expected
    assert config["content"] == {"name": "fft"}
    config["content"]["toolchain"] = "llvm"
    assert PACKAGE.generate_info_content(config, "llvm") == expected
    config["content"]["toolchain"] = "gcc"
    with pytest.raises(ValueError, match="toolchain"):
        PACKAGE.generate_info_content(config, "llvm")
    assert PACKAGE.generate_info_content(config, "") == ["name=fft", "toolchain=gcc"]
    assert PACKAGE.generate_info_content(config, None) == ["name=fft", "toolchain=gcc"]


def test_path_conflict_preserves_previous_manifest(tmp_path, monkeypatch):
    from types import SimpleNamespace

    output = tmp_path / "filelist.csv"
    output.write_bytes(b"previous")
    entry = {"value": "fft.so", "install_path": "lib", "pkg_inner_softlink": "lib/fft.so"}
    config = SimpleNamespace(package_content_list=[entry], move_content_list=[], generate_infos=[],
                             package_attr={})
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    monkeypatch.setattr(PACKAGE, "DELIVERY_PATH", ".")
    monkeypatch.setattr(PACKAGE, "get_pkg_xml_relative_path", lambda _: "test.xml")
    monkeypatch.setattr(PACKAGE, "make_parse_option", lambda _: None)
    monkeypatch.setattr(PACKAGE, "parse_xml_config", lambda *_: config)
    monkeypatch.setattr(PACKAGE, "generate_filelist_file_by_xml_config", lambda *_: output.write_bytes(b"new"))
    monkeypatch.setattr(PACKAGE, "PackageOption", lambda *args, **kwargs: None)
    monkeypatch.setattr(PACKAGE, "PackageName", lambda *_: None)
    config.version = "9.0"
    args = SimpleNamespace(independent_pkg=False, os_arch="", package_suffix="", not_in_name="",
                           pkg_version="", ext_name="", chip_name="", func_name="", version_dir="",
                           disable_multi_version=False, suffix="")
    assert PACKAGE.main(main_args=args) == PACKAGE.FAIL
    assert output.read_bytes() == b"previous"


def test_package_conflict_uses_installed_name_and_each_link():
    from types import SimpleNamespace

    target = {"value": "raw.so", "rename": "fft.so", "install_path": "lib"}
    links = {"value": "other.so", "install_path": "bin", "pkg_inner_softlink": "lib/alias;lib/./fft.so"}
    config = SimpleNamespace(package_content_list=[target, links], move_content_list=[], generate_infos=[])
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.FAIL
    links["pkg_inner_softlink"] = "lib/raw.so"
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.SUCCESS


@pytest.mark.parametrize("group", ["move_content_list", "generate_infos"])
def test_link_conflicts_across_install_operations(group):
    from types import SimpleNamespace

    link = {"value": "x", "install_path": "lib", "pkg_inner_softlink": "version.info"}
    config = SimpleNamespace(package_content_list=[link], move_content_list=[], generate_infos=[])
    getattr(config, group).append({"value": "version.info", "install_path": ""})
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.FAIL
    link["pkg_inner_softlink"] = "other.info"
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.SUCCESS


def test_optional_file_conflicts_only_when_delivered(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    monkeypatch.setattr(PACKAGE, "DELIVERY_PATH", "release")
    archive = tmp_path / "release/lib/fft.so"
    archive.parent.mkdir(parents=True)
    target = {"value": "raw.so", "rename": "fft.so", "install_path": "lib", "dst_path": "lib", "optional": "true"}
    link = {"value": "other.so", "install_path": "bin", "pkg_inner_softlink": "lib/fft.so"}
    config = SimpleNamespace(package_content_list=[link], move_content_list=[target], generate_infos=[])
    assert list(PACKAGE.parse_install_info([target], "move", [])) == []
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.SUCCESS
    archive.touch()
    assert PACKAGE.check_path_is_conflict(config) == PACKAGE.FAIL


def test_package_name_empty_logs_resolved_xml_path(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from common.py.utils import pkg_utils

    logged = []
    config = SimpleNamespace(
        package_content_list=[], move_content_list=[], generate_infos=[], package_attr={}
    )
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    monkeypatch.setattr(PACKAGE, "DELIVERY_PATH", ".")
    monkeypatch.setattr(pkg_utils, "TOP_SOURCE_DIR", str(tmp_path))
    monkeypatch.setattr(PACKAGE, "get_pkg_xml_relative_path", lambda _: "cfg/pkg.xml")
    monkeypatch.setattr(PACKAGE, "make_parse_option", lambda _: None)
    monkeypatch.setattr(PACKAGE, "parse_xml_config", lambda *_: config)
    monkeypatch.setattr(PACKAGE, "check_path_is_conflict", lambda *_: PACKAGE.SUCCESS)

    def _raise_empty(*_args, **_kwargs):
        raise PACKAGE.PackageNameEmptyError()

    monkeypatch.setattr(PACKAGE, "generate_filelist_file_by_xml_config", _raise_empty)
    monkeypatch.setattr(PACKAGE.CommLog, "cilog_error", lambda msg, *_: logged.append(msg))
    args = SimpleNamespace(pkg_version="")
    assert PACKAGE.main(main_args=args) == PACKAGE.FAIL
    expected_xml = os.path.join(str(tmp_path), "cfg/pkg.xml")
    assert any(expected_xml in msg for msg in logged), logged


def test_version_header_widens_before_signed_int_overflow():
    from common.py.pkg_parser import IllegalVersionDir, render_semver

    normal = dict(render_semver("FFT", "214.74.83"))["FFT_VERSION_NUM"]
    assert "LL" not in normal
    for version in ("214.74.84", "214.75.0", "215.0.0-rc.1"):
        expression = dict(render_semver("FFT", version))["FFT_VERSION_NUM"]
        assert "10000000LL" in expression
    with pytest.raises(IllegalVersionDir, match="VERSION_NUM"):
        dict(render_semver("FFT", "922337203686.0.0"))


def test_filelist_encoding_failure_preserves_last_manifest(tmp_path, monkeypatch):
    from common.py import filelist

    build = tmp_path / "build"
    build.mkdir()
    target = build / "filelist.csv"
    target.write_bytes(b"previous")
    monkeypatch.setattr(filelist, "TOP_DIR", str(tmp_path))
    monkeypatch.setattr(filelist, "file_item_to_string", lambda item: "lib/\udcff.so")
    with pytest.raises(UnicodeError):
        filelist.generate_filelist([object()], target.name)
    assert target.read_bytes() == b"previous"
    assert list(build.iterdir()) == [target]
    filelist.generate_filelist([], target.name)
    assert target.read_text(encoding="utf-8") == filelist.get_filelist_header_string() + "\n"


def test_size_check_matches_padded_selectors_under_root_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(PACKAGE, "CONFIG_SCRIPT_PATH", str(tmp_path))
    config = tmp_path / "common" / "limit.csv"
    config.parent.mkdir()
    release = tmp_path / "product" / "fft"
    release.mkdir(parents=True)
    (release / "large lib").write_bytes(b"x" * 1025)
    config.write_text(
        "name,path,a,b,max,chip,product,type\n"
        "fft,.,,,10,soc,product,release\n"
        "fft ,large lib,,,1, soc,product , Release \n",
        encoding="utf-8",
    )
    assert PACKAGE.processing_csv_file(str(release), "fft", "soc", "release") == ([".", "large lib"], False)


def test_expanded_delete_rows_do_not_own_parent_links(tmp_path):
    from common.py.pkg_parser import expand_dir

    (tmp_path / "a.so").touch()
    (tmp_path / "b.so").touch()
    parent = {"value": "lib", "src_path": "src", "dst_path": "dst", "install_path": "fft",
              "install_softlink": "latest/lib", "pkg_inner_softlink": "current/lib",
              "chip": set(), "feature": set()}
    children, _ = expand_dir(parent, lambda _: str(tmp_path))
    rows = list(PACKAGE.parse_install_info(children, "del", []))
    assert len(rows) == 2
    for row in rows:
        assert row.softlink == ["NA"]
        assert row.pkg_inner_softlink == ["NA"]
    original, = PACKAGE.parse_install_info([parent], "copy", [])
    assert original.softlink == ["latest/lib"]
    assert original.pkg_inner_softlink == ["current/lib"]


@pytest.mark.parametrize("existing_file", [False, True])
def test_independent_manifest_requires_a_script_directory(tmp_path, monkeypatch, existing_file):
    from types import SimpleNamespace

    target = tmp_path / "share/info/fft/script"
    target.parent.mkdir(parents=True)
    if existing_file:
        target.write_bytes(b"previous")
    args = SimpleNamespace(independent_pkg=True, pkg_name="fft", pkg_output_dir=str(tmp_path))
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    monkeypatch.setattr(PACKAGE, "DELIVERY_PATH", ".")
    monkeypatch.setattr(
        PACKAGE, "get_pkg_xml_relative_path", lambda _: pytest.fail("invalid output tree")
    )
    assert PACKAGE.main("fft", main_args=args) == PACKAGE.FAIL
    if existing_file:
        assert target.read_bytes() == b"previous"
    else:
        assert not target.exists()
