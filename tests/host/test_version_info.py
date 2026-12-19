# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for Version ordering and unbounded Interval sort keys."""

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import pytest

PY_DIR = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "package"
    / "common"
    / "py"
)


def _load_version_info():
    """Load version_info under a unique package name to avoid pytest's py."""
    pkg_name = "_ops_fft_common_py"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
        pkg_spec.submodule_search_locations = [str(PY_DIR)]
        pkg = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg
    mod_name = f"{pkg_name}.version_info"
    spec = importlib.util.spec_from_file_location(mod_name, PY_DIR / "version_info.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


vi = _load_version_info()


def test_version_lt_handles_mixed_numeric_and_alpha_segments():
    """数字段与字母段混合比较不再抛出 TypeError，且纯数字保持数值顺序。"""
    versions = [
        vi.Version("8.0.10"),
        vi.Version("8.0.RC1"),
        vi.Version("8.0.2"),
    ]
    ordered = sorted(versions)
    assert ordered == [vi.Version("8.0.RC1"), vi.Version("8.0.2"), vi.Version("8.0.10")]


def test_version_lt_returns_not_implemented_on_mismatched_type():
    """与非 Version 对象比较应触发 TypeError，而非恒返回 True。"""
    with pytest.raises(TypeError):
        _ = vi.Version("8.0.1") < "8.0.2"
    with pytest.raises(TypeError):
        _ = vi.Version("8.0.1") < 123


def test_require_sort_versions_handles_unbounded_interval():
    """无界区间 (,) 参与排序不再因 item.high 为 None 抛出 AttributeError。"""
    items = [
        vi.Interval.parse("[8.0.0,)"),
        vi.Interval.parse("(,)"),
        vi.Interval.parse("(,8.0.0)"),
    ]
    req = vi.Require(pkg_name="cann", versions=items)
    assert req.sort_versions() is True
    assert items[0] == vi.Interval.parse("(,)")


@pytest.mark.parametrize("value", ["[8.0!,9.0)", "(8.0,>=9.0]", "[8.0,9 0)"])
def test_collect_requires_rejects_invalid_interval_endpoint(value):
    item = vi.ItemElement("runtime", value)
    config = vi.VersionXml("8.0", "8", {"fft": vi.CompatibleElement([item])})
    with pytest.raises(vi.CollectRequiresFailed):
        config.collect_requires("fft")


@pytest.mark.parametrize("value", ["(, 9.0]", "[8.0.RC1, )", "[8.0, 9.0)"])
def test_interval_allows_unbounded_and_spaced_endpoints(value):
    assert isinstance(vi.VersionXml.parse_version(value), vi.Interval)
