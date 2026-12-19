# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify scripts/check_build_dependencies.py reports both warnings and errors."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_build_dependencies.py"


def _write_pkg_version(sdk_root: Path, pkg: str, version: str) -> None:
    info = sdk_root / "share" / "info" / pkg / "version.info"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(f"Version={version}\n", encoding="utf-8")


def _run_check(sdk_root: Path, *deps: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(sdk_root), *deps],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_multiple_lower_bounds_remain_conjunctive(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    for requirement in (">=9.0,>=9.0.1", ">=9.0.1,>=9.0"):
        assert _run_check(tmp_path, "runtime", requirement).returncode != 0
    assert _run_check(tmp_path, "runtime", ">=7,<8,>=9,<10").returncode == 0


def test_exact_version_is_an_alternative_to_a_lower_bound(tmp_path):
    for version in ("8.5", "9.1"):
        _write_pkg_version(tmp_path, "runtime", version)
        assert _run_check(tmp_path, "runtime", ">=9.0,8.5").returncode == 0


def test_exact_alternative_preserves_both_interval_bounds(tmp_path):
    for version, allowed in [("8.4", False), ("8.5", True), ("9.1", True), ("10.0", False)]:
        _write_pkg_version(tmp_path, "runtime", version)
        result = _run_check(tmp_path, "runtime", ">=9.0,8.5,<10.0")
        assert (result.returncode == 0) == allowed


def test_reports_missing_version_error_alongside_version_warning(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.4.0")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=9.0.0")
    assert result.returncode != 0
    assert "WARNING:" in result.stderr
    assert "Required runtime version is >=9.0.0, but runtime version is 8.4.0." in result.stderr
    assert "ERROR:" in result.stderr
    assert "opbase" in result.stderr
    assert "does not exist in read_pkg_version!" in result.stderr


def test_reports_parse_error_alongside_version_warning(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.4.0")
    _write_pkg_version(tmp_path, "opbase", "9.0.0")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=invalid")
    assert result.returncode != 0
    assert "WARNING:" in result.stderr
    assert "runtime version is 8.4.0" in result.stderr
    assert "ERROR:" in result.stderr
    assert "Check build dependency error!" in result.stderr


def test_succeeds_when_all_dependencies_match(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0.0")
    _write_pkg_version(tmp_path, "opbase", "9.0.1")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=9.0.0")
    assert result.returncode == 0
    assert "WARNING:" not in result.stderr
    assert "ERROR:" not in result.stderr


def test_succeeds_when_version_has_prerelease_suffix(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0.0-alpha")
    result = _run_check(tmp_path, "runtime", ">=9.0.0")
    assert result.returncode == 0
    assert "WARNING:" not in result.stderr
    assert "ERROR:" not in result.stderr


def test_rejects_empty_version_values(tmp_path):
    for idx, raw_ver in enumerate(["", "   ", "-alpha", " -alpha"]):
        sdk_root = tmp_path / f"case_{idx}"
        _write_pkg_version(sdk_root, "runtime", raw_ver)
        result = _run_check(sdk_root, "runtime", ">=9.0.0")
        assert result.returncode != 0
        assert "ERROR:" in result.stderr
        assert "empty" in result.stderr
