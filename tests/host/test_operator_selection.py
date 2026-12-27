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


"""An operator selection made only of separators must fail at configure time instead of building nothing."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

PROBE = """
set(CMAKE_SOURCE_DIR "{root}")
include("{root}/cmake/init_env.cmake")
set(ENABLED_OPERATORS "{selection}")
_discover_operators()
message(STATUS "SELECTED=${{BUILD_OPERATORS}}")
"""


def run_probe(tmp_path, selection):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to evaluate the operator selection macro")
    script = tmp_path / "probe.cmake"
    script.write_text(
        PROBE.format(root=ROOT.as_posix(), selection=selection), encoding="utf-8"
    )
    return subprocess.run(
        [cmake, "-P", str(script)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("selection", [",,", ",,,"])
def test_separator_only_selection_is_rejected(tmp_path, selection):
    result = run_probe(tmp_path, selection)

    assert result.returncode != 0
    assert "selects no operator" in result.stdout + result.stderr


@pytest.mark.parametrize("selection", ["rfft1_d,", "rfft1_d,rfft1_d"])
def test_selection_with_usable_names_still_builds_them(tmp_path, selection):
    result = run_probe(tmp_path, selection)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "-- SELECTED=rfft1_d"


def test_incremental_operator_discovery(tmp_path):
    cmake = shutil.which("cmake") or pytest.skip("cmake is required")
    build = tmp_path / "build"
    for name in ("first", "second"):
        (tmp_path / "src" / name).mkdir(parents=True)
    (tmp_path / "src/first/CMakeLists.txt").touch()
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(selection NONE)\n"
        f'include("{ROOT.as_posix()}/cmake/init_env.cmake")\n'
        "_discover_operators()\n"
        'file(WRITE "${CMAKE_BINARY_DIR}/selected" "${BUILD_OPERATORS}")\n',
        encoding="utf-8",
    )
    subprocess.run(
        [cmake, "-S", str(tmp_path), "-B", str(build)], check=True, timeout=30
    )
    selected = build / "selected"
    assert selected.read_text(encoding="utf-8") == "first"
    (tmp_path / "src/second/CMakeLists.txt").touch()
    subprocess.run([cmake, "--build", str(build)], check=True, timeout=30)
    assert selected.read_text(encoding="utf-8") == "first;second"


def test_selection_trims_operator_boundaries_before_deduplication(tmp_path):
    result = run_probe(tmp_path, " fft1_d , rfft1_d, fft1_d")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "-- SELECTED=fft1_d;rfft1_d"


def test_internal_whitespace_does_not_alias_an_operator(tmp_path):
    result = run_probe(tmp_path, "fft1_d, rfft 1_d")
    assert result.returncode != 0
    assert "Unknown operator" in result.stdout + result.stderr


def test_empty_operator_tree_rejects_default_build(tmp_path):
    cmake = shutil.which("cmake") or pytest.skip("cmake is required")
    (tmp_path / "src").mkdir()
    script = tmp_path / "empty.cmake"
    script.write_text(
        f'include("{ROOT.as_posix()}/cmake/init_env.cmake")\n'
        f'set(CMAKE_SOURCE_DIR "{tmp_path.as_posix()}")\n_discover_operators()\n',
        encoding="utf-8",
    )
    result = subprocess.run([cmake, "-P", str(script)], capture_output=True, check=False)
    assert result.returncode != 0
    assert b"No operator CMakeLists.txt" in result.stderr
