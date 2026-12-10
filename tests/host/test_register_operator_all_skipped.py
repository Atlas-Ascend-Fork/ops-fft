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


"""register_operator must track OPS_FFT_ALL_OPERATORS_SKIPPED after checking ${ARCH_DIR_PATH}."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

TOP_LEVEL_TEMPLATE = """cmake_minimum_required(VERSION 3.16)
project(register_operator_probe LANGUAGES CXX)
set(OPS_FFT ops_fft)
add_library(${{OPS_FFT}} STATIC stub.cpp)
set(ASCEND_NPU_ARCH "{npu_arch}")
include("{root}/cmake/func.cmake")
{subdirs}
get_property(_has_supported GLOBAL PROPERTY OPS_FFT_HAS_SUPPORTED_OPERATOR)
get_property(_all_skipped GLOBAL PROPERTY OPS_FFT_ALL_OPERATORS_SKIPPED)
message(STATUS "PROBE_HAS_SUPPORTED=${{_has_supported}}")
message(STATUS "PROBE_ALL_SKIPPED=${{_all_skipped}}")
{op_checks}
"""


def _configure_probe(tmp_path, npu_arch, subdirs, op_names):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to evaluate register_operator")
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    (project / "stub.cpp").write_text("", encoding="utf-8")
    op_checks = "\n".join(
        f"get_property(_skip_{name} GLOBAL PROPERTY OP_{name}_SKIPPED)\n"
        f'message(STATUS "PROBE_SKIP_{name}=${{_skip_{name}}}")'
        for name in op_names
    )
    top_level = TOP_LEVEL_TEMPLATE.format(
        npu_arch=npu_arch,
        root=ROOT.as_posix(),
        subdirs="\n".join(subdirs),
        op_checks=op_checks,
    )
    (project / "CMakeLists.txt").write_text(top_level, encoding="utf-8")
    result = subprocess.run(
        [cmake, "-S", str(project), "-B", str(project / "build")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _create_op(project, name, arch_dirs):
    op_dir = project / "src" / name
    op_dir.mkdir(parents=True, exist_ok=True)
    for arch in arch_dirs:
        arch_dir = op_dir / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        (arch_dir / f"{name}_dummy.cpp").write_text("", encoding="utf-8")
    (op_dir / "CMakeLists.txt").write_text(
        f"register_operator(NAME {name})\n", encoding="utf-8"
    )


def test_single_operator_missing_arch_dir_marks_all_skipped(tmp_path):
    project = tmp_path / "project"
    _create_op(project, "only_arch32", ["arch32"])

    out = _configure_probe(
        tmp_path,
        npu_arch="dav-3510",
        subdirs=["add_subdirectory(src/only_arch32)"],
        op_names=["only_arch32"],
    )

    assert "PROBE_SKIP_only_arch32=TRUE" in out
    assert "PROBE_HAS_SUPPORTED=TRUE" not in out
    assert "PROBE_ALL_SKIPPED=TRUE" in out


def test_real_fft2_d_alone_on_dav_3510_marks_all_skipped(tmp_path):
    fft2_d_src = (ROOT / "src" / "fft2_d").as_posix()
    out = _configure_probe(
        tmp_path,
        npu_arch="dav-3510",
        subdirs=[f'add_subdirectory("{fft2_d_src}" fft2_d)'],
        op_names=["fft2_d"],
    )

    assert "PROBE_SKIP_fft2_d=TRUE" in out
    assert "PROBE_HAS_SUPPORTED=TRUE" not in out
    assert "PROBE_ALL_SKIPPED=TRUE" in out


@pytest.mark.parametrize("order", ["skipped_first", "supported_first"])
def test_mixed_skipped_and_supported_in_both_orders_clears_all_skipped(tmp_path, order):
    project = tmp_path / "project"
    _create_op(project, "op_missing", ["arch32"])
    _create_op(project, "op_ready", ["arch35"])

    if order == "skipped_first":
        subdirs = [
            "add_subdirectory(src/op_missing)",
            "add_subdirectory(src/op_ready)",
        ]
    else:
        subdirs = [
            "add_subdirectory(src/op_ready)",
            "add_subdirectory(src/op_missing)",
        ]

    out = _configure_probe(
        tmp_path,
        npu_arch="dav-3510",
        subdirs=subdirs,
        op_names=["op_missing", "op_ready"],
    )

    assert "PROBE_SKIP_op_missing=TRUE" in out
    assert "PROBE_SKIP_op_ready=FALSE" in out
    assert "PROBE_HAS_SUPPORTED=TRUE" in out
    assert "PROBE_ALL_SKIPPED=FALSE" in out


def test_unsupported_arch_marks_all_skipped(tmp_path):
    project = tmp_path / "project"
    _create_op(project, "op_a", ["arch35"])

    out = _configure_probe(
        tmp_path,
        npu_arch="dav-2101",
        subdirs=["add_subdirectory(src/op_a)"],
        op_names=["op_a"],
    )

    assert "PROBE_SKIP_op_a=TRUE" in out
    assert "PROBE_HAS_SUPPORTED=TRUE" not in out
    assert "PROBE_ALL_SKIPPED=TRUE" in out


def test_architecture_path_that_is_a_file_does_not_register(tmp_path):
    project = tmp_path / "project"
    _create_op(project, "op_without_arch", [])
    (project / "src/op_without_arch/arch35").touch()
    out = _configure_probe(
        tmp_path,
        npu_arch="dav-3510",
        subdirs=["add_subdirectory(src/op_without_arch)"],
        op_names=["op_without_arch"],
    )
    assert "PROBE_SKIP_op_without_arch=TRUE" in out
    assert "PROBE_HAS_SUPPORTED=TRUE" not in out
    assert "PROBE_ALL_SKIPPED=TRUE" in out
