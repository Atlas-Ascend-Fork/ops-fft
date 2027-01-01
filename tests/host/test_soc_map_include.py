# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

MAPPING = ROOT / "cmake/soc_map.cmake"


def run_cmake(*args):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("cmake is required")
    return subprocess.run(
        [cmake, *args], text=True, capture_output=True, timeout=15, check=False
    )


@pytest.mark.parametrize("prefix", [None, "/usr/local", "/opt/fft"])
def test_install_prefix_survives_configure_and_reconfigure(
    tmp_path, monkeypatch, prefix
):
    monkeypatch.delenv("CMAKE_INSTALL_PREFIX", raising=False)
    variables = ROOT / "cmake/variables.cmake"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(PrefixProbe NONE)\n"
        f'include("{variables.as_posix()}")\n'
        'file(WRITE "${CMAKE_BINARY_DIR}/prefix.txt" "${CMAKE_INSTALL_PREFIX}")\n',
        encoding="utf-8",
    )
    build = tmp_path / "build"
    args = ["-S", str(tmp_path), "-B", str(build)]
    options = [f"-DCMAKE_INSTALL_PREFIX={prefix}"] if prefix else []
    expected = prefix or (tmp_path / "build_out").as_posix()
    for configure in (args + options, args):
        result = run_cmake(*configure)
        assert result.returncode == 0, result.stderr
        assert (build / "prefix.txt").read_text(encoding="utf-8") == expected


def test_soc_map_include_leaves_parent_soc_name_alone(tmp_path):
    wrapper = tmp_path / "parent.cmake"
    wrapper.write_text(
        'set(SOC_NAME "parent_target")\n'
        f'include("{MAPPING.as_posix()}")\n'
        'fft_soc_to_npu_arch("Ascend950" selected)\n'
        'if(NOT selected STREQUAL "dav-3510")\n'
        '    message(FATAL_ERROR "unexpected architecture")\n'
        "endif()\n",
        encoding="utf-8",
    )
    result = run_cmake("-P", str(wrapper))
    assert result.returncode == 0, result.stderr
    assert not result.stdout.strip()


@pytest.mark.parametrize(
    "soc,expected,rc_ok",
    [
        ("Ascend950", "dav-3510", True),
        ("Ascend910B", "dav-2201", True),
        ("Ascend910_93", "dav-2201", True),
        ("Ascend910", "dav-2101", True),
        ("Ascend310P", "dav-2101", True),
        ("unknown", "UNSUPPORTED_SOC", False),
    ],
)
def test_soc_map_direct_query(soc, expected, rc_ok):
    result = run_cmake(f"-DSOC_NAME={soc}", "-P", str(MAPPING))
    assert (result.returncode == 0) == rc_ok
    assert result.stdout.strip() == expected
