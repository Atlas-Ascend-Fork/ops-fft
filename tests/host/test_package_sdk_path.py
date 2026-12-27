# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the actual CMake dependency gate with package metadata, without CANN."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("runtime", "opbase", "metadef", "ge-compiler", "bisheng-compiler", "asc-devkit")


def test_unknown_package_cannot_pass_dependency_gate(tmp_path):
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    script = tmp_path / "unknown.cmake"
    script.write_text(
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
        'set_package(ops_fft VERSION 9.0.0)\n'
        'set_build_dependencies(runtime ">=8.5")\n'
        'check_pkg_build_deps(ops_fff)\n', encoding="utf-8")
    result = subprocess.run(
        [cmake, f"-DOPS_FFT_PYTHON_EXECUTABLE={sys.executable}", "-P", str(script)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "ops_fff" in result.stderr


def test_dependency_gate_never_ignores_second_package(tmp_path):
    cmake = shutil.which("cmake") or pytest.skip("CMake required")
    script = tmp_path / "multiple.cmake"
    script.write_text(
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
        'set_package(first VERSION 9.0)\nset_package(second VERSION 9.0)\n'
        'set_build_dependencies(runtime ">=9.0")\n'
        'check_pkg_build_deps(first second)\n', encoding="utf-8")
    result = subprocess.run(
        [cmake, f"-DOPS_FFT_PYTHON_EXECUTABLE={sys.executable}", f"-DASCEND_HOME_PATH={tmp_path}",
         "-P", str(script)], cwd=ROOT, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert b"exactly one package" in result.stderr


def write_sdk(path, version):
    for package in PACKAGES:
        info = path / "share" / "info" / package / "version.info"
        info.parent.mkdir(parents=True)
        info.write_text(f"Version={version}\n", encoding="utf-8")


@pytest.mark.parametrize("cmake_source,selected_version,environment,success", [
    ("selected", "9.0.0", "unset", True),
    ("selected", "9.0.0", "empty", True),
    ("selected", "9.0.0", "matching", True),
    ("selected", "9.0.0", "other", True),
    ("selected", "8.4.0", "other", False),
    ("unset", "9.0.0", "matching", True),
    ("empty", "9.0.0", "matching", True),
    ("unset", "8.4.0", "matching", False),
    ("empty", "8.4.0", "matching", False),
    ("unset", "9.0.0", "unset", False),
    ("empty", "9.0.0", "empty", False),
    ("missing", "8.4.0", "other", False),
])
def test_dependency_check_uses_selected_sdk(tmp_path, cmake_source, selected_version, environment, success):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is required for the dependency gate regression")
    selected = tmp_path / "selected sdk"
    other = tmp_path / "other sdk"
    write_sdk(selected, selected_version)
    write_sdk(other, "9.0.0" if selected_version == "8.4.0" else "8.4.0")
    script = tmp_path / "check.cmake"
    script.write_text(
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
        f'include("{ROOT.as_posix()}/version.cmake")\n'
        "check_pkg_build_deps(ops_fft)\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("ASCEND_HOME_PATH", None)
    if environment != "unset":
        env["ASCEND_HOME_PATH"] = {"empty": "", "matching": str(selected), "other": str(other)}[environment]
    command = [cmake, f"-DOPS_FFT_PYTHON_EXECUTABLE={sys.executable}"]
    if cmake_source != "unset":
        cmake_paths = {"selected": str(selected), "empty": "", "missing": str(tmp_path / "missing sdk")}
        command.append(f"-DASCEND_HOME_PATH={cmake_paths.get(cmake_source)}")
    result = subprocess.run(
        command + ["-P", str(script)],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    if not success and selected_version == "8.4.0" and cmake_source != "missing":
        assert "runtime version is 8.4.0" in result.stderr
    if cmake_source in ("unset", "empty") and environment in ("unset", "empty"):
        assert "Missing Ascend install path" in result.stderr
    if cmake_source == "missing":
        assert "missing sdk" in result.stderr


@pytest.mark.parametrize("kind", ["build", "run"])
def test_dependency_expression_is_not_truncated(tmp_path, kind):
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    script = tmp_path / "deps.cmake"
    for expr in ('">=8.5" "<9.0"', '">=8.5;<9.0"', '">=8.5,<9.0"'):
        script.write_text(
            f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
            f'set_package(fft VERSION 9.0.0)\nset_{kind}_dependencies(runtime {expr})\n',
            encoding="utf-8",
        )
        result = subprocess.run([cmake, "-P", str(script)], capture_output=True, check=False)
        if "," in expr:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0
            assert b"single version expression" in result.stderr


@pytest.mark.parametrize("declaration", [
    "set_package(fft VERSION 9.0 VERSION 8.0)",
    "set_package(fft VERSION 9.0 EXTRA 8.0)",
    "set_package(fft VERSION 9.0)\nset_build_dependencies(runtime 8.5)\nset_package(fft VERSION 8.0)",
])
def test_ambiguous_package_declarations_fail(tmp_path, declaration):
    cmake = shutil.which("cmake") or pytest.skip("CMake required")
    script = tmp_path / "package.cmake"
    script.write_text(
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n{declaration}\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, "-P", str(script)], capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "set_package" in result.stderr


@pytest.mark.parametrize("declaration", [
    'set_package("fft;other" VERSION 9.0)',
    'set_package(fft VERSION "9.0;8.5")',
    'set_package(fft VERSION 9.0)\nset_run_dependencies("runtime;8.5;other" 9.0)',
    'set_package(fft VERSION 9.0)\nset_build_dependencies("runtime;8.5;other" 9.0)',
])
def test_package_fields_do_not_expand_into_lists(tmp_path, declaration):
    cmake = shutil.which("cmake") or pytest.skip("CMake required")
    script = tmp_path / "fields.cmake"
    script.write_text(f'include("{ROOT.as_posix()}/cmake/func.cmake")\n{declaration}\n', encoding="utf-8")
    result = subprocess.run([cmake, "-P", str(script)], capture_output=True, check=False)
    assert result.returncode != 0
    assert b"single" in result.stderr


def test_dependency_gate_locates_its_scripts_outside_source_tree(tmp_path):
    cmake = shutil.which("cmake") or pytest.skip("CMake required")
    sdk = tmp_path / "test sdk"
    write_sdk(sdk, "9.0.0")
    probe = tmp_path / "check.cmake"
    probe.write_text(
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
        f'include("{ROOT.as_posix()}/version.cmake")\n'
        'check_pkg_build_deps(ops_fft)\n', encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, f"-DOPS_FFT_PYTHON_EXECUTABLE={sys.executable}", f"-DASCEND_HOME_PATH={sdk}",
         "-P", str(probe)], cwd=tmp_path, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
