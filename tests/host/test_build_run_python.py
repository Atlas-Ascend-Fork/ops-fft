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


def _tool(path, commands):
    path.write_text("#!/bin/sh\n" + commands + "\n", encoding="utf-8")
    path.chmod(0o755)


def _required_tool(name):
    path = shutil.which(name)
    if not path:
        pytest.skip(f"{name} is required to run build.sh")
    return path


def _build_tree(root):
    tools = root / "bin"
    tools.mkdir()
    for name in ("awk", "basename", "dirname", "head", "ls", "mkdir", "tr"):
        (tools / name).symlink_to(_required_tool(name))
    for name in ("g++", "bisheng", "nproc"):
        _tool(tools / name, "echo 1")
    _tool(tools / "cmake", 'case "$1" in --version) echo cmake version 3.22;; -DSOC_NAME=*) echo dav-3510;; esac')
    _tool(tools / "timeout", "exit 0")
    (root / "CMakeLists.txt").touch()
    (root / "build/tests").mkdir(parents=True)
    (root / "build/tests/all_ops_test").touch()
    for suite in ("host", "python"):
        directory = root / "tests" / suite
        directory.mkdir(parents=True)
        (directory / "test_example.py").touch()
    shutil.copyfile(ROOT / "build.sh", root / "build.sh")
    return tools


def _run_build(tmp_path, tools, failed_suite=""):
    return subprocess.run(
        [_required_tool("bash"), "build.sh", "--run"],
        cwd=tmp_path,
        env={
            "PATH": str(tools),
            "ASCEND_HOME_PATH": str(tmp_path),
            "TRACE": str(tmp_path / "trace"),
            "FAIL_SUITE": failed_suite,
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize("python_installed", [True, False])
def test_missing_pytest_warns_without_failing_device_tests(tmp_path, python_installed):
    tools = _build_tree(tmp_path)
    if python_installed:
        _tool(tools / "python", 'if [ "$1" = --version ]; then echo Python 3; else exit 1; fi')
    result = _run_build(tmp_path, tools)
    assert result.returncode == 0, result.stderr
    assert "pytest not installed" in result.stderr
    assert "Running pytest suite" not in result.stderr


@pytest.mark.parametrize("preferred", ["python", "python3"])
@pytest.mark.parametrize("failed_suite", ["", "tests/host", "tests/python"])
def test_run_uses_dependency_interpreter_for_both_suites(tmp_path, preferred, failed_suite):
    tools = _build_tree(tmp_path)
    probe = (
        'echo "$(basename "$0") $*" >> "$TRACE"\n'
        'if [ "$1" = --version ]; then echo Python 3; exit 0; fi\n'
        '[ "$3" = --version ] && exit 0\n'
        '[ "$TORCH_DEVICE_BACKEND_AUTOLOAD" = 0 ] && [ "$4" != "$FAIL_SUITE" ]'
    )
    _tool(tools / "python", probe)
    if preferred == "python3":
        _tool(tools / "python3", probe)
    trace = tmp_path / "trace"
    result = _run_build(tmp_path, tools, failed_suite)
    assert result.returncode == int(bool(failed_suite)), result.stderr
    assert trace.read_text(encoding="utf-8").splitlines() == [
        f"{preferred} --version",
        f"{preferred} -m pytest --version",
        f"{preferred} -m pytest -q tests/host",
        f"{preferred} -m pytest -q tests/python",
    ]
