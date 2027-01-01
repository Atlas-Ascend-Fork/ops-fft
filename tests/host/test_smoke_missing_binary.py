# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import sys
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_bash_regressions_allow_absent_optional_ci_directory(tmp_path):
    bash = shutil.which("bash") or pytest.skip("bash is required")
    scripts = tmp_path / "tests/scripts"
    scripts.mkdir(parents=True)
    runner = scripts / "run_bash_tests.sh"
    shutil.copyfile(ROOT / "tests/scripts/run_bash_tests.sh", runner)
    result = subprocess.run(
        [bash, str(runner)], cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "No Bash regression scripts found" in result.stderr
    (scripts / "test_fixture.sh").write_text("exit 0\n", encoding="utf-8")
    result = subprocess.run(
        [bash, str(runner)], cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "skips,expected",
    [("", 1), ("fft1_d", 1), ("rfft1_d", 1), ("fft1_d fft2_d", 0)],
)
def test_missing_binary_requires_all_selected_skips(tmp_path, skips, expected):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    ci = Path("scripts/ci")
    (tmp_path / ci).mkdir(parents=True)
    for name in ("smoke_suite.sh", "select_ops.py"):
        shutil.copyfile(ROOT / ci / name, tmp_path / ci / name)
    for op in ("fft1_d", "fft2_d", "rfft1_d"):
        tests = tmp_path / "src" / op / "tests"
        tests.mkdir(parents=True)
        (tests / f"{op}_test.h").touch()
    cmake = tmp_path / "cmake"
    cmake.write_bytes(
        b"#!/bin/bash\n"
        b'case "$1" in\n'
        b"  -DSOC_NAME=*) echo dav-3510 ;;\n"
        b'  -S) for op in $SKIPS; do echo "--   Skipping tests for $op (no arch directory)"; done ;;\n'
        b"  --build) exit 0 ;;\n"
        b"  *) exit 11 ;;\n"
        b"esac\n"
    )
    cmake.chmod(0o755)
    run = subprocess.run(
        [bash, "scripts/ci/smoke_suite.sh", "fft1_d", "fft2_d"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
            SOC_VERSION="ascend950",
            DEVICE_ID="0",
            PYTHON_BIN=sys.executable,
            ASCEND_HOME_PATH=str(tmp_path),
            SMOKE_TEST_TIMEOUT_SECONDS="420",
            CDPATH=".",
            SKIPS=skips,
        ),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run.returncode == expected, run.stdout + run.stderr
    if expected:
        assert "Expected test executable is missing" in run.stderr
    else:
        assert "skip execution" in run.stdout


@pytest.mark.parametrize("ending", [b"\\r", b"\\r\\n"])
def test_smoke_crlf_command_output(tmp_path, ending):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    script = Path("scripts/ci/smoke_suite.sh")
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / script, tmp_path / script)
    commands = {
        "cmake": (
            b'case "$1" in\n'
            b'  -DSOC_NAME=*) printf "dav-3510\\r\\n" ;;\n'
            b'  -S) printf "%s\\n" "$@" > arguments ;;\n'
            b'  --build) exit 0 ;;\n'
            b'esac\n'
        ),
        "python-crlf": (
            b'if grep -q expand_deps; then printf "fft1_d\\r\\n"; '
            b'else printf "Fft1DApiIntegration\\r\\n"; fi\n'
        ),
        "build/tests/all_ops_test": b'printf "%s" "$OPS_FFT_TEST_FILTER" > suite\n',
    }
    for name, body in commands.items():
        executable = tmp_path / name
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.write_bytes(b"#!/bin/bash\n" + body.replace(b"\\r\\n", ending))
        executable.chmod(0o755)
    subprocess.run(
        [bash, script.as_posix(), "fft1_d"],
        cwd=tmp_path,
        env=dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
                 SOC_VERSION="ascend950", DEVICE_ID="0", PYTHON_BIN="python-crlf",
                 ASCEND_HOME_PATH=str(tmp_path), SMOKE_TEST_TIMEOUT_SECONDS="30"),
        timeout=20,
        check=True,
    )
    args = (tmp_path / "arguments").read_bytes().split(b"\n")
    assert b"-DENABLED_OPERATORS=fft1_d" in args
    assert b"-DASCEND_NPU_ARCH=dav-3510" in args
    assert (tmp_path / "suite").read_bytes() == b"Fft1DApiIntegration"
