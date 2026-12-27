# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("content", [b"", b"\n", b"  \t\r\n\n", b"\nREADME.md\n"])
def test_smoke_requires_at_least_one_changed_path(tmp_path, content):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    paths = tmp_path / "changed files.txt"
    paths.write_bytes(content)
    result = subprocess.run(
        [bash, "scripts/ci/run_smoke.sh", str(paths)],
        cwd=ROOT,
        env=dict(os.environ, CDPATH="."),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if content.strip():
        assert result.returncode == 0, result.stderr
        assert "reason=none" in result.stdout
    else:
        assert result.returncode == 2, result.stdout + result.stderr
        assert "PR changed-file list is empty" in result.stderr


@pytest.mark.parametrize("mode", ["relative", "absolute", "operator", "all"])
def test_smoke_resolves_caller_filelist_before_switching_roots(tmp_path, mode):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    repo = tmp_path / "fft repo"
    ci = repo / "scripts/ci"
    ci.mkdir(parents=True)
    for name in ("run_smoke.sh", "select_ops.py"):
        shutil.copyfile(ROOT / "scripts/ci" / name, ci / name)
    (ci / "smoke_suite.sh").write_bytes(b'echo "suite: $*"\n')
    tests = repo / "src/fft1_d/tests"
    tests.mkdir(parents=True)
    (tests / "fft1_d_test.h").touch()
    if mode == "all":
        for folder in ("common", "helper"):
            extra = repo / "src" / folder / "tests"
            extra.mkdir(parents=True)
            (extra / "common_test.h").touch()
    manifest = tmp_path / "changed files.txt"
    manifest.write_bytes(b"src/fft1_d/tests/fft1_d_test.h\n")
    args = {"relative": manifest.name, "absolute": str(manifest), "operator": "fft1_d", "all": "all"}
    argument = args.get(mode)
    assert argument is not None
    run = subprocess.run(
        [bash, "fft repo/scripts/ci/run_smoke.sh", argument],
        cwd=tmp_path,
        env=dict(os.environ, PYTHON=sys.executable, ASCEND_HOME_PATH=str(repo)),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "suite: fft1_d" in run.stdout.splitlines()


def test_missing_caller_manifest_does_not_read_repository_namesake(tmp_path):
    bash = shutil.which("bash") or pytest.skip("bash is required")
    repo = tmp_path / "repo"
    ci = repo / "scripts/ci"
    ci.mkdir(parents=True)
    for name in ("run_smoke.sh", "select_ops.py"):
        content = (ROOT / "scripts/ci" / name).read_text(encoding="utf-8")
        (ci / name).write_bytes(content.encode("utf-8"))
    (repo / "changes.txt").write_bytes(b"README.md\n")
    run = subprocess.run(
        [bash, "repo/scripts/ci/run_smoke.sh", "changes.txt"], cwd=tmp_path,
        env=dict(os.environ, PYTHON=sys.executable), capture_output=True, text=True, timeout=15,
    )
    assert run.returncode != 0
    assert "changes.txt" in run.stderr
    assert "reason=none" not in run.stdout


def test_smoke_resolves_relative_python_from_caller(tmp_path):
    bash = shutil.which("bash") or pytest.skip("bash is required")
    python = tmp_path / "venv bin" / "python"
    python.parent.mkdir()
    python.write_bytes(b'#!/bin/sh\nexec python3 "$@"\n')
    python.chmod(0o755)
    manifest = tmp_path / "changes.txt"
    manifest.write_bytes(b"README.md\n")
    run = subprocess.run(
        [bash, str(ROOT / "scripts/ci/run_smoke.sh"), manifest.name],
        cwd=tmp_path, env=dict(os.environ, PYTHON="./venv bin/python"),
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "reason=none" in run.stdout
