# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify test_readlink_dirname_space_path.sh handles non-canonical and symlinked TMPDIR."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "scripts" / "test_readlink_dirname_space_path.sh"


def _run_with_tmpdir(tmp_path, shell_cmd):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    return subprocess.run(
        [bash, "-c", shell_cmd, "_", SCRIPT.as_posix()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize(
    "shell_cmd",
    [
        'TMPDIR="." bash "$1"',
        'TMPDIR="sub/." bash "$1"',
        'TMPDIR="$PWD/sub/." bash "$1"',
    ],
)
def test_space_path_script_accepts_noncanonical_tmpdir(tmp_path, shell_cmd):
    (tmp_path / "sub").mkdir()
    result = _run_with_tmpdir(tmp_path, shell_cmd)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_readlink_dirname_space_path: PASS" in result.stdout


def test_space_path_script_accepts_symlinked_tmpdir(tmp_path):
    real_tmp = tmp_path / "real_tmp"
    real_tmp.mkdir()
    link_tmp = tmp_path / "link_tmp"
    try:
        link_tmp.symlink_to(real_tmp, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this host")
    result = _run_with_tmpdir(tmp_path, 'TMPDIR="$PWD/link_tmp" bash "$1"')
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_readlink_dirname_space_path: PASS" in result.stdout
