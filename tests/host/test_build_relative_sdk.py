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
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("variable", ["ASCEND_HOME_PATH", "ASCEND_INSTALL_PATH"])
def test_build_keeps_callers_relative_sdk_after_chdir(tmp_path, variable):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    repo = tmp_path / "source"
    repo.mkdir()
    shutil.copyfile(ROOT / "build.sh", repo / "build.sh")
    (repo / "CMakeLists.txt").touch()
    sdk = tmp_path / "selected sdk"
    sdk.mkdir()
    (sdk / "marker").touch()
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("g++", "bisheng", "python3"):
        shim = tools / tool
        shim.write_bytes(b"#!/bin/sh\necho version 1\n")
        shim.chmod(0o755)
    cmake = tools / "cmake"
    cmake.write_bytes(
        b"#!/bin/bash\n"
        b'case "$1" in\n'
        b"  --version) echo cmake version 3.22; exit 0 ;;\n"
        b"  -DSOC_NAME=*) echo dav-3510; exit 0 ;;\n"
        b"  --build) exit 0 ;;\n"
        b"esac\n"
        b'[[ -f "$ASCEND_HOME_PATH/marker" ]] || exit 21\n'
        b'for arg in "$@"; do\n'
        b'  [[ "$arg" == "-DASCEND_HOME_PATH=$ASCEND_HOME_PATH" ]] && exit 0\n'
        b"done\nexit 22\n"
    )
    cmake.chmod(0o755)
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"])
    env.pop("ASCEND_INSTALL_PATH", None)
    env.pop("ASCEND_HOME_PATH", None)
    env[variable] = sdk.name
    run = subprocess.run(
        [bash, "source/build.sh"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Build succeeded" in run.stderr
