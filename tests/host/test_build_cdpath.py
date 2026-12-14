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


def test_relative_build_ignores_cdpath(tmp_path):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    repo = tmp_path / "fft source"
    repo.mkdir()
    shutil.copyfile(ROOT / "build.sh", repo / "build.sh")
    (repo / "CMakeLists.txt").touch()
    result = subprocess.run(
        [bash, "fft source/build.sh", "--help"],
        cwd=tmp_path,
        env=dict(os.environ, CDPATH="."),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--ops=" in result.stdout
