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


def write_tool(directory, name, body):
    tool = directory / name
    tool.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
    tool.chmod(0o700)


@pytest.mark.parametrize("status", [0, 7])
def test_soc_query_status_controls_configuration(tmp_path, status):
    bash = shutil.which("bash") or pytest.skip("bash is required")
    shutil.copyfile(ROOT / "build.sh", tmp_path / "build.sh")
    (tmp_path / "CMakeLists.txt").touch()
    # 桩工具必须对 --version 回非空版本串：build.sh 依赖检查把「探测失败/输出
    # 为空」计为缺失依赖（#787 口径），否则在 SoC 查询前即 exit 1，本用例恒红。
    write_tool(tmp_path, "bisheng", 'echo "bisheng version 1.0"')
    write_tool(tmp_path, "g++", 'echo "g++ (Ubuntu 11.4.0) 11.4.0"')
    write_tool(
        tmp_path,
        "cmake",
        """
case "$1" in
    --version) echo "cmake version 3.28.3" ;;
    -DSOC_NAME=*) echo dav-3510; exit "$QUERY_STATUS" ;;
    -DENABLED_OPERATORS=*) echo "$@" > "$CONFIGURE_LOG" ;;
esac
""",
    )
    log = tmp_path / "configure"
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        QUERY_STATUS=str(status),
        CONFIGURE_LOG=str(log),
        ASCEND_INSTALL_PATH=str(tmp_path),
    )
    result = subprocess.run(
        [bash, str(tmp_path / "build.sh"), "--soc=Ascend950"],
        env=env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    if status:
        assert not log.exists(), result.stdout
        assert result.returncode != 0
        assert "has no NPU arch mapping" in result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "-DASCEND_NPU_ARCH=dav-3510" in log.read_text(encoding="utf-8")


def test_direct_query_requires_soc_name():
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    mapper = Path(__file__).resolve().parents[2] / "cmake/soc_map.cmake"
    result = subprocess.run(
        [cmake, "-P", str(mapper)], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "SOC_NAME is required" in result.stderr
