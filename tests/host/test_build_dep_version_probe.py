# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reject dependency tools whose --version probe fails in build.sh checks."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

BROKEN_CMAKE = "#!/bin/sh\nexit 1\n"
JUNK_CMAKE = (
    "#!/bin/sh\n"
    'echo "Segmentation fault (core dumped) partial banner"\n'
    "exit 139\n"
)
BROKEN_PYTHON = (
    "#!/bin/sh\n"
    'echo "python3: error while loading shared libraries: '
    'libpython3.12.so.1.0: cannot open shared object file" >&2\n'
    "exit 1\n"
)
SILENT_PYTHON = "#!/bin/sh\nexit 0\n"
BROKEN_MAKE = (
    "#!/bin/sh\n"
    'echo "make: illegal option -- -" >&2\n'
    "exit 2\n"
)

# (桩名, 桩内容, 修复后必现的报错, 修复前的假 SUCCESS 症状)
PROBE_CASES = [
    ("cmake", BROKEN_CMAKE, "cmake is installed but 'cmake --version' failed",
     "cmake is installed (version: )"),
    ("cmake", JUNK_CMAKE, "cmake is installed but 'cmake --version' failed",
     "cmake is installed (version:"),
    ("python3", BROKEN_PYTHON, "Python is installed but 'python3 --version' failed",
     "Python is installed ("),
    ("python3", SILENT_PYTHON, "Python is installed but 'python3 --version' failed",
     "Python is installed ("),
]


def run_dep_check(tmp_path, shim_name, shim_body):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required")
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    shim = shim_dir / shim_name
    shim.write_text(shim_body)
    shim.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    env.pop("ASCEND_INSTALL_PATH", None)
    env["ASCEND_HOME_PATH"] = str(tmp_path / "no-such-cann")
    return subprocess.run(
        [bash, str(ROOT / "build.sh"), "--ops=fft1_d"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


@pytest.mark.parametrize(("shim_name", "shim_body", "expected", "stale"), PROBE_CASES)
def test_fft_build_dep_version_probe_failure_is_reported(tmp_path, shim_name, shim_body, expected, stale):
    run = run_dep_check(tmp_path, shim_name, shim_body)
    output = run.stdout + run.stderr
    assert run.returncode == 1, output
    assert expected in output, output
    assert stale not in output, output
    if shim_name == "cmake":
        # 修复前 cmake 假 SUCCESS 会放行到 ASCEND 环境检查才失败
        assert "ASCEND_HOME_PATH directory does not exist" not in output, output


def test_fft_build_dep_make_probe_failure_stays_warning(tmp_path):
    run = run_dep_check(tmp_path, "make", BROKEN_MAKE)
    output = run.stdout + run.stderr
    assert run.returncode == 1, output
    assert "make --version probe failed or printed nothing" in output, output
    assert "[SUCCESS] make is installed" not in output, output
    # make 探测失败不计缺失依赖：不得出现 version_probe_failed 的致命报文
    assert "make is installed but 'make --version' failed" not in output, output