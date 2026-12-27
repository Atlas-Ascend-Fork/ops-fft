# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests for ACLFFT_EXPORTS handling in test_plan3d_cleanup_guard.sh."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "scripts" / "test_plan3d_cleanup_guard.sh"

GXX_SHIM = (
    b"#!/bin/sh\n"
    b'out=""\n'
    b'prev=""\n'
    b'for arg in "$@"; do\n'
    b'    printf \'%s\\n\' "$arg" >> "$CAPTURE_ARGS"\n'
    b'    if [ "$prev" = "-o" ]; then\n'
    b'        out="$arg"\n'
    b"    fi\n"
    b'    prev="$arg"\n'
    b"done\n"
    b'printf \'#!/bin/sh\\nexit 0\\n\' > "$out"\n'
    b'chmod +x "$out"\n'
)


def test_plan3d_cleanup_guard_defines_aclfft_exports(tmp_path):
    """Compiling lib/*.cpp directly must pass -DACLFFT_EXPORTS matching CMakeLists.txt."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required")

    tools = tmp_path / "tools"
    tools.mkdir()
    shim = tools / "g++"
    shim.write_bytes(GXX_SHIM)
    shim.chmod(0o755)

    args_file = tmp_path / "gxx_args.txt"
    env = dict(os.environ)
    existing_path = env.get("PATH", "")
    env["PATH"] = str(tools) + (os.pathsep + existing_path if existing_path else "")
    env["CAPTURE_ARGS"] = args_file.as_posix()

    run = subprocess.run(
        [bash, SCRIPT.as_posix()],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "test_plan3d_cleanup_guard: PASS" in run.stdout

    captured = args_file.read_text(encoding="utf-8").splitlines()
    for src_name in (
        "fft_plan_api.cpp",
        "fft_plan_destroy_api.cpp",
        "fft_plan_init_api.cpp",
    ):
        assert any(arg.endswith(src_name) for arg in captured), (
            f"expected {src_name} in g++ invocation: {captured}"
        )
    assert "-DACLFFT_EXPORTS" in captured, (
        f"test_plan3d_cleanup_guard.sh must pass -DACLFFT_EXPORTS when compiling "
        f"lib/*.cpp directly; got args: {captured}"
    )


def test_plan3d_cleanup_guard_builds_and_runs_cleanly():
    """Real g++ build and execution must link and pass without dllimport mismatches."""
    bash = shutil.which("bash")
    compiler = shutil.which("g++")
    if bash is None or compiler is None:
        pytest.skip("bash and g++ are required")

    run = subprocess.run(
        [bash, SCRIPT.as_posix()],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "test_plan3d_cleanup_guard: PASS" in run.stdout
    assert "dllimport" not in run.stderr, run.stderr
