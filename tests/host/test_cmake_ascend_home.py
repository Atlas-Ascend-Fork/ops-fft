#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""CMake's FFT environment initialization requires a directory for the SDK."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("kind", ["directory", "file", "missing"])
def test_ascend_home_is_a_directory(tmp_path, kind):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required for FFT environment initialization")
    sdk = tmp_path / "sdk path"
    if kind == "directory":
        sdk.mkdir()
    elif kind == "file":
        sdk.write_text("toolkit manifest", encoding="utf-8")

    script = tmp_path / "probe.cmake"
    script.write_text(
        f'set(CMAKE_SOURCE_DIR "{ROOT.as_posix()}")\n'
        f'include("{ROOT.as_posix()}/cmake/init_env.cmake")\n'
        f'set(ASCEND_HOME_PATH "{sdk.as_posix()}")\n'
        "init_env()\n"
        'message(STATUS "FFT_ENV_READY")\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, "-P", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if kind == "directory":
        assert result.returncode == 0, result.stderr
        assert "FFT_ENV_READY" in result.stdout
    else:
        assert result.returncode != 0
        assert "ASCEND_HOME_PATH" in result.stderr
        assert "FFT_ENV_READY" not in result.stdout


@pytest.mark.parametrize("processor,expected", [
    ("ARM64", "aarch64"), ("AARCH64", "aarch64"), ("arm64", "aarch64"), ("AMD64", "x86_64"),
])
def test_package_architecture_ignores_processor_case(tmp_path, processor, expected):
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    script = tmp_path / "arch.cmake"
    script.write_text(
        f'set(CMAKE_SYSTEM_PROCESSOR "{processor}")\n'
        f'include("{ROOT.as_posix()}/cmake/variables.cmake")\n'
        'message("ARCH_RESULT=${ARCH}")\n', encoding="utf-8"
    )
    result = subprocess.run([cmake, "-P", str(script)], capture_output=True, check=True)
    assert f"ARCH_RESULT={expected}".encode() in result.stderr
    assert b"Unknown architecture" not in result.stderr


@pytest.mark.parametrize("processor", ["armv7l", "riscv64"])
def test_package_rejects_unsupported_processor(tmp_path, processor):
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    script = tmp_path / "arch.cmake"
    script.write_text(
        f'set(CMAKE_SYSTEM_PROCESSOR "{processor}")\n'
        f'include("{ROOT.as_posix()}/cmake/variables.cmake")\n',
        encoding="utf-8",
    )
    result = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True)
    assert result.returncode != 0
    assert f"Unsupported package architecture: {processor}" in result.stderr
