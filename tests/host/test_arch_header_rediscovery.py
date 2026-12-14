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


def test_incremental_build_discovers_new_arch_header_directory(tmp_path):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("cmake is required")
    build = tmp_path / "build"
    arch = tmp_path / "arch35"
    arch.mkdir()
    source = arch / "kernel.cpp"
    source.write_text("int value = 1;\n", encoding="utf-8")
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(header_probe LANGUAGES CXX)\n"
        "set(OPS_FFT probe)\n"
        "set(ASCEND_NPU_ARCH dav-3510)\n"
        "add_library(probe STATIC)\n"
        f'include("{ROOT.as_posix()}/cmake/func.cmake")\n'
        "register_operator(NAME probe)\n",
        encoding="utf-8",
    )
    subprocess.run(
        [cmake, "-S", str(tmp_path), "-B", str(build)], check=True, timeout=40
    )
    command = [cmake, "--build", str(build)]
    subprocess.run(command, check=True, timeout=40)
    nested = arch / "detail"
    nested.mkdir()
    (nested / "value.h").write_text("constexpr int kValue = 2;\n", encoding="utf-8")
    source.write_text('#include "value.h"\nint value = kValue;\n', encoding="utf-8")
    subprocess.run(command, check=True, timeout=40)
