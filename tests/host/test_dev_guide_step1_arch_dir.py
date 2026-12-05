# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep step 1 of the operator guide creating the arch directory register_operator discovers."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "zh" / "develop" / "operator_development_guide.md"
OP_NAME = "demo_op"
# build.sh 默认 SoC 为 Ascend950，对应 cmake/func.cmake 自动选择的 arch35 目录
DEFAULT_NPU_ARCH = "dav-3510"

TOP_LEVEL = """
cmake_minimum_required(VERSION 3.16)
project(step1_probe LANGUAGES CXX)
set(OPS_FFT ops_fft)
add_library(${OPS_FFT} STATIC stub.cpp)
set(ASCEND_NPU_ARCH "@NPU_ARCH@")
include("@ROOT@/cmake/func.cmake")
add_subdirectory(src/@OP_NAME@)
get_property(_skipped GLOBAL PROPERTY OP_@OP_NAME@_SKIPPED)
if(_skipped)
  message(FATAL_ERROR "@OP_NAME@ was skipped: no arch directory was created")
endif()
"""


def guide_block(text, heading, language):
    """Return the first fenced code block of the given language after the heading."""
    start = text.index(heading)
    fence = "```" + language
    opening = text.index(fence, start)
    end = text.index("```", opening + len(fence))
    return text[opening + len(fence):end]


def run_guide_steps(tmp_path, text):
    """Follow step 1 and step 3 of the guide, then configure the result with CMake."""
    cmake = shutil.which("cmake")
    bash = shutil.which("bash")
    if cmake is None or bash is None:
        pytest.skip("cmake and bash are required to evaluate register_operator")
    project = tmp_path / "project"
    (project / "src" / OP_NAME).mkdir(parents=True)
    (project / "stub.cpp").write_text("", encoding="utf-8")
    step1 = guide_block(text, "### 步骤 1", "bash").replace("<op_name>", OP_NAME)
    script = project / "step1.sh"
    script.write_text(step1, encoding="utf-8")
    subprocess.run([bash, str(script)], cwd=project, check=True, capture_output=True)
    register = guide_block(text, "### 编译配置", "cmake").replace("<op_name>", OP_NAME)
    op_cmake = project / "src" / OP_NAME / "CMakeLists.txt"
    op_cmake.write_text(register, encoding="utf-8")
    top_level = (
        TOP_LEVEL.replace("@ROOT@", ROOT.as_posix())
        .replace("@NPU_ARCH@", DEFAULT_NPU_ARCH)
        .replace("@OP_NAME@", OP_NAME)
    )
    (project / "CMakeLists.txt").write_text(top_level, encoding="utf-8")
    return subprocess.run(
        [cmake, "-S", str(project), "-B", str(project / "build")],
        capture_output=True,
        text=True,
        check=False,
    )


def test_step1_creates_arch_dir_so_register_operator_keeps_the_operator(tmp_path):
    text = GUIDE.read_text(encoding="utf-8")

    result = run_guide_steps(tmp_path, text)

    assert result.returncode == 0, result.stdout + result.stderr
