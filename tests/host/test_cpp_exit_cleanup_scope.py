# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pin the abnormal-exit cleanup scope of the real C++ runner and ACL lifecycle code."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
STUB_ACL = r"""#pragma once
using aclrtStream = void*;
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
inline aclError aclInit(const char*) { return 0; }
inline aclError aclrtSetDevice(int) { return 0; }
inline aclError aclrtCreateStream(aclrtStream* stream) { *stream = nullptr; return 0; }
inline aclError aclrtDestroyStream(aclrtStream) { return 0; }
inline aclError aclrtResetDevice(int) { return 0; }
inline aclError aclFinalize() { return 0; }
"""
FIXTURE = r"""
struct Case { const char* name; };
void run_batch_then_assert(aclrtStream, OpsFftTest::TestStats& stats) {
    OpsFftTest::RunBatchTests(nullptr, stats, "op", std::vector<Case>{{"fft_case"}},
        [](aclrtStream, const Case&) { return true; });
    TEST_ASSERT(stats, false, "forced failure after a batch");
}
void run_assert_only(aclrtStream, OpsFftTest::TestStats& stats) {
    TEST_ASSERT(stats, false, "forced failure without a batch");
}
struct RegisterFixtures {
    RegisterFixtures() {
        OpsFftTest::TestRegistry::register_test("batch_then_assert", run_batch_then_assert);
        OpsFftTest::TestRegistry::register_test("assert_only", run_assert_only);
    }
} register_fixtures;
"""


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ orchestration")
    directory = tmp_path_factory.mktemp("cpp_exit_cleanup")
    acl = directory / "acl/acl.h"
    acl.parent.mkdir()
    acl.write_text(STUB_ACL, encoding="utf-8")
    source = directory / "runner.cpp"
    source.write_text(
        (ROOT / "tests/all_tests.cpp.in")
        .read_text(encoding="utf-8")
        .replace("@TEST_INCLUDES@", FIXTURE),
        encoding="utf-8",
    )
    executable = directory / "runner"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{directory}",
            f"-I{ROOT / 'tests'}",
            str(source),
            str(ROOT / "tests/test_common.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return executable


@pytest.mark.parametrize("failure", ["assert_only", "batch_then_assert"])
def test_abnormal_exit_cleanup_keeps_unowned_files(runner, tmp_path, failure):
    data = tmp_path / "op/tests/op_data"
    other = tmp_path / "other/tests/other_data"
    data.mkdir(parents=True)
    other.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text(
        "print('[PASS] fft_case: fixture')\n", encoding="utf-8"
    )
    unowned = [
        data / "measurements.bin",
        data / "fft_case_measurements.bin",
        data / "fft_case_b8_output.bin",
        other / "keep.bin",
    ]
    for path in unowned:
        path.write_bytes(b"keep")
    owned = [
        data / f"fft_case_{suffix}.bin"
        for suffix in ("input", "golden", "golden_forward", "output")
    ]
    for path in owned:
        path.write_bytes(b"owned")
    env = dict(
        os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER=failure
    )
    result = subprocess.run(
        [str(runner)], env=env, text=True, capture_output=True, check=False
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "abnormal exit" in result.stdout
    assert all(path.read_bytes() == b"keep" for path in unowned)
    if failure == "batch_then_assert":
        assert all(not path.exists() for path in owned)
