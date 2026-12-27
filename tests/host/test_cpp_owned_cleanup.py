# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the real C++ test orchestration with disposable files and no device code."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = ("input", "golden", "golden_forward", "output")
FIXTURE = r'''
namespace OpsFftTest {
TestStats g_global_stats;
std::vector<std::string> g_failed_cases;
// The fixture supplies only runtime lifecycle and callback outcomes, not FFT execution.
int ACLManager::init(aclrtStream& stream) { stream = nullptr; return 0; }
void ACLManager::finalize(aclrtStream&) {}
}
struct Case { const char* name; };
void run_selected(aclrtStream stream, OpsFftTest::TestStats& stats) {
    std::vector<Case> cases;
    const char* name = std::getenv("FIXTURE_CASE_NAME");
    if (!std::getenv("FIXTURE_EMPTY_BATCH")) cases.push_back({name ? name : "fft_case"});
    if (std::getenv("FIXTURE_SECOND_CASE")) cases.push_back({"other"});
    OpsFftTest::RunBatchTests(stream, stats, "selected", cases,
        [](aclrtStream, const Case&) { return std::getenv("FIXTURE_RUN_FAIL") == nullptr; });
}
void run_skipped(aclrtStream, OpsFftTest::TestStats&) { std::exit(99); }
void run_repeated(aclrtStream stream, OpsFftTest::TestStats& stats) {
    int calls = 0;
    OpsFftTest::RunBatchTests(stream, stats, "selected", std::vector<Case>{{"fft_case"}, {"fft_case"}},
        [&](aclrtStream, const Case&) { return ++calls == 2; });
}
struct RegisterFixtures {
    RegisterFixtures() {
        OpsFftTest::TestRegistry::register_test("selected", run_selected);
        OpsFftTest::TestRegistry::register_test("skipped", run_skipped);
        OpsFftTest::TestRegistry::register_test("repeated", run_repeated);
    }
} register_fixtures;
'''


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ orchestration")
    directory = tmp_path_factory.mktemp("cpp_cleanup")
    acl = directory / "acl/acl.h"
    acl.parent.mkdir()
    acl.write_text("#pragma once\nusing aclrtStream = void*;\n", encoding="utf-8")
    source = directory / "runner.cpp"
    source.write_text((ROOT / "tests/all_tests.cpp.in").read_text(encoding="utf-8").replace(
        "@TEST_INCLUDES@", FIXTURE), encoding="utf-8")
    executable = directory / "runner"
    subprocess.run([compiler, "-std=c++17", f"-I{directory}", f"-I{ROOT / 'tests'}",
                    str(source), "-o", str(executable)], check=True, capture_output=True, text=True)
    return executable


def test_empty_batch_does_not_launch_full_suite(runner, tmp_path):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    for script in ("gen_data.py", "compare_data.py"):
        (data / script).write_text("from pathlib import Path\nPath(__file__ + '.ran').touch()\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected",
               FIXTURE_EMPTY_BATCH="1")
    result = subprocess.run([str(runner)], env=env, capture_output=True, check=False)
    assert result.returncode == 2
    assert not list(data.glob("*.ran"))


@pytest.mark.parametrize("failure", ["none", "generation", "callback", "comparison"])
def test_runner_cleans_only_executed_case_files(runner, tmp_path, failure):
    root = tmp_path / "test root's space"
    data = root / "selected/tests/selected_data"
    skipped = root / "skipped/tests/skipped_data"
    data.mkdir(parents=True)
    skipped.mkdir(parents=True)
    # Stand-in scripts avoid FFT generation; the C++ runner and cleanup are unchanged.
    generate = "raise SystemExit(3)\n" if failure == "generation" else "pass\n"
    (data / "gen_data.py").write_text(generate, encoding="utf-8")
    compare = "raise SystemExit(3)\n" if failure == "comparison" else "print('[PASS] fft_case: fixture')\n"
    (data / "compare_data.py").write_text(compare, encoding="utf-8")
    owned = [data / f"fft_case_{suffix}.bin" for suffix in SUFFIXES]
    for path in owned:
        path.write_bytes(b"disposable owned file")
    preserved = [data / "measurements.bin", data / "fft_case_measurements.bin",
                 data / "fft_case_b8_output.bin", skipped / "skipped_output.bin", root / "measurements.bin"]
    for path in preserved:
        path.write_bytes(b"preserve this fixture")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(root), OPS_FFT_TEST_FILTER="selected")
    env.pop("FIXTURE_RUN_FAIL", None)
    if failure == "callback":
        env["FIXTURE_RUN_FAIL"] = "1"
    result = subprocess.run([str(runner)], env=env, text=True, capture_output=True, check=False)
    assert result.returncode == (0 if failure == "none" else 1), result.stdout + result.stderr
    if failure == "generation":
        assert "Golden data generation failed" in result.stdout
    assert "[SKIP] skipped" in result.stdout
    assert all(not path.exists() for path in owned)
    assert all(path.exists() and path.read_bytes() == b"preserve this fixture" for path in preserved)


def test_batch_comparison_requires_a_verdict_separator(runner, tmp_path):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text("print('[PASS]xfft_case: other')\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected")
    env.pop("FIXTURE_RUN_FAIL", None)
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "No compare result found" in result.stdout


@pytest.mark.parametrize("first,second", [("FAIL", "PASS"), ("PASS", "FAIL")])
def test_batch_comparison_preserves_failure(runner, tmp_path, first, second):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text(
        f"print('[{first}] fft_case: first')\nprint('[{second}] fft_case: second')\n",
        encoding="utf-8",
    )
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected")
    env.pop("FIXTURE_RUN_FAIL", None)
    result = subprocess.run([str(runner)], env=env, capture_output=True, check=False)
    assert result.returncode == 1


@pytest.mark.parametrize("exit_code", [1, 3])
def test_comparison_cannot_exit_unsuccessfully_after_all_pass(runner, tmp_path, exit_code):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text(
        f"print('[PASS] fft_case: fixture')\nraise SystemExit({exit_code})\n", encoding="utf-8"
    )
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected")
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"Comparison script exited {exit_code}" in result.stdout
    assert "[PASS] fixture" not in result.stdout


def test_comparison_exit_one_preserves_individual_results(runner, tmp_path):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text(
        "print('[PASS] fft_case: valid')\nprint('[FAIL] other: mismatch')\nraise SystemExit(1)\n",
        encoding="utf-8",
    )
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected",
               FIXTURE_SECOND_CASE="1")
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "[PASS] valid" in result.stdout
    assert "[FAIL] mismatch" in result.stdout


def test_repeated_case_cannot_hide_failed_callback(runner, tmp_path):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("pass\n", encoding="utf-8")
    (data / "compare_data.py").write_text("print('[PASS] fft_case: ok')\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="repeated")
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert result.stdout.count("NPU execution failed") == 1


@pytest.mark.parametrize(
    "name",
    ["", "   ", "first,second", " fft_case", ".", "..", "../other", "dir/case", r"..\other", "C:other", "case:1"],
)
def test_invalid_batch_name_does_not_launch_generator(runner, tmp_path, name):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("from pathlib import Path\nPath('ran').touch()\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected",
               FIXTURE_CASE_NAME=name)
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert not (data / "ran").exists()
    assert result.returncode == 1
    assert "Invalid batch case name" in result.stdout


def test_path_traversal_case_name_preserves_outside_files(runner, tmp_path):
    data = tmp_path / "selected/tests/selected_data"
    data.mkdir(parents=True)
    outside = tmp_path / "selected/tests/other_output.bin"
    outside.write_bytes(b"preserve outside data_dir")
    (data / "gen_data.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path), OPS_FFT_TEST_FILTER="selected",
               FIXTURE_CASE_NAME="../other")
    result = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=False)
    assert outside.exists() and outside.read_bytes() == b"preserve outside data_dir"
    assert result.returncode == 1
    assert "Invalid batch case name" in result.stdout
