# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Test build.sh --test filter validation and alignment with tests/all_tests.cpp.in."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = ROOT / "build.sh"
ALL_TESTS_TEMPLATE = ROOT / "tests" / "all_tests.cpp.in"

EMPTY_NORMALIZED_FILTERS = (
    "",
    ",",
    ",,",
    "_",
    "-",
    "_-",
    " ",
    "\t",
    "\n",
    "\r",
    "\v",
    "\f",
    " \t\n\r\v\f",
    "_, -",
)

NONEMPTY_MATCHING_FILTERS = (
    "fft1_d",
    "fft1_d,, FFT-2D",
    ", _ - fft1_d",
    "-_fft1_d",
)

STUB_TEST_COMMON_H = r"""#pragma once
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
static inline int setenv(const char*, const char*, int) { return 0; }
#endif

using aclrtStream = void*;

namespace OpsFftTest {

struct TestStats {
    int total = 0;
    int passed = 0;
    int failed = 0;
};

inline TestStats g_global_stats;
inline std::vector<std::string> g_failed_cases;

struct TestEntry {
    const char* name;
    void (*func)(aclrtStream, TestStats&);
};

class TestRegistry {
public:
    static std::vector<TestEntry>& get_tests() {
        static std::vector<TestEntry> tests;
        return tests;
    }

    static void register_test(const char* name, void (*func)(aclrtStream, TestStats&)) {
        get_tests().push_back({name, func});
    }
};

struct ACLManager {
    static int init(aclrtStream& stream) {
        stream = nullptr;
        return 0;
    }

    static void finalize(aclrtStream&) {}
};

}  // namespace OpsFftTest

#define TEST_PRINT_HEADER(name) std::cout << "[RUN] " << (name) << std::endl
#define TEST_PRINT_RESULT(name, stats) std::cout << "[DONE] " << (name) << std::endl
#define TEST_PRINT_GLOBAL_RESULT() ((void)0)
#define TEST_PRINT_FAILED_CASES() ((void)0)
"""

TEST_FIXTURE_INCLUDES = r"""
static void run_dummy_test(aclrtStream, OpsFftTest::TestStats& stats) {
    stats.total += 1;
    stats.passed += 1;
    OpsFftTest::g_global_stats.total += 1;
    OpsFftTest::g_global_stats.passed += 1;
}

struct RegisterFilterAlignmentFixtures {
    RegisterFilterAlignmentFixtures() {
        OpsFftTest::TestRegistry::register_test("fft1_d_smoke", run_dummy_test);
        OpsFftTest::TestRegistry::register_test(",", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("_", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("-", run_dummy_test);
        OpsFftTest::TestRegistry::register_test(" ", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("\t", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("\n", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("\r", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("\v", run_dummy_test);
        OpsFftTest::TestRegistry::register_test("\f", run_dummy_test);
    }
} g_register_filter_alignment_fixtures;
"""


def _run_build_filter(test_filter: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(BUILD_SCRIPT), f"--test={test_filter}", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )


class BuildFilterTest(unittest.TestCase):
    def test_empty_normalized_filter(self):
        for test_filter in EMPTY_NORMALIZED_FILTERS:
            with self.subTest(test_filter=test_filter):
                result = _run_build_filter(test_filter)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(
                    "--test requires at least one non-empty filter token",
                    result.stdout + result.stderr,
                )

    def test_nonempty_normalized_filter(self):
        for test_filter in (*NONEMPTY_MATCHING_FILTERS, ", _ - a", "-a", "_a"):
            with self.subTest(test_filter=test_filter):
                result = _run_build_filter(test_filter)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_filter_separators_align_with_all_ops_test(self):
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ is required to verify tests/all_tests.cpp.in alignment")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "test_common.h").write_text(STUB_TEST_COMMON_H, encoding="utf-8")
            source = tmp_dir / "all_tests_runner.cpp"
            source.write_text(
                ALL_TESTS_TEMPLATE.read_text(encoding="utf-8").replace(
                    "@TEST_INCLUDES@", TEST_FIXTURE_INCLUDES
                ),
                encoding="utf-8",
            )
            executable = tmp_dir / ("all_tests_runner.exe" if os.name == "nt" else "all_tests_runner")
            subprocess.run(
                [compiler, "-std=c++17", f"-I{tmp_dir}", str(source), "-o", str(executable)],
                capture_output=True,
                text=True,
                check=True,
            )

            for test_filter in EMPTY_NORMALIZED_FILTERS:
                if not test_filter:
                    continue
                with self.subTest(empty_aligned_filter=test_filter):
                    env = dict(os.environ, OPS_FFT_TEST_FILTER=test_filter)
                    cpp_res = subprocess.run(
                        [str(executable)],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(cpp_res.returncode, 2, cpp_res.stdout + cpp_res.stderr)
                    self.assertIn("no test cases matched", cpp_res.stderr)
                    build_res = _run_build_filter(test_filter)
                    self.assertEqual(build_res.returncode, 1, build_res.stdout + build_res.stderr)

            for test_filter in NONEMPTY_MATCHING_FILTERS:
                with self.subTest(matching_aligned_filter=test_filter):
                    env = dict(os.environ, OPS_FFT_TEST_FILTER=test_filter)
                    cpp_res = subprocess.run(
                        [str(executable)],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(cpp_res.returncode, 0, cpp_res.stdout + cpp_res.stderr)
                    self.assertIn("[RUN] fft1_d_smoke", cpp_res.stdout)
                    build_res = _run_build_filter(test_filter)
                    self.assertEqual(build_res.returncode, 0, build_res.stdout + build_res.stderr)


def _run_build_ops(ops_arg: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(BUILD_SCRIPT), f"--ops={ops_arg}", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_and_validate_call(ops_value: str) -> str:
    return (
        "OPS=()\n"
        "while IFS= read -r line; do\n"
        '    OPS+=("$line")\n'
        f'done < <(parse_operators "{ops_value}")\n'
        'validate_operators "${OPS[@]}"'
    )


def _run_operator_helpers(call: str) -> subprocess.CompletedProcess:
    build_text = BUILD_SCRIPT.read_text(encoding="utf-8")
    # Extract parse_operators..validate_operators without running main
    start = build_text.index("parse_operators()")
    end = build_text.index("clean_build()")
    snippet = build_text[start:end]
    script = (
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'log_info() { echo "$*"; }\n'
        'log_error() { echo "[ERROR] $*" >&2; }\n'
        f"{snippet}\n"
        "get_available_operators() { echo fft1_d; echo rfft1_d; }\n"
        f"{call}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        helper_path = Path(tmp) / "run_ops_helper.sh"
        helper_path.write_text(script, encoding="utf-8", newline="\n")
        return subprocess.run(
            ["bash", str(helper_path)],
            capture_output=True,
            text=True,
            check=False,
        )


EMPTY_SEGMENT_OPS_CASES = (
    "fft1_d,",
    "fft1_d, ",
    ",fft1_d",
    " , fft1_d",
    "fft1_d,,rfft1_d",
    "fft1_d, , rfft1_d",
)


class BuildOpsValidationTest(unittest.TestCase):
    def test_empty_and_separator_only_ops_are_rejected(self):
        for ops_arg in ("", ",", ",,,", "   ", ", ,"):
            with self.subTest(ops_arg=ops_arg):
                result = _run_build_ops(ops_arg)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 1, output)
                self.assertIn(
                    "--ops requires a non-empty operator list",
                    output,
                )

    def test_empty_segment_ops_are_rejected(self):
        for ops_arg in EMPTY_SEGMENT_OPS_CASES:
            with self.subTest(ops_arg=ops_arg):
                result = _run_build_ops(ops_arg)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 1, output)
                self.assertIn(
                    "--ops contains an empty operator name",
                    output,
                )

    def test_validate_operators_rejects_empty_array_and_empty_element(self):
        empty_list_msg = "--ops requires a non-empty operator list"
        empty_name_msg = "--ops contains an empty operator name"
        cases = (
            ("empty_list", "validate_operators", empty_list_msg),
            ("single_empty_arg", 'validate_operators ""', empty_name_msg),
            (
                "whitespace_only_arg",
                'validate_operators "fft1_d" "   "',
                empty_name_msg,
            ),
            (
                "trailing_empty_from_parse",
                _parse_and_validate_call("fft1_d,"),
                empty_name_msg,
            ),
        )
        for label, call, expected_msg in cases:
            with self.subTest(case=label):
                result = _run_operator_helpers(call)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 1, output)
                self.assertIn(expected_msg, output)

    def test_validate_operators_accepts_valid_and_spaced_lists(self):
        cases = (
            ("single_op", "validate_operators fft1_d"),
            ("multi_ops", "validate_operators fft1_d rfft1_d"),
            (
                "spaced_ops_from_parse",
                _parse_and_validate_call("fft1_d, rfft1_d"),
            ),
        )
        for label, call in cases:
            with self.subTest(case=label):
                result = _run_operator_helpers(call)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)

    def test_valid_ops_still_accepted(self):
        for ops_arg in ("all", "fft1_d", "fft1_d,rfft1_d", "fft1_d, rfft1_d"):
            with self.subTest(ops_arg=ops_arg):
                result = _run_build_ops(ops_arg)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)


if __name__ == "__main__":
    unittest.main()
