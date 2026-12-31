/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include "irfft1_d_test.h"

namespace Irfft1DApiIntegrationTest {
    static bool RunC2R(aclrtStream stream, std::vector<aclfftComplex>& input, std::vector<float>& output)
    {
        const int n = static_cast<int>(output.size());
        aclfftHandle plan = nullptr;
        if (aclfftPlan1d(&plan, n, ACLFFT_C2R, 1, ACLFFT_HORIZONTAL) != ACLFFT_SUCCESS) {
            return false;
        }
        bool ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS &&
                  aclfftExecC2R(plan, input.data(), output.data()) == ACLFFT_SUCCESS;
        aclfftDestroy(plan);
        return ok;
    }

    static bool CheckC2RQuarterTurn(aclrtStream stream)
    {
        constexpr int n = 2048;
        constexpr float amplitude = 0x1p70f;
        std::vector<aclfftComplex> input(n / 2 + 1);
        std::vector<float> output(n);
        input[n / 4].x = amplitude;
        if (!RunC2R(stream, input, output)) {
            return false;
        }
        constexpr float expected[] = {2 * amplitude, 0.0f, -2 * amplitude, 0.0f};
        for (int i = 0; i < n; ++i) {
            if (output[i] != expected[i % 4]) {
                return false;
            }
        }
        return true;
    }

    // The five-point inverse is scale * {-1, -1, 1, -1, 1}, repeated 256 times.
    // For sample 3 the first four terms overflow before the final cancellation.
    static bool CheckC2RPartialSum(aclrtStream stream)
    {
        constexpr int n = 1280;
        constexpr int period = 5;
        constexpr float scale = 0x1.cp127f;
        std::vector<aclfftComplex> input(n / 2 + 1, {0.0f, 0.0f});
        input[0].x = -0.2f * scale;
        input[n / period] = {-0.2f * scale, 0.145308506f * scale};
        input[2 * n / period] = {-0.2f * scale, 0.615536707f * scale};

        std::vector<float> output(n);
        if (!RunC2R(stream, input, output)) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            float expected = (i % period == 2 || i % period == 4) ? scale : -scale;
            if (!std::isfinite(output[i]) || std::abs(output[i] / expected - 1.0f) > 1e-5f) {
                return false;
            }
        }
        return true;
    }

    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats) {
        std::vector<C2RTestCase> cases = {
            // c2r radix-mix (n>1024) -> arch35/fft/ : fft_c2r_multi_core
            {"c2r_n2100", 2100, 1},
            {"c2r_n5040", 5040, 1},
            // c2r small n (n<=1024, issue #1168) -> arch35/fft/ : fft_c2r_multi_core;
            // mirror the arch32 small-n matrix: power-of-two (512), boundary (1024),
            // odd pure-3 (729) and mixed {2,5} (1000) representative points
            {"c2r_small_n512", 512, 1},
            {"c2r_small_n729", 729, 1},
            {"c2r_small_n1000", 1000, 1},
            {"c2r_small_n1024", 1024, 2},
        };
        OpsFftTest::RunBatchTests(stream, stats, "irfft1_d", cases, run_c2r_case);
        run_c2r_vertical_layout_reject_test(stream, stats);
        TEST_CASE_BEGIN("c2r_quarter_turn");
        if (CheckC2RQuarterTurn(stream)) {
            TEST_CASE_PASS_DETAIL(stats, "c2r_quarter_turn", "exact quarter-turn components");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "c2r_quarter_turn", "incorrect quarter-turn components");
        }

        TEST_CASE_BEGIN("c2r_partial_sum");
        if (CheckC2RPartialSum(stream)) {
            TEST_CASE_PASS_DETAIL(stats, "c2r_partial_sum", "finite radix-5 output preserved");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "c2r_partial_sum", "unexpected radix-5 inverse result");
        }
    }
}

REGISTER_OP_TEST(Irfft1DApiIntegration)
