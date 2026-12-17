/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rfft1_d_test.h"
#include <cmath>
#include <limits>

namespace Rfft1DApiIntegrationTest {
    static void run_fast_dft_last_bin_test(aclrtStream stream, OpsFftTest::TestStats& stats)
    {
        TEST_CASE_BEGIN("fast_dft_last_bin");
        bool ok = true;
        // Exercise dense and padded matrices, plus an odd length with no Nyquist bin.
        for (uint32_t n : {8U, 10U, 17U}) {
            constexpr float amplitude = 0x1p50f;
            std::vector<float> input(n, 0.0f);
            std::vector<float> output(2 * (n / 2 + 1));
            input[n - 1] = amplitude;
            const double scales[] = {1.0, 1.0 / std::sqrt(n), 1.0 / n};
            for (int32_t norm = 0; norm < 3; ++norm) {
                if (aclfftRfft1D(input.data(), output.data(), n, norm, 1, stream) != ACL_SUCCESS) {
                    ok = false;
                    break;
                }
                const double scale = amplitude * scales[norm];
                if (n % 2 == 0) {
                    ok = ok && std::abs(output[n] / scale + 1.0) < 1e-5 && output[n + 1] == 0.0f;
                } else {
                    const double expected = std::sin(std::acos(-1.0) / n);
                    ok = ok && std::abs(output.back() / scale - expected) < 1e-5;
                }
            }
        }
        if (ok) {
            TEST_CASE_PASS_DETAIL(stats, "fast_dft_last_bin", "even and odd FastDFT endpoints match");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "fast_dft_last_bin", "unexpected last FastDFT bin");
        }
    }

    // issue #408: 对照 arch32 的 entry_reject_regression（rfft1_d_test_arch32.cpp，
    // #227 引入），aclfftRfft1D（FastDFT 直连入口）在 rfft1_d_fast_dft.cpp 有 6 道
    // 负向守卫（空指针/n==0/n>4096/norm 非法/batches==0/batches>INT32_MAX），arch35
    // 测试此前仅正向精度用例、零拒绝断言——入口校验被重构删除时 950 侧 UT 仍全绿
    // （#147/#284 同类先例）。逐一断言既有校验链的错误码
    static void run_entry_reject_regression_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("entry_reject_regression");
        float dummy = 0.0f;
        bool all_ok = true;
        // 1) 空指针拒绝（issue #76 同族口径）
        if (aclfftRfft1D(nullptr, &dummy, 256, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1D(&dummy, nullptr, 256, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 2) n==0 拒绝
        if (aclfftRfft1D(&dummy, &dummy, 0, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 3) n 上界拒绝（FastDFT 支持域 (0, 4096]）
        if (aclfftRfft1D(&dummy, &dummy, 4097, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 4) norm 值域拒绝（0=BACKWARD/1=ORTHO/2=FORWARD，issue #118 口径）
        if (aclfftRfft1D(&dummy, &dummy, 256, 3, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1D(&dummy, &dummy, 256, -1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 5) batches==0 拒绝（issue #226）
        if (aclfftRfft1D(&dummy, &dummy, 256, 0, 0, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 6) batches 上界拒绝（issue #516）：超 INT32_MAX 时内核 uint32 重构
        // totalBatches/batchesPerCoreCeil 回绕（整除组合设备侧除零、非整除组合
        // 批数错值致输出未写仍返回成功），入口对齐 fft2_d_dd #324/#513 fft_n
        // 同族上界门禁
        if (aclfftRfft1D(&dummy, &dummy, 256, 0, 0x80000000u, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1D(&dummy, &dummy, 256, 0, 0xFFFFFFFFu, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "entry_reject_regression",
                                  "all aclfftRfft1D reject paths return ACL_ERROR_INVALID_PARAM");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "entry_reject_regression",
                                  "some reject path missing or wrong error code (see build log)");
        }
    }

    static void run_large_impulse_test(aclrtStream stream, OpsFftTest::TestStats& stats)
    {
        TEST_CASE_BEGIN("r2c_large_impulse");
        constexpr int n = 2048;
        std::vector<float> input(n, 0.0f);
        std::vector<aclfftComplex> output(n / 2 + 1);
        aclfftHandle plan = nullptr;
        bool ok = aclfftPlan1d(&plan, n, ACLFFT_R2C, 1, ACLFFT_HORIZONTAL) == ACLFFT_SUCCESS;
        if (ok) {
            ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS;
            for (float amplitude : {0x1p127f, -0x1p127f, std::numeric_limits<float>::min()}) {
                if (!ok) {
                    break;
                }
                input[0] = amplitude;
                ok = aclfftExecR2C(plan, input.data(), output.data()) == ACLFFT_SUCCESS;
                for (const auto& bin : output) {
                    if (bin.x != amplitude || bin.y != 0.0f) {
                        ok = false;
                        break;
                    }
                }
            }
            ok = aclfftDestroy(plan) == ACLFFT_SUCCESS && ok;
        }
        if (ok) {
            TEST_CASE_PASS_DETAIL(stats, "r2c_large_impulse", "all frequency bins match the real impulse");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "r2c_large_impulse", "R2C failed or changed a finite impulse");
        }
    }

    // Exact quarter-turn impulse probe shared by both real-input paths:
    // r2c_quarter_turn (real Stockham, n=2048) and fast_dft_quarter_turn
    // (FastDFT domain, issue #792 acceptance gap — n<=1024 consumes the host
    // DFT matrix from Rfft1DDftGen, whose quadrant roots must stay exact; a
    // cos/sin regression turns the exact zeros below into ~A*6e-17 noise that
    // the tolerance-based FastDFT cases cannot see). Impulse 2^70 at n/4 makes
    // the output bins follow the exact four-phase cycle, asserted element-wise.
    static bool CheckQuarterTurnImpulse(aclrtStream stream, int32_t n)
    {
        constexpr float amplitude = 0x1p70f;
        std::vector<float> input(n, 0.0f);
        std::vector<aclfftComplex> output(n / 2 + 1);
        input[n / 4] = amplitude;
        aclfftHandle plan = nullptr;
        if (aclfftPlan1d(&plan, n, ACLFFT_R2C, 1, ACLFFT_HORIZONTAL) != ACLFFT_SUCCESS) {
            return false;
        }
        bool ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS &&
                  aclfftExecR2C(plan, input.data(), output.data()) == ACLFFT_SUCCESS;
        aclfftDestroy(plan);
        if (!ok) {
            return false;
        }
        constexpr float real[] = {amplitude, 0.0f, -amplitude, 0.0f};
        constexpr float imag[] = {0.0f, -amplitude, 0.0f, amplitude};
        for (int i = 0; i <= n / 2; ++i) {
            if (output[i].x != real[i % 4] || output[i].y != imag[i % 4]) {
                return false;
            }
        }
        return true;
    }

    static bool CheckFastDftBatchRows(aclrtStream stream, int batches)
    {
        constexpr int n = 256;
        constexpr int bins = n / 2 + 1;
        std::vector<float> input(batches * n, 0.0f);
        std::vector<aclfftComplex> output(batches * bins);
        // A different impulse at index zero for each row detects missing and repeated rows.
        for (int row = 0; row < batches; ++row) {
            input[row * n] = static_cast<float>(row + 1);
        }
        aclfftHandle plan = nullptr;
        if (aclfftPlan1d(&plan, n, ACLFFT_R2C, batches, ACLFFT_HORIZONTAL) != ACLFFT_SUCCESS) {
            return false;
        }
        bool ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS &&
                  aclfftExecR2C(plan, input.data(), output.data()) == ACLFFT_SUCCESS;
        aclfftDestroy(plan);
        if (!ok) {
            return false;
        }
        for (int row = 0; row < batches; ++row) {
            for (int bin = 0; bin < bins; ++bin) {
                const auto& value = output[row * bins + bin];
                if (value.x != input[row * n] || value.y != 0.0f) {
                    return false;
                }
            }
        }
        return true;
    }

    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats) {
        std::vector<R2CTestCase> cases = {
            // FFT takes priority for these sizes: n > 1024 and all prime factors are in {2, 3, 5, 7}.
            {"r2c_n2048",  2048,  1},
            {"r2c_n4096",  4096,  1},
            {"r2c_n2100",  2100,  1},
            // issue #408: odd-n FastDFT coverage (documented 1<=n<=1024 lower
            // segment of the FastDFT domain; 999 hits the n%16 in 1..8 matrix
            // branch, 1023 the zero-padded branch)
            {"r2c_n999",   999,   1},
            {"r2c_n1023",  1023,  1},
            // FFT also handles these sizes above the FastDFT limit of 4096.
            {"r2c_n5040",  5040,  1},
            {"r2c_n25200", 25200, 1},
        };
        OpsFftTest::RunBatchTests(stream, stats, "rfft1_d", cases, run_r2c_case);
        run_large_impulse_test(stream, stats);
        run_entry_reject_regression_test(stats);
        run_r2c_vertical_layout_reject_test(stream, stats);
        run_fast_dft_last_bin_test(stream, stats);
        TEST_CASE_BEGIN("r2c_quarter_turn");
        if (CheckQuarterTurnImpulse(stream, 2048)) {
            TEST_CASE_PASS_DETAIL(stats, "r2c_quarter_turn", "exact quarter-turn components");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "r2c_quarter_turn", "incorrect quarter-turn components");
        }

        TEST_CASE_BEGIN("fast_dft_quarter_turn");
        // 1024 exercises the padded matrix branch (n%16==0), 1000 the dense branch
        // (n%16==8); both stay in the FastDFT domain (n<=1024).
        if (CheckQuarterTurnImpulse(stream, 1024) && CheckQuarterTurnImpulse(stream, 1000)) {
            TEST_CASE_PASS_DETAIL(stats, "fast_dft_quarter_turn",
                                  "exact quarter-turn components in the FastDFT domain");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "fast_dft_quarter_turn",
                                  "incorrect quarter-turn components in the FastDFT domain");
        }

        TEST_CASE_BEGIN("fast_dft_batch_rows");
        if (CheckFastDftBatchRows(stream, 3) && CheckFastDftBatchRows(stream, 65)) {
            TEST_CASE_PASS_DETAIL(stats, "fast_dft_batch_rows", "all batch rows have their own spectrum");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "fast_dft_batch_rows", "missing or incorrect batch row");
        }
    }
}

REGISTER_OP_TEST(Rfft1DApiIntegration)
