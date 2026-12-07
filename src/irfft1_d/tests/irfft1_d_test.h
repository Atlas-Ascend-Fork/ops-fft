/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "test_common.h"
#include "cann_ops_fft.h"

struct C2RTestCase {
    std::string name;
    uint32_t n;
    uint32_t batch;
};

inline void run_c2r_vertical_layout_reject_test(aclrtStream stream, OpsFftTest::TestStats& stats) {
    TEST_CASE_BEGIN("vertical_layout_reject_c2r");
    constexpr uint32_t n = 256;
    constexpr uint32_t batch = 2;
    aclfftHandle plan = nullptr;
    bool all_ok = aclfftPlan1d(&plan, n, ACLFFT_C2R, batch, ACLFFT_VERTICAL) == ACLFFT_SUCCESS;
    if (all_ok && plan != nullptr) {
        all_ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS;
        if (all_ok) {
            std::vector<aclfftComplex> input((n / 2 + 1) * batch, {1.0f, 0.0f});
            std::vector<float> output(n * batch, 7.0f);
            aclfftResult result = aclfftExecC2R(plan, input.data(), output.data());
            all_ok = result == ACLFFT_NOT_IMPLEMENTED;
            for (float value : output) {
                all_ok = all_ok && value == 7.0f;
            }
        }
    } else {
        all_ok = false;
    }
    if (plan != nullptr) {
        all_ok = aclfftDestroy(plan) == ACLFFT_SUCCESS && all_ok;
    }
    if (all_ok) {
        TEST_CASE_PASS_DETAIL(stats, "vertical_layout_reject_c2r",
                              "C2R VERTICAL batch>1 returns NOT_IMPLEMENTED without modifying output");
    } else {
        TEST_CASE_FAIL_DETAIL(stats, "vertical_layout_reject_c2r",
                              "C2R VERTICAL batch>1 was not rejected before writing output");
    }
}

inline bool run_c2r_case(aclrtStream stream, const C2RTestCase& tc) {
    std::string data_dir = OpsFftTest::GetDataRoot("irfft1_d");
    std::string input_file = data_dir + "/" + tc.name + "_input.bin";
    std::string output_file = data_dir + "/" + tc.name + "_output.bin";

    std::vector<float> input_flat;
    // 失败分支诊断输出（issue #400）：区分文件缺失/尺寸不符/入口调用失败，不再静默 return false
    if (!OpsFftTest::ReadFile(input_file, input_flat) || input_flat.empty()) {
        std::cerr << "  [ERROR] " << tc.name << ": input file missing or empty: " << input_file << std::endl;
        return false;
    }

    size_t input_complex_count = static_cast<size_t>(tc.n / 2 + 1) * static_cast<size_t>(tc.batch);
    size_t total_input = input_complex_count * 2;
    if (input_flat.size() != total_input) {
        std::cerr << "  [ERROR] " << tc.name << ": input size mismatch: got " << input_flat.size()
                  << ", expected " << total_input << std::endl;
        return false;
    }

    size_t output_size = static_cast<size_t>(tc.n) * static_cast<size_t>(tc.batch);
    std::vector<aclfftComplex> input_complex(input_complex_count);
    for (size_t i = 0; i < input_complex_count; i++) {
        input_complex[i].x = input_flat[i * 2];
        input_complex[i].y = input_flat[i * 2 + 1];
    }

    std::vector<float> output(output_size);
    aclfftHandle plan;
    if (aclfftPlan1d(&plan, tc.n, ACLFFT_C2R, tc.batch, ACLFFT_HORIZONTAL) != ACLFFT_SUCCESS) {
        std::cerr << "  [ERROR] " << tc.name << ": aclfftPlan1d failed" << std::endl;
        return false;
    }
    auto res = aclfftExecC2R(plan, input_complex.data(), output.data());
    aclfftDestroy(plan);
    if (res != ACLFFT_SUCCESS) {
        std::cerr << "  [ERROR] " << tc.name << ": aclfftExecC2R failed, ret=" << res << std::endl;
        return false;
    }

    // 写盘失败按用例失败处理（issue #249）：环境问题不再伪装成比对失败/假通过
    if (!OpsFftTest::WriteFile(output_file, output)) {
        std::cerr << "  [ERROR] " << tc.name << ": output file write failed: " << output_file << std::endl;
        return false;
    }
    return true;
}

namespace Irfft1DApiIntegrationTest {
    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats);
}
