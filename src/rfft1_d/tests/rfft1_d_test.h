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
// 直连入口声明（issue #295/#298 直连覆盖用例；issue #330 门控后仅 arch32 TU
// 的直连分支需要）：rfft1_d.h 经 src/ 根 include 路径可见，仅含声明
#include "rfft1_d/rfft1_d.h"

struct R2CTestCase {
    std::string name;
    uint32_t n;
    uint32_t batch;
    // 0 = plan+exec 分发（默认）；1 = 直连 aclfftRfft1DR2CFft32（issue #295 覆盖
    // calcNum>=2 的配对行 Nyquist 实部，档位取 exec 分发域之外的 2 幂 n）。
    // 直连分支仅在定义 OPS_FFT_TEST_ARCH32_DIRECT_ENTRY 的 TU 编入（issue #330）
    int direct_entry = 0;
};

inline void run_r2c_vertical_layout_reject_test(aclrtStream stream, OpsFftTest::TestStats& stats) {
    TEST_CASE_BEGIN("vertical_layout_reject_r2c");
    constexpr uint32_t n = 256;
    constexpr uint32_t batch = 2;
    aclfftHandle plan = nullptr;
    bool all_ok = aclfftPlan1d(&plan, n, ACLFFT_R2C, batch, ACLFFT_VERTICAL) == ACLFFT_SUCCESS;
    if (all_ok && plan != nullptr) {
        all_ok = aclfftSetStream(plan, stream) == ACLFFT_SUCCESS;
        if (all_ok) {
            std::vector<float> input(n * batch, 1.0f);
            std::vector<aclfftComplex> output((n / 2 + 1) * batch);
            for (auto& value : output) {
                value.x = 7.0f;
                value.y = 9.0f;
            }
            aclfftResult result = aclfftExecR2C(plan, input.data(), output.data());
            all_ok = result == ACLFFT_NOT_IMPLEMENTED;
            for (const auto& value : output) {
                all_ok = all_ok && value.x == 7.0f && value.y == 9.0f;
            }
        }
    } else {
        all_ok = false;
    }
    if (plan != nullptr) {
        all_ok = aclfftDestroy(plan) == ACLFFT_SUCCESS && all_ok;
    }
    if (all_ok) {
        TEST_CASE_PASS_DETAIL(stats, "vertical_layout_reject_r2c",
                              "R2C VERTICAL batch>1 returns NOT_IMPLEMENTED without modifying output");
    } else {
        TEST_CASE_FAIL_DETAIL(stats, "vertical_layout_reject_r2c",
                              "R2C VERTICAL batch>1 was not rejected before writing output");
    }
}

inline bool run_r2c_case(aclrtStream stream, const R2CTestCase& tc) {
    std::string data_dir = OpsFftTest::GetDataRoot("rfft1_d");
    std::string input_file = data_dir + "/" + tc.name + "_input.bin";
    std::string output_file = data_dir + "/" + tc.name + "_output.bin";

    std::vector<float> input_flat;
    // 失败分支诊断输出（issue #400）：区分文件缺失/尺寸不符/入口调用失败，不再静默 return false
    if (!OpsFftTest::ReadFile(input_file, input_flat) || input_flat.empty()) {
        std::cerr << "  [ERROR] " << tc.name << ": input file missing or empty: " << input_file << std::endl;
        return false;
    }

    size_t total_input = static_cast<size_t>(tc.n) * static_cast<size_t>(tc.batch);
    if (input_flat.size() != total_input) {
        std::cerr << "  [ERROR] " << tc.name << ": input size mismatch: got " << input_flat.size()
                  << ", expected " << total_input << std::endl;
        return false;
    }

    size_t output_size = static_cast<size_t>(tc.n / 2 + 1) * static_cast<size_t>(tc.batch);
    std::vector<aclfftComplex> output(output_size);

    // 直连分支（issue #330）：aclfftRfft1DR2CFft32 仅在 arch32 源中定义，而本头被
    // arch32/arch35 测试 TU 共同编入（tests/CMakeLists.txt 仅剔除 _arch32 后缀
    // 翻译单元），无条件引用会使 950 开启 BUILD_TESTING 时链接 all_ops_test 报
    // undefined reference。仅在定义 OPS_FFT_TEST_ARCH32_DIRECT_ENTRY 的 TU
    // （arch32 测试）编入直连分支，arch35 保持 plan+exec 路径
#if defined(OPS_FFT_TEST_ARCH32_DIRECT_ENTRY)
    if (tc.direct_entry == 1) {
        if (aclfftRfft1DR2CFft32(input_flat.data(), reinterpret_cast<float*>(output.data()), tc.n, tc.batch, 1,
                                 stream) != ACL_SUCCESS) {
            std::cerr << "  [ERROR] " << tc.name << ": aclfftRfft1DR2CFft32 direct entry failed" << std::endl;
            return false;
        }
    } else
#endif
    {
        aclfftHandle plan;
        if (aclfftPlan1d(&plan, tc.n, ACLFFT_R2C, tc.batch, ACLFFT_HORIZONTAL) != ACLFFT_SUCCESS) {
            std::cerr << "  [ERROR] " << tc.name << ": aclfftPlan1d failed" << std::endl;
            return false;
        }
        auto res = aclfftExecR2C(plan, input_flat.data(), output.data());
        aclfftDestroy(plan);
        if (res != ACLFFT_SUCCESS) {
            std::cerr << "  [ERROR] " << tc.name << ": aclfftExecR2C failed, ret=" << res << std::endl;
            return false;
        }
    }

    std::vector<float> output_flat(output_size * 2);
    for (size_t i = 0; i < output_size; i++) {
        output_flat[i * 2] = output[i].x;
        output_flat[i * 2 + 1] = output[i].y;
    }
    // 写盘失败按用例失败处理（issue #249）：环境问题不再伪装成比对失败/假通过
    if (!OpsFftTest::WriteFile(output_file, output_flat)) {
        std::cerr << "  [ERROR] " << tc.name << ": output file write failed: " << output_file << std::endl;
        return false;
    }
    return true;
}

namespace Rfft1DApiIntegrationTest {
    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats);
}
