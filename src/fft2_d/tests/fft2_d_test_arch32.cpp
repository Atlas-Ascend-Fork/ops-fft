/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft2_d_test.h"
#include "fft2_d/fft2_d.h"

namespace Fft2DApiIntegrationTest {
    // 前置声明：调用点位于 run_all_tests 内，而定义在其后（static 内部链接，
    // 调用点之前必须有可见声明，否则编译失败）
    static void run_makeplan2d_type_reject_test(OpsFftTest::TestStats& stats);
    static void run_makeplan2d_size_reject_test(OpsFftTest::TestStats& stats);
    static void run_fft2dd_entry_reject_test(OpsFftTest::TestStats& stats);

    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats) {
        std::vector<C2C2DTestCase> cases = {
            // c2c 2D radix-2 fused (32-128) -> arch32/dd/ : dd
            {"dd_32x32_forward",    32,  32,  1, ACLFFT_FORWARD},
            {"dd_32x64_forward",    32,  64,  1, ACLFFT_FORWARD},
            {"dd_64x64_forward",    64,  64,  1, ACLFFT_FORWARD},
            {"dd_64x128_forward",   64,  128, 1, ACLFFT_FORWARD},
            {"dd_128x128_forward",  128, 128, 1, ACLFFT_FORWARD},
            {"dd_32x32_backward",   32,  32,  1, ACLFFT_BACKWARD},
            {"dd_64x64_backward",   64,  64,  1, ACLFFT_BACKWARD},
            {"dd_128x128_backward", 128, 128, 1, ACLFFT_BACKWARD},
            // 混合尺寸反向用例（issue #465）：backward 仅覆盖方阵 {32,32}/{64,64}/
            // {128,128}，P/Q 矩阵符号组合与 forward 不同而混合尺寸反向无对拍，
            // 补 {32,64}/{64,128}/{128,64} 三个组合（128x64 同时补齐
            // CalcBatchNumsPerLoop=1 档位的用例空缺）
            {"dd_32x64_backward",   32,  64,  1, ACLFFT_BACKWARD},
            {"dd_64x128_backward",  64,  128, 1, ACLFFT_BACKWARD},
            {"dd_128x64_backward",  128, 64,  1, ACLFFT_BACKWARD},
            // 多 batch 用例（issue #125）：覆盖 CalcBatchNumsPerLoop 全部 6 种
            // batchNumsPerLoop>1 组合，命中 SeparateRITWOMultiBatch /
            // MatmulWithSpecialTransfer 内核路径
            {"dd_128x32_forward_b2",  128, 32,  2, ACLFFT_FORWARD},
            {"dd_64x64_forward_b2",   64,  64,  2, ACLFFT_FORWARD},
            {"dd_64x32_forward_b4",   64,  32,  4, ACLFFT_FORWARD},
            {"dd_32x128_forward_b2",  32,  128, 2, ACLFFT_FORWARD},
            {"dd_32x64_forward_b4",   32,  64,  4, ACLFFT_FORWARD},
            {"dd_32x32_forward_b8",   32,  32,  8, ACLFFT_FORWARD},
            {"dd_64x64_backward_b2",  64,  64,  2, ACLFFT_BACKWARD},
            // L2 大循环分支用例（issue #465）：内核 loop_count = ceil(batch /
            // batchNumsPerLoop) > L2_CACHE_LOOP_NUM(500) 时进入 big_loop 分档
            // （VEC/CUBE 两侧偏移口径刻意不同），存量用例最大 loop_count=8 全部
            // 走小循环分支，大循环零触达；补 128x64（batchNumsPerLoop=1 档位 +
            // loop_count=1002）与 32x32（loop_count=501）两档触发
            // 64x64 forward batch=1002（batchNumsPerLoop=2 档位、loop_count=501、
            // 尾段 2 batch）：曾因 big_loop 尾段窗口复用与 pass1 B-load 的跨 pipe
            // 冒险实测错果（首错 idx=8192000 恰为尾段首 batch），issue #498 于
            // 内核增加 phase 边界屏障后补充覆盖
            {"dd_128x64_forward_b1002", 128, 64,  1002, ACLFFT_FORWARD},
            {"dd_32x32_forward_b4004",  32,  32,  4004, ACLFFT_FORWARD},
            {"dd_64x64_forward_b1002",  64,  64,  1002, ACLFFT_FORWARD},
        };
        OpsFftTest::RunBatchTests(stream, stats, "fft2_d", cases, run_c2c_2d_case);
        run_makeplan2d_type_reject_test(stats);
        run_makeplan2d_size_reject_test(stats);
        run_fft2dd_entry_reject_test(stats);
    }

    // issue #208: aclfftMakePlan2d 创建期拒绝当前无 2D 执行实现的类型
    //（Z2Z/D2Z/R2C/C2R），错误码 ACLFFT_NOT_SUPPORTED，plan 不被置为已初始化，
    // 与 aclfftPlan2d/aclfftMakePlan1d 门禁口径一致
    static void run_makeplan2d_type_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("makeplan2d_type_reject");
        bool all_ok = true;
        const aclfftType unsupported_types[] = {ACLFFT_Z2Z, ACLFFT_D2Z, ACLFFT_Z2D, ACLFFT_R2C, ACLFFT_C2R};
        for (aclfftType type : unsupported_types) {
            aclfftHandle plan = nullptr;
            if (aclfftCreate(&plan) != ACLFFT_SUCCESS) {
                all_ok = false;
                continue;
            }
            size_t workSize = 0;
            aclfftResult res = aclfftMakePlan2d(plan, 1, 64, 64, type, &workSize);
            if (res != ACLFFT_NOT_SUPPORTED) {
                all_ok = false;
            }
            aclfftDestroy(plan);
        }
        // C2C 正常路径不受影响
        aclfftHandle plan = nullptr;
        if (aclfftCreate(&plan) == ACLFFT_SUCCESS) {
            size_t workSize = 0;
            if (aclfftMakePlan2d(plan, 1, 64, 64, ACLFFT_C2C, &workSize) != ACLFFT_SUCCESS) {
                all_ok = false;
            }
            aclfftDestroy(plan);
        } else {
            all_ok = false;
        }
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "makeplan2d_type_reject",
                                   "MakePlan2d rejects Z2Z/D2Z/Z2D/R2C/C2R with ACLFFT_NOT_SUPPORTED; C2C unaffected");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "makeplan2d_type_reject",
                                   "MakePlan2d type gate mismatch (see build log)");
        }
    }

    // issue #286: aclfftMakePlan2d 创建期按执行层支持域校验尺寸——2D 执行层仅
    // {32,64,128}×{32,64,128} 有 DD 实现，非 DD 尺寸（如 100×100）原先创建成功、
    // 直到 aclfftExecC2C 才报 NOT_SUPPORTED，错误暴露时点后移
    static void run_makeplan2d_size_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("makeplan2d_size_reject");
        bool all_ok = true;
        const int unsupported_sizes[][2] = {{100, 100}, {32, 100}, {100, 32}, {256, 256}, {64, 48}, {16, 32}};
        for (const auto& sz : unsupported_sizes) {
            aclfftHandle plan = nullptr;
            if (aclfftCreate(&plan) != ACLFFT_SUCCESS) {
                all_ok = false;
                continue;
            }
            size_t workSize = 0;
            if (aclfftMakePlan2d(plan, 1, sz[0], sz[1], ACLFFT_C2C, &workSize) != ACLFFT_NOT_SUPPORTED) {
                all_ok = false;
            }
            aclfftDestroy(plan);
        }
        // DD 合法组合创建行为不变
        aclfftHandle plan = nullptr;
        if (aclfftCreate(&plan) == ACLFFT_SUCCESS) {
            size_t workSize = 0;
            if (aclfftMakePlan2d(plan, 1, 32, 128, ACLFFT_C2C, &workSize) != ACLFFT_SUCCESS) {
                all_ok = false;
            }
            aclfftDestroy(plan);
        } else {
            all_ok = false;
        }
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "makeplan2d_size_reject",
                                   "MakePlan2d rejects non-DD sizes at creation; DD combos unaffected");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "makeplan2d_size_reject",
                                   "MakePlan2d size gate mismatch (see build log)");
        }
    }

    // issue #227: aclfftFft2DDd 入口级校验（#193 落地的 isForward/batches==0 守卫）
    // 此前无 UT——对照 fft1_d entry_reject_regression 口径补齐，防止校验被重构删除
    static void run_fft2dd_entry_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("fft2dd_entry_reject");
        float dummy = 0.0f;
        bool all_ok = true;
        // 1) 空指针拒绝（issue #53）
        if (aclfftFft2DDd(nullptr, &dummy, 64, 64, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 2) isForward 域拒绝（issue #193，对齐 1D #147/#167 口径）
        if (aclfftFft2DDd(&dummy, &dummy, 64, 64, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 3) batches==0 拒绝（issue #193，对齐 1D #188 口径）
        if (aclfftFft2DDd(&dummy, &dummy, 64, 64, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 4) batches 超 INT32_MAX 拒绝（issue #324，对齐 irfft1_d_dft #163 口径）：
        //    校验链先于任何 malloc，dummy 指针不会被解引用，直传安全
        if (aclfftFft2DDd(&dummy, &dummy, 64, 64, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 5) fftX/fftY==0 拒绝（issue #422 落地的零维显式门禁，#639 补回归覆盖，
        //    对齐 fft1_d entry_reject 口径）：校验链先于任何 malloc，直传安全
        if (aclfftFft2DDd(&dummy, &dummy, 0, 64, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft2DDd(&dummy, &dummy, 64, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "fft2dd_entry_reject",
                                  "aclfftFft2DDd rejects null/isForward=2/batches=0/batches>INT32_MAX/fftX=0/fftY=0 "
                                  "with ACL_ERROR_INVALID_PARAM");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "fft2dd_entry_reject",
                                   "some aclfftFft2DDd reject path missing or wrong error code (see build log)");
        }
    }
}

REGISTER_OP_TEST(Fft2DApiIntegration)
