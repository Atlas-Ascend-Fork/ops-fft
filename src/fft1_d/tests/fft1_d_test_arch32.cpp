/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define OPS_FFT_TEST_DIRECT_FFT_B
#include "fft1_d_test.h"
#include "fft1_d/fft1_d.h"
#include "rfft1_d/rfft1_d.h"
#include "irfft1_d/irfft1_d.h"

namespace Fft1DApiIntegrationTest {
    static std::vector<C2CTestCase> build_precision_cases() {
        return {
            // c2c n<=256 / SelectCore -> arch32/dft/ : dft
            {"dft_forward",      4,     1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"dft_backward",     4,     1,   ACLFFT_BACKWARD, ACLFFT_HORIZONTAL},
            {"dft_config",       256,   10,  ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            // c2c stride>1 -> arch32/fft_stride/ : fft_stride
            {"stride_forward",   256,   128, ACLFFT_FORWARD,  ACLFFT_VERTICAL},
            {"stride_forward_n4096", 4096, 128, ACLFFT_FORWARD, ACLFFT_VERTICAL},
            // 大 stride 命中 LoadDataFromGmToUbDev/SaveDataFromUbToGmDev 的 UINT16 回退
            // 分支（issue #444）：stride-s0 > 262140 时 src_gap_block_count > 65535，
            // n=256/stride=263168（s0=1024）取满足条件的最小规模组合（n*stride=2^26）
            {"stride_forward_bigstride", 256, 263168, ACLFFT_FORWARD, ACLFFT_VERTICAL},
            // stride 尾块 gather 对齐覆盖（issue #515）：stride=2000（%8==0 合法但非
            // 64 倍数）时尾块 S0_current=976，cnt*dValue 非 128 倍数，触发
            // TransposeWithStrideAndCombineRI 尾块 floor 截断错果路径
            {"stride_forward_n65536_s2000", 65536, 2000, ACLFFT_FORWARD, ACLFFT_VERTICAL},
            // c2c radix-2 n>=32768 / SelectCore -> arch32/fft_n/ : fft_n
            {"fft_n_forward",    32768, 1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_n_roundtrip",  32768, 1,   0,               ACLFFT_HORIZONTAL},
            {"fft_n_config",     32768, 10,  ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            // c2c radix-2 n<32768 -> arch32/fft_b/ : fft_b
            // issue #714: cover the full 7-tier set; n=8192 is the only tier whose
            // T-matrix is generated from the specialized 3-level decomposition
            // {2,64,64} while W-matrix/index tables use {64,64} (fft1_d_b.cpp),
            // locking the two-segment T layout against kernel consumption
            // PR 检视修正（issue #714）：256 档位经统一分发入口不可达（batch=2 未命中
            // 配置表，n<=256 先命中 dft 分支），置 direct_fft_b 直连 aclfftFft1DB 执行
            {"fft_b_n256",       256,   2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL, true},
            {"fft_b_n512",       512,   2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_b_n1024",      1024,  2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_b_n2048",      2048,  2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_b_n4096",      4096,  2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_b_n8192",      8192,  2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"fft_b_n16384",     16384, 2,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            // c2c radix-mix -> arch32/fft_mix/ : fft_mix
            {"mix_fwd_n6",           6,     1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_fwd_n105",         105,   1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_fwd_n210",         210,   1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_bwd_n15",          15,    1,   ACLFFT_BACKWARD, ACLFFT_HORIZONTAL},
            {"mix_prime_n11",        11,    1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_primepow_n121",    121,   1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_mixed_n143",       143,   1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_all4_n2310",       2310,  1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_vlarge_n46200",    46200, 1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            // issue #473：n=76800（特化分解 {8,80,120}）扩充 mix 大 n 覆盖。实测
            // b1/b4 两 shape 在修复前内核上结果一致（未进入 fftmatmul 批量 Nd2Nz
            // uint16 步长超限降级分支，相关调用点该 tiling 下未同时满足 batch>1 与
            // 跨度超限），保留作 mix 大 n 回归覆盖；降级分支的布局契约锁定需设备侧
            // 布局断言基建，见 PR !289 检视响应说明
            {"mix_vhuge_n76800",     76800, 1,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_vhuge_n76800_b4",  76800, 4,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
            {"mix_roundtrip_n210",    210,  1,   0,               ACLFFT_HORIZONTAL},
            {"mix_bwd_n210_b4",       210,   4,   ACLFFT_BACKWARD, ACLFFT_HORIZONTAL},
            {"mix_fwd_n1536_b4",     1536,   4,   ACLFFT_FORWARD,  ACLFFT_HORIZONTAL},
        };
    }

    // 负向/防护测试：不依赖 golden 数据，仅断言返回码与进程存活
    // issue #72/#190: VERTICAL plan + 不支持的 n（非 2 的幂或不在 [2^8, 2^18]）
    // 应在 plan 创建期返回 ACLFFT_INVALID_SIZE 而非异常穿透；#190 前为创建成功
    // + exec 期 NOT_IMPLEMENTED，校验前移后本用例同步更新断言（PR #93 检视修正）
    static void run_vertical_unsupported_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("vertical_unsupported_n64");
        aclfftHandle plan = nullptr;
        aclfftResult plan_res = aclfftPlan1d(&plan, 64, ACLFFT_C2C, 128, ACLFFT_VERTICAL);
        if (plan_res == ACLFFT_INVALID_SIZE) {
            TEST_CASE_PASS_DETAIL(stats, "vertical_unsupported_n64",
                                   "unsupported VERTICAL n=64 rejected at plan creation with ACLFFT_INVALID_SIZE");
            return;
        }
        if (plan_res == ACLFFT_SUCCESS) {
            // 兼容校验未前移的旧实现：exec 应返回 ACLFFT_NOT_IMPLEMENTED 而非崩溃
            std::vector<aclfftComplex> in(64 * 128);
            std::vector<aclfftComplex> out(64 * 128);
            aclfftResult res = aclfftExecC2C(plan, in.data(), out.data(), ACLFFT_FORWARD);
            aclfftDestroy(plan);
            if (res == ACLFFT_NOT_IMPLEMENTED) {
                TEST_CASE_PASS_DETAIL(stats, "vertical_unsupported_n64",
                                       "unsupported VERTICAL n=64 returns ACLFFT_NOT_IMPLEMENTED at exec, no crash");
            } else {
                TEST_CASE_FAIL_DETAIL(stats, "vertical_unsupported_n64",
                                       "expected ACLFFT_NOT_IMPLEMENTED at exec, got " +
                                           std::to_string(static_cast<int>(res)));
            }
            return;
        }
        TEST_CASE_FAIL_DETAIL(stats, "vertical_unsupported_n64",
                               "expected plan-time ACLFFT_INVALID_SIZE (or legacy exec-time NOT_IMPLEMENTED), got " +
                                   std::to_string(static_cast<int>(plan_res)));
    }

    // issue #72: 直连 fft_b/stride 入口传不支持的 n，应返回错误码而非 throw 穿透 C 边界
    static void run_host_entry_unsupported_n_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("host_entry_unsupported_n");
        std::vector<float> in(64 * 2, 0.0f);
        std::vector<float> out(64 * 2, 0.0f);
        bool b_ok = aclfftFft1DB(in.data(), out.data(), 64, 0, 1, 1, nullptr) != ACL_SUCCESS;
        // stride 子断言传 32B 对齐的 stride=256（issue #592）：原传 stride=2 时先命中
        // stride%8!=0 对齐拒绝（issue #297 门禁，位于 n 域 switch 之前），断言被另一
        // 门禁顶替后用例仍 PASS，stride 入口的 n 域拒绝路径实际零覆盖
        bool stride_ok = aclfftFft1DStride(in.data(), out.data(), 64, 0, 256, 1, 1, nullptr) != ACL_SUCCESS;
        if (b_ok && stride_ok) {
            TEST_CASE_PASS_DETAIL(stats, "host_entry_unsupported_n",
                                   "unsupported n rejected with error code, no exception");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "host_entry_unsupported_n",
                                   "unexpected success for unsupported n");
        }
    }

    // issue #76: fft1_d arch32 五个导出 host 入口空指针应返回 ACL_ERROR_INVALID_PARAM 而非崩溃；
    // 补充 rfft1_d/irfft1_d 的 dft / mix 入口（issue #240 同族口径）：空指针校验位于校验链
    // 首行（rfft1_d_dft.cpp / irfft1_d_dft.cpp / irfft1_d_c2r_fft.cpp），应在设备分配前返回。
    static void run_host_entry_null_pointer_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("host_entry_null_pointer");
        float dummy = 0.0f;
        bool all_ok = true;
        if (aclfftFft1DDft(nullptr, &dummy, 256, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DB(nullptr, &dummy, 512, 0, 2, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DN(nullptr, &dummy, 32768, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DMix(nullptr, &dummy, 210, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DStride(nullptr, &dummy, 256, 0, 128, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // R2C 语义恒为正向（isForward=1）、C2R 恒为逆变换（isForward=0），此处取合法方向值，
        // 使命中的是空指针分支而非方向契约分支
        if (aclfftRfft1DDft(nullptr, &dummy, 256, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DR2CFft(nullptr, &dummy, 210, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DDft(nullptr, &dummy, 256, 0, 1, 0, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DC2RFft(nullptr, &dummy, 210, 0, 1, 0, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "host_entry_null_pointer",
                                   "fft1_d 5 entries + rfft1_d/irfft1_d dft & mix entries reject null pointers "
                                   "with ACL_ERROR_INVALID_PARAM");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "host_entry_null_pointer",
                                   "some entry did not return ACL_ERROR_INVALID_PARAM");
        }
    }

    // issue #189: 新增入口拒绝路径的负向回归——每类校验至少 1 个用例并断言
    // 错误码，防止校验被重构/合并移动后 UT 仍全绿（isForward 校验曾有先例）
    static void run_entry_reject_regression_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("entry_reject_regression");
        float dummy = 0.0f;
        bool all_ok = true;
        // 7 参数入口签名为 (x, y, n, norm, batches, isForward, stream)，
        // norm 传 0（本版本仅支持 0=BACKWARD）：norm!=0 的校验先于目标校验执行，
        // 若此位误传 1 用例会被 norm 拒绝路径"假通过"（PR #93 检视修正）
        // 1) n==0 拒绝（Mix/R2CFft/C2RFft 家族，issue #164/#165/#166）
        if (aclfftFft1DMix(&dummy, &dummy, 0, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DR2CFft(&dummy, &dummy, 0, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DC2RFft(&dummy, &dummy, 0, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 2) n > 2^27 上界拒绝（Fft1DN/Mix/R2CFft/C2RFft，issue #161/#187）
        if (aclfftFft1DN(&dummy, &dummy, (1u << 27) + 1, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DMix(&dummy, &dummy, (1u << 27) + 1, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 3) batches==0 拒绝（issue #188）
        if (aclfftFft1DN(&dummy, &dummy, 32768, 0, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DDft(&dummy, &dummy, 256, 0, 0, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 4) batches > INT32_MAX 拒绝（issue #119/#162/#163/#336）
        if (aclfftFft1DN(&dummy, &dummy, 32768, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DDft(&dummy, &dummy, 256, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DDft(&dummy, &dummy, 256, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        //    fft_b 补齐（issue #462，对齐 #119 口径）：kernel 按 int32 读
        //    tiling.batchSize，超界读负值后全循环跳过、假成功返回
        if (aclfftFft1DB(&dummy, &dummy, 512, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        //    mix 族三入口补齐（issue #590，对齐 #462/#119 口径）：直连调用超界值统一拒绝
        if (aclfftFft1DMix(&dummy, &dummy, 210, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DR2CFft(&dummy, &dummy, 210, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) {
            all_ok = false;
        }
        if (aclfftIrfft1DC2RFft(&dummy, &dummy, 210, 0, 0x80000000u, 1, nullptr) != ACL_ERROR_INVALID_PARAM) {
            all_ok = false;
        }
        // 5) isForward 非法值拒绝（issue #147/#167/#168/#169）
        if (aclfftFft1DDft(&dummy, &dummy, 256, 0, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DDft(&dummy, &dummy, 256, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 6) 1D plan 创建期拒绝 Z2Z/D2Z/Z2D（issue #171），错误码 ACLFFT_NOT_SUPPORTED
        aclfftHandle plan = nullptr;
        if (aclfftPlan1d(&plan, 256, ACLFFT_Z2Z, 1, ACLFFT_HORIZONTAL) != ACLFFT_NOT_SUPPORTED) all_ok = false;
        if (aclfftPlan1d(&plan, 256, ACLFFT_D2Z, 1, ACLFFT_HORIZONTAL) != ACLFFT_NOT_SUPPORTED) all_ok = false;
        // 7) plan 创建期 fftSize 域校验（issue #190），错误码 ACLFFT_INVALID_SIZE
        if (aclfftPlan1d(&plan, (1 << 27) + 1, ACLFFT_C2C, 1, ACLFFT_HORIZONTAL) != ACLFFT_INVALID_SIZE) all_ok = false;
        if (aclfftPlan1d(&plan, 128, ACLFFT_C2C, 1, ACLFFT_VERTICAL) != ACLFFT_INVALID_SIZE) all_ok = false;
        if (aclfftPlan1d(&plan, 300, ACLFFT_C2C, 1, ACLFFT_VERTICAL) != ACLFFT_INVALID_SIZE) all_ok = false;
        // 8) stride==0 拒绝（issue #238，对齐 #188 口径）：0 字节 aclrtMalloc 与空跑返回成功
        if (aclfftFft1DStride(&dummy, &dummy, 256, 0, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 9) n*stride 乘积上界拒绝（issue #234）：n=2^16、stride=2^15，乘积 2^31 > 2^30，
        // kernel 侧 int32 GM 偏移会回绕，入口须显式拒绝而非静默下发
        if (aclfftFft1DStride(&dummy, &dummy, 65536, 0, 32768, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) {
            all_ok = false;
        }
        // 10) fft_b 三级分解档位拒绝（issue #296）：n>=32768 的 3 元素 radixVec
        //     放行后内核仅计算第一级且跨核同步计数失衡，直连须显式拒绝
        if (aclfftFft1DB(&dummy, &dummy, 32768, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DB(&dummy, &dummy, 262144, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 11) stride 非 32B 对齐拒绝（issue #297）：非 4 元素倍数使行基址脱离
        //     32B 对齐，内核搬运块数整除截断后静默算错
        if (aclfftFft1DStride(&dummy, &dummy, 256, 0, 1, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DStride(&dummy, &dummy, 256, 0, 2, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DStride(&dummy, &dummy, 256, 0, 3, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // 12) batch×n 分块跨度上界拒绝（issue #513，对齐 R2C batch*(n+2) ≤ 2^31 口径）：
        //     n=2^23 时 ComputeRepeatBatchSize 回退整批下发，batch=129 使跨度
        //     129*2^24 > 2^31，内核 SeparateRIzZLayout int32 batch 偏移回绕为负越界
        //     读写；门禁位于校验链内、先于任何设备分配，dummy 指针安全
        if (aclfftFft1DN(&dummy, &dummy, 1u << 23, 0, 129, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "entry_reject_regression",
                                   "all reject paths return the documented error codes");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "entry_reject_regression",
                                   "some reject path missing or wrong error code (see build log)");
        }
    }

    // issue #224: arch32 norm!=0 门禁此前仅覆盖 dft/fft_n/R2C 幂次路径，fft_b/
    // fft_mix/fft_stride/R2C MIX/C2R MIX 五条分发路径静默按 BACKWARD 计算并返回
    // 成功。补齐后同一 norm 请求在全部档位行为一致（外层翻译为 NOT_IMPLEMENTED）
    static void run_norm_gate_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("norm_gate_reject");
        float dummy = 0.0f;
        bool all_ok = true;
        if (aclfftFft1DB(&dummy, &dummy, 512, 1, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DMix(&dummy, &dummy, 210, 1, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DStride(&dummy, &dummy, 256, 1, 128, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DR2CFft(&dummy, &dummy, 2048, 1, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DC2RFft(&dummy, &dummy, 2048, 1, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // norm=0 正常语义不受影响（校验仅拒绝非 0 值，n 域内不应被 norm 检查拦截，
        // 此处以 n=0 既有拒绝路径佐证 norm=0 已越过 norm 门）
        if (aclfftFft1DB(&dummy, &dummy, 0, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "norm_gate_reject",
                                  "norm!=0 rejected with ACL_ERROR_INVALID_PARAM on "
                                  "fft_b/fft_mix/fft_stride/R2C MIX/C2R MIX");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "norm_gate_reject",
                                  "some path accepted norm!=0 or wrong error code (see build log)");
        }
    }

    // issue #229: arch32 fft_b/fft_mix/fft_stride/fft_n 四入口此前对 isForward 一律
    // 按 (isForward != 0) 判方向，任意非 0 值静默按正向执行。对齐 dft/arch35 的
    // 0/1 值域校验后，越值应返回 ACL_ERROR_INVALID_PARAM
    static void run_isforward_domain_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("isforward_domain_reject");
        float dummy = 0.0f;
        bool all_ok = true;
        if (aclfftFft1DB(&dummy, &dummy, 512, 0, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DMix(&dummy, &dummy, 210, 0, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DStride(&dummy, &dummy, 256, 0, 128, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftFft1DN(&dummy, &dummy, 32768, 0, 1, 2, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "isforward_domain_reject",
                                  "isForward=2 rejected with ACL_ERROR_INVALID_PARAM "
                                  "on fft_b/fft_mix/fft_stride/fft_n");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "isforward_domain_reject",
                                  "some entry accepted isForward=2 or wrong error code (see build log)");
        }
    }

    // issue #247: TEST_ASSERT_ARRAY_NEAR 最小使用用例——指南示例已改为 vector 形态，
    // 宏与示例保持被验证状态（宏内部断言失败会终止进程，此处覆盖通过路径）
    static void run_array_near_macro_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("array_near_macro");
        std::vector<float> actual = {1.0f, -2.0f, 3.0f, 4.0f};
        std::vector<float> expected = {1.0f, -2.0f, 3.0000001f, 4.0f};
        TEST_ASSERT_ARRAY_NEAR(stats, actual, expected, 4, 1e-6f, "array near self-check");
        TEST_CASE_PASS(stats, "array_near_macro");
    }

    // issue #235: 直连执行回归——aclfftFft1DMix n=64 走 InitMixRadixShort 单因子
    // 分解、GetTwMatrixLen==0，mix 族设备缓冲曾在此形态下别名共享（dev.tw 与
    // dev.dft 同址）、析构双重释放；修复后直连执行应返回成功且进程存活
    static void run_mix_twlen_zero_direct_exec_test(aclrtStream stream, OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("mix_twlen_zero_direct_exec");
        std::vector<float> in(64 * 2, 1.0f);
        std::vector<float> out(64 * 2, 0.0f);
        aclError res = aclfftFft1DMix(in.data(), out.data(), 64, 0, 1, 1, stream);
        if (res == ACL_SUCCESS) {
            TEST_CASE_PASS_DETAIL(stats, "mix_twlen_zero_direct_exec",
                                  "aclfftFft1DMix n=64 (twLen==0) direct execution without double free");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "mix_twlen_zero_direct_exec",
                                  "direct execution returned " + std::to_string(static_cast<int>(res)));
        }
    }

    // aclfftFft1DN 对 64..4096 仅能拆出 2 阶段因子，8192/16384 由 FftB 承接；
    // 结合文档 32768<=nx<=2^27 下限应显式拒绝 n < 32768
    static void run_fft_n_min_size_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("fft_n_min_size_reject");
        float dummy = 0.0f;
        bool all_ok = true;
        const uint32_t bad_sizes[] = {
            32u, 64u, 128u, 1024u, 4096u, 8192u, 16384u
        };
        for (uint32_t n : bad_sizes) {
            if (aclfftFft1DN(&dummy, &dummy, n, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) {
                all_ok = false;
            }
        }
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "fft_n_min_size_reject",
                                  "aclfftFft1DN rejects n < 32768 with ACL_ERROR_INVALID_PARAM");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "fft_n_min_size_reject",
                                  "aclfftFft1DN accepted n < 32768 or returned wrong error code");
        }
    }

    // arch32 R2C/C2R 方向契约补齐（对齐 arch35 run_direction_contract_reject_test 口径）：
    // R2C 恒为正向仅接受 isForward=1，C2R 恒为逆变换仅接受 0（issue #240）；
    // 各入口校验链均把方向校验放在设备分配之前，dummy 指针安全。
    // 既有 entry_reject_regression 仅覆盖 R2C/C2R 的 n 域，方向域此前在 arch32 无直连用例。
    static void run_direction_contract_reject_test(OpsFftTest::TestStats& stats) {
        TEST_CASE_BEGIN("direction_contract_reject");
        float dummy = 0.0f;
        bool all_ok = true;
        // R2C 传 0（"后向"）：dft 路径与 mix 路径
        if (aclfftRfft1DDft(&dummy, &dummy, 256, 0, 1, 0, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftRfft1DR2CFft(&dummy, &dummy, 210, 0, 1, 0, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        // C2R 传 1（"前向"）：dft 路径与 mix 路径
        if (aclfftIrfft1DDft(&dummy, &dummy, 256, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (aclfftIrfft1DC2RFft(&dummy, &dummy, 210, 0, 1, 1, nullptr) != ACL_ERROR_INVALID_PARAM) all_ok = false;
        if (all_ok) {
            TEST_CASE_PASS_DETAIL(stats, "direction_contract_reject",
                                  "arch32 R2C rejects isForward=0 and C2R rejects isForward=1 "
                                  "on dft & mix paths with ACL_ERROR_INVALID_PARAM");
        } else {
            TEST_CASE_FAIL_DETAIL(stats, "direction_contract_reject",
                                  "some R2C/C2R path accepted an invalid isForward or returned wrong error code");
        }
    }

    void run_all_tests(aclrtStream stream, OpsFftTest::TestStats& stats) {
        OpsFftTest::RunBatchTests(stream, stats, "fft1_d", build_precision_cases(), run_c2c_case);
        run_vertical_unsupported_test(stats);
        run_host_entry_unsupported_n_test(stats);
        run_host_entry_null_pointer_test(stats);
        run_entry_reject_regression_test(stats);
        run_norm_gate_reject_test(stats);
        run_isforward_domain_reject_test(stats);
        run_array_near_macro_test(stats);
        run_mix_twlen_zero_direct_exec_test(stream, stats);
        run_fft_n_min_size_reject_test(stats);
        run_direction_contract_reject_test(stats);
    }

}

REGISTER_OP_TEST(Fft1DApiIntegration)
