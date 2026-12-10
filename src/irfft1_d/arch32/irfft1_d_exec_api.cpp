/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "irfft1_d.h"
#include "fft_exec_helper.h"

static aclError DispatchC2RArch32(
    aclfftHandle_t* impl, aclfftComplex* idata, aclfftReal* odata, int64_t n, int32_t irfft_norm, uint32_t batch,
    int isForward)
{
    static constexpr int64_t K_N_FFT_1024 = 1024;
    if (n <= K_N_FFT_1024) {
        return aclfftIrfft1DDft(
            reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), static_cast<uint32_t>(n), irfft_norm,
            batch, isForward, impl->stream);
    }
    std::vector<int64_t> factors = orderedFactorize(n);
    std::vector<int64_t> uniques = deDuplicates(factors);
    int radix = ChooseRadix(aclfftType::ACLFFT_C2R, uniques);
    if (radix == K_RADIX_MIX) {
        return aclfftIrfft1DC2RFft(
            reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), static_cast<uint32_t>(n), irfft_norm,
            batch, isForward, impl->stream);
    }
    std::cerr << "[ops-fft] C2R: n=" << n << " not supported" << std::endl;
    return ACL_ERROR_INVALID_PARAM;
}

// 入口主体（issue #664 拆分）：DispatchC2RArch32 的 orderedFactorize/deDuplicates
// 为宿主 std::vector 分配，内存紧张时可抛 std::bad_alloc，异常由 extern "C"
// 薄壳统一捕获，本函数保持原校验与分发逻辑
static aclfftResult AclfftExecC2R1DInner(aclfftHandle plan, aclfftComplex* idata, aclfftReal* odata)
{
    aclfftHandle_t* impl = plan;
    ACLFFT_EXEC_1D_ENTRY_CHECKS(impl, idata, odata, "C2R arch32");
    ACLFFT_EXEC_EXPECT_TYPE(impl, aclfftType::ACLFFT_C2R, "C2R arch32");
    // 校验 lengths[0]/batch/stride[0] 为正数（issue #665，对齐 arch35 C2C b579c76
    // 口径）：weak 符号可被绕过 lib 层直调，负值 batch 回绕为超大 uint32
    ACLFFT_CHECK_PARAM(impl->lengths[0] > 0 && impl->batch > 0 && impl->stride[0] > 0, ACLFFT_INVALID_VALUE);
    if (impl->stride[0] > 1) {
        std::cerr << "[ops-fft] C2R arch32: VERTICAL layout is not supported" << std::endl;
        return ACLFFT_NOT_IMPLEMENTED;
    }

    // n 域正性校验已由统一门禁覆盖；原 n > uint32_t 上界子条件静态不可达
    // （lengths 元素为 int32_t，int64 上确界 2147483647 恒小于 4294967295），
    // 属死防御代码连同误导性 "out of uint32_t range" 文案一并删除（issue #666）
    const int64_t n = static_cast<int64_t>(impl->lengths[0]);
    const uint32_t batch = impl->batch;
    // norm 值域与 irfft1_d.h 文档对齐（0=BACKWARD），normMode 直传（issue #91）
    int32_t irfft_norm = impl->normMode;
    int isForward = 0;

    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #495，同 #468-#472 口径）：平台信息初始化失败时
    // GetInstance() 返回 nullptr，未判空即解引用致进程崩溃；为空返回内部错误码
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftExecC2R_1D: platform manager init failed" << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    }
    auto socVersion = ascendcPlatform->GetSocVersion();
    if (socVersion != platform_ascendc::SocVersion::ASCEND910B) {
        // 日志前缀统一（issue #638）：补 [ops-fft] 与入口名，与同文件其余失败日志口径一致
        std::cerr << "[ops-fft] aclfftExecC2R_1D: Unsupported SoC: " << SocVersionToString(socVersion)
                  << ", expected Ascend910B" << std::endl;
        return ACLFFT_EXEC_FAILED;
    }

    aclError err = DispatchC2RArch32(impl, idata, odata, n, irfft_norm, batch, isForward);

    // 质因子不支持（内层返回 ACL_ERROR_INVALID_PARAM）翻译为文档承诺的 NOT_IMPLEMENTED，
    // 其余运行期失败仍为 EXEC_FAILED（issue #97）
    if (err == ACL_SUCCESS)
        return ACLFFT_SUCCESS;
    if (err == ACL_ERROR_INVALID_PARAM)
        return ACLFFT_NOT_IMPLEMENTED;
    return ACLFFT_EXEC_FAILED;
}

extern "C" {
aclfftResult aclfftExecC2R_1D(aclfftHandle plan, aclfftComplex* idata, aclfftReal* odata)
{
    // 宿主异常穿透防护（issue #664）：捕获口径见 fft_exec_helper.h 公共包装
    return AclfftExecGuardExceptions("aclfftExecC2R_1D", [&] { return AclfftExecC2R1DInner(plan, idata, odata); });
}
} // extern "C"
