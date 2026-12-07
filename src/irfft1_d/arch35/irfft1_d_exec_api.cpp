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

extern "C" {
aclfftResult aclfftExecC2R_1D(aclfftHandle plan, aclfftComplex* idata, aclfftReal* odata)
{
    aclfftHandle_t* impl = plan;
    ACLFFT_EXEC_1D_ENTRY_CHECKS(impl, idata, odata, "C2R arch35");
    ACLFFT_EXEC_EXPECT_TYPE(impl, aclfftType::ACLFFT_C2R, "C2R arch35");
    if (impl->stride[0] > 1) {
        std::cerr << "[ops-fft] C2R arch35: VERTICAL layout is not supported" << std::endl;
        return ACLFFT_NOT_IMPLEMENTED;
    }

    const uint32_t n = impl->lengths[0];
    const uint32_t batch = impl->batch;
    // norm 值域与 irfft1_d.h 文档对齐（0=BACKWARD），normMode 直传（issue #91）
    int32_t irfft_norm = impl->normMode;
    int isForward = 0;

    aclError err;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #495，同 #468-#472 口径）：平台信息初始化失败时
    // GetInstance() 返回 nullptr，未判空即解引用致进程崩溃；为空返回内部错误码
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftExecC2R_1D: platform manager init failed" << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    }
    auto socVersion = ascendcPlatform->GetSocVersion();

    static constexpr uint32_t K_N_FFT_1024 = 1024;

    if (socVersion == platform_ascendc::SocVersion::ASCEND950) {
        std::vector<int64_t> factors = orderedFactorize(n);
        std::vector<int64_t> uniques = deDuplicates(factors);
        int radix = ChooseRadix(impl->type, uniques);

        // currently supports radix=2,3,5,7
        // FFT 路径内核仅支持质因子 {2,3,5,7}（FindRadixHost）；RADIX_MIX 放行到 47，
        // 不满足时不再送入必然失败的路径，直接返回 NOT_IMPLEMENTED（issue #96）
        static const std::vector<int64_t> RADIX_FFT_SMALL = {2, 3, 5, 7};
        bool fftPathFactorsOk = Support(uniques, RADIX_FFT_SMALL);
        if (n > K_N_FFT_1024 && radix == K_RADIX_MIX && fftPathFactorsOk) {
            err = aclfftIrfft1DFft(
                reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, irfft_norm, batch, isForward,
                impl->stream);
        } else {
            std::cerr << "[ops-fft] C2R arch35: n=" << n << " radix=" << radix << " not implemented" << std::endl;
            return ACLFFT_NOT_IMPLEMENTED;
        }
    } else {
        // 日志前缀统一（issue #638）：补 [ops-fft] 与入口名，与同文件其余失败日志口径一致
        std::cerr << "[ops-fft] aclfftExecC2R_1D: Unsupported SoC: " << SocVersionToString(socVersion)
                  << ", expected Ascend950" << std::endl;
        err = ACLFFT_EXEC_FAILED;
    }

    // 质因子不支持（内层返回 ACL_ERROR_INVALID_PARAM）翻译为文档承诺的 NOT_IMPLEMENTED，
    // 其余运行期失败仍为 EXEC_FAILED（issue #97）
    if (err == ACL_SUCCESS)
        return ACLFFT_SUCCESS;
    if (err == ACL_ERROR_INVALID_PARAM)
        return ACLFFT_NOT_IMPLEMENTED;
    return ACLFFT_EXEC_FAILED;
}
} // extern "C"
