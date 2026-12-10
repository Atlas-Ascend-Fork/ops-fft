/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rfft1_d.h"
#include "fft_exec_helper.h"

// 950 分发档位选择（对齐 fft1_d DispatchC2CArch35 先例拆出，控制入口函数规模）：
// 优先级1（最高）：fft_r2c_multi_core —— 原始约束 getR2CCore：n > K_N_FFT_1024 &&
// radix==mix → kFftR2CArch35。FFT 路径内核仅支持质因子 {2,3,5,7}（FindRadixHost）；
// RADIX_MIX 放行到 47，1024<n<=4096 含 11~47 质因子的 n 被误派发后必然失败，改走
// FastDFT 兜底（文档承诺任意 1<=n<=4096）（issue #96）
// 优先级2（最低，兜底）：fast_dft — n <= K_N_FFT_4096
static aclError DispatchR2CArch35(
    aclfftHandle_t* impl, aclfftReal* idata, aclfftComplex* odata, uint32_t n, int32_t rfft_norm, uint32_t batch,
    int isForward)
{
    static constexpr uint32_t K_N_FFT_1024 = 1024;
    static constexpr uint32_t K_N_FFT_4096 = 4096;

    std::vector<int64_t> factors = orderedFactorize(n);
    std::vector<int64_t> uniques = deDuplicates(factors);
    int radix = ChooseRadix(impl->type, uniques);

    static const std::vector<int64_t> RADIX_FFT_SMALL = {2, 3, 5, 7};
    bool fftPathFactorsOk = Support(uniques, RADIX_FFT_SMALL);
    if (n > K_N_FFT_1024 && radix == K_RADIX_MIX && fftPathFactorsOk) {
        return aclfftRfft1DFft(
            reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, rfft_norm, batch, isForward,
            impl->stream);
    }
    if (n <= K_N_FFT_4096) {
        return aclfftRfft1D(
            reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, rfft_norm, batch, impl->stream);
    }
    std::cerr << "[ops-fft] R2C arch35: n=" << n << " radix=" << radix << " not implemented" << std::endl;
    // 与 fft1_d 同族口径：内层返回 aclError 域错误码，由入口统一翻译为
    // ACLFFT_NOT_IMPLEMENTED（issue #97）
    return ACL_ERROR_INVALID_PARAM;
}

// 入口主体（issue #664 拆分）：DispatchR2CArch35 的 orderedFactorize/deDuplicates
// 为宿主 std::vector 分配，内存紧张时可抛 std::bad_alloc，异常由 extern "C"
// 薄壳统一捕获，本函数保持原校验与分发逻辑
static aclfftResult AclfftExecR2C1DInner(aclfftHandle plan, aclfftReal* idata, aclfftComplex* odata)
{
    aclfftHandle_t* impl = plan;
    ACLFFT_EXEC_1D_ENTRY_CHECKS(impl, idata, odata, "R2C arch35");
    ACLFFT_EXEC_EXPECT_TYPE(impl, aclfftType::ACLFFT_R2C, "R2C arch35");
    // 校验 lengths[0]/batch/stride[0] 为正数（issue #665，对齐 arch35 C2C b579c76
    // 口径）：weak 符号可被绕过 lib 层直调，负值 lengths/batch 回绕为超大 uint32
    ACLFFT_CHECK_PARAM(impl->lengths[0] > 0 && impl->batch > 0 && impl->stride[0] > 0, ACLFFT_INVALID_VALUE);
    if (impl->stride[0] > 1) {
        std::cerr << "[ops-fft] R2C arch35: VERTICAL layout is not supported" << std::endl;
        return ACLFFT_NOT_IMPLEMENTED;
    }

    const uint32_t n = impl->lengths[0];
    const uint32_t batch = impl->batch;
    // norm 值域已与 rfft1_d.h 文档对齐（0=BACKWARD），normMode(0) 直传即为 BACKWARD（issue #82）
    int32_t rfft_norm = impl->normMode;
    int isForward = 1;

    aclError err;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #495，同 #468-#472 口径）：平台信息初始化失败时
    // GetInstance() 返回 nullptr，未判空即解引用致进程崩溃；为空返回内部错误码
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftExecR2C_1D: platform manager init failed" << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    }
    auto socVersion = ascendcPlatform->GetSocVersion();

    if (socVersion == platform_ascendc::SocVersion::ASCEND950) {
        err = DispatchR2CArch35(impl, idata, odata, n, rfft_norm, batch, isForward);
    } else {
        // 日志前缀统一（issue #638）：补 [ops-fft] 与入口名，与同文件其余失败日志口径一致
        std::cerr << "[ops-fft] aclfftExecR2C_1D: Unsupported SoC: " << SocVersionToString(socVersion)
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

extern "C" {
aclfftResult aclfftExecR2C_1D(aclfftHandle plan, aclfftReal* idata, aclfftComplex* odata)
{
    // 宿主异常穿透防护（issue #664）：捕获口径见 fft_exec_helper.h 公共包装
    return AclfftExecGuardExceptions("aclfftExecR2C_1D", [&] { return AclfftExecR2C1DInner(plan, idata, odata); });
}
} // extern "C"
