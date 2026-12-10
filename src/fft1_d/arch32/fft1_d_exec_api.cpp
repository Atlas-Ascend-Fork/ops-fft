/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft1_d.h"
#include "fft_exec_helper.h"

enum class FftCoreSelect : int
{
    kNone = 0,
    kDft = 1,
    kFftB = 2,
    kFftN = 3
};
struct FftConfigEntry {
    uint32_t batchLower;
    uint32_t batchUpper;
    std::vector<int64_t> dftRadices;
    std::vector<int64_t> fftBRadices;
    std::vector<int64_t> fftNRadices;
};

static std::vector<FftConfigEntry>& GetFftConfigs()
{
    static std::vector<FftConfigEntry> configs = {
        {8,
         96,
         {256, 512, 1024},
         {2048, 4096, 8192, 16384},
         {32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304}},
        {96, 1024, {256, 512}, {1024, 2048, 4096, 8192, 16384}, {}},
        {1024, 65537, {256}, {512, 1024, 2048, 4096, 8192, 16384}, {}}};
    return configs;
}

static FftCoreSelect FindConfig(uint32_t batch, int64_t n)
{
    for (const auto& entry : GetFftConfigs()) {
        if (batch >= entry.batchLower && batch < entry.batchUpper) {
            if (std::find(entry.dftRadices.begin(), entry.dftRadices.end(), n) != entry.dftRadices.end()) {
                return FftCoreSelect::kDft;
            }
            if (std::find(entry.fftBRadices.begin(), entry.fftBRadices.end(), n) != entry.fftBRadices.end()) {
                return FftCoreSelect::kFftB;
            }
            if (std::find(entry.fftNRadices.begin(), entry.fftNRadices.end(), n) != entry.fftNRadices.end()) {
                return FftCoreSelect::kFftN;
            }
            return FftCoreSelect::kNone;
        }
    }
    return FftCoreSelect::kNone;
}

// 水平路径内核选择与启动（!311 codecheck 拆分）：按配置表命中/radix 档位分发到
// DFT/FftB/FftN/Mix；配置表未命中且质因子不支持时返回 ACL_ERROR_INVALID_PARAM，
// 由调用方统一翻译为文档承诺的 ACLFFT_NOT_IMPLEMENTED（issue #97 口径）
static aclError DispatchC2CHorizontal(aclfftHandle_t* impl, aclfftComplex* idata, aclfftComplex* odata, uint32_t n,
                                      int32_t fft_norm, int isForward)
{
    const uint32_t batch = impl->batch;
    std::vector<int64_t> factors = orderedFactorize(n);
    std::vector<int64_t> uniques = deDuplicates(factors);
    int radix = ChooseRadix(impl->type, uniques);
    FftCoreSelect configCore = FindConfig(batch, static_cast<int64_t>(n));
    if (configCore == FftCoreSelect::kDft) {
        return aclfftFft1DDft(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                              isForward, impl->stream);
    }
    if (configCore == FftCoreSelect::kFftB) {
        return aclfftFft1DB(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                            isForward, impl->stream);
    }
    if (configCore == FftCoreSelect::kFftN) {
        return aclfftFft1DN(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                            isForward, impl->stream);
    }
    if (n <= K_N_FFT_256) {
        return aclfftFft1DDft(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                              isForward, impl->stream);
    }
    if (radix == K_RADIX_2) {
        if (n < K_N_FFT_32768) {
            return aclfftFft1DB(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                                isForward, impl->stream);
        }
        return aclfftFft1DN(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                            isForward, impl->stream);
    }
    if (radix == K_RADIX_MIX) {
        return aclfftFft1DMix(reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, batch,
                              isForward, impl->stream);
    }
    std::cerr << "[ops-fft] C2C arch32: n=" << n << " C2C exec path not implemented" << std::endl;
    return ACL_ERROR_INVALID_PARAM;
}

// 入口主体（issue #664 拆分）：DispatchC2CHorizontal 的 orderedFactorize/deDuplicates
// 与 GetFftConfigs 首次构造均为宿主 std::vector 分配，内存紧张时可抛 std::bad_alloc，
// 异常由 extern "C" 薄壳统一捕获，本函数保持原校验与分发逻辑
static aclfftResult AclfftExecC2C1DInner(aclfftHandle plan, aclfftComplex* idata, aclfftComplex* odata, int direction)
{
    aclfftHandle_t* impl = plan;
    // 防护: 本函数为 weak 符号可被外部直接调用，plan/idata/odata 可能为 NULL（issue #50）
    ACLFFT_CHECK_PARAM(impl != nullptr && idata != nullptr && odata != nullptr, ACLFFT_INVALID_VALUE);
    // plan 初始化状态与类型校验（issue #191）：weak 符号可被直接调用，lib 层
    // 校验可被绕过；须先校验 is_initialized 再校验 rank，避免 aclfftCreate()
    // 产出的未初始化 handle（rank=0）被误判为 ACLFFT_INVALID_VALUE
    ACLFFT_CHECK_PARAM(impl->is_initialized, ACLFFT_INVALID_PLAN);
    ACLFFT_CHECK_PARAM(impl->rank == 1, ACLFFT_INVALID_VALUE);
    ACLFFT_EXEC_EXPECT_TYPE(impl, aclfftType::ACLFFT_C2C, "C2C arch32");
    // direction 域校验（issue #134）：weak 符号可被直接调用，lib 层校验可被绕过
    ACLFFT_CHECK_PARAM(direction == ACLFFT_FORWARD || direction == ACLFFT_BACKWARD, ACLFFT_INVALID_VALUE);
    // 校验 lengths[0]/batch/stride[0] 为正数（issue #665，对齐 arch35 C2C b579c76
    // 口径）：weak 符号可被绕过 lib 层直调，负值转 uint32_t 回绕为超大值进入分发
    ACLFFT_CHECK_PARAM(impl->lengths[0] > 0 && impl->batch > 0 && impl->stride[0] > 0, ACLFFT_INVALID_VALUE);

    const uint32_t n = impl->lengths[0];
    const uint32_t batch = impl->batch;
    // norm 值域与 fft1_d.h 文档对齐（0=BACKWARD），normMode 直传（issue #90）
    int32_t fft_norm = impl->normMode;
    int isForward = direction == ACLFFT_FORWARD ? 1 : 0;
    aclError err;

    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #495，同 #468-#472 口径）：平台信息初始化失败时
    // GetInstance() 返回 nullptr，未判空即解引用致进程崩溃；为空返回内部错误码
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftExecC2C_1D: platform manager init failed" << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    }
    auto socVersion = ascendcPlatform->GetSocVersion();

    if (socVersion == platform_ascendc::SocVersion::ASCEND910B) {
        if (impl->stride[0] > 1) {
            // stride kernel 仅支持 [2^8, 2^18] 的 2 的幂，不支持时与水平路径一致返回 NOT_IMPLEMENTED（issue #72）
            static constexpr uint32_t K_N_STRIDE_MIN = 256;
            static constexpr uint32_t K_N_STRIDE_MAX = 262144;
            if (n < K_N_STRIDE_MIN || n > K_N_STRIDE_MAX || (n & (n - 1)) != 0) {
                std::cerr << "[ops-fft] C2C arch32 VERTICAL: n=" << n
                          << " not supported (must be power of 2 in [2^8, 2^18])" << std::endl;
                return ACLFFT_NOT_IMPLEMENTED;
            }
            err = aclfftFft1DStride(
                reinterpret_cast<float*>(idata), reinterpret_cast<float*>(odata), n, fft_norm, impl->stride[0], batch,
                isForward, impl->stream);
        } else {
            err = DispatchC2CHorizontal(impl, idata, odata, n, fft_norm, isForward);
        }
    } else {
        // 日志前缀统一（issue #638）：补 [ops-fft] 与入口名，与同文件其余失败日志口径一致
        std::cerr << "[ops-fft] aclfftExecC2C_1D: Unsupported SoC: " << SocVersionToString(socVersion)
                  << ", expected Ascend910B" << std::endl;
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
aclfftResult aclfftExecC2C_1D(aclfftHandle plan, aclfftComplex* idata, aclfftComplex* odata, int direction)
{
    // 宿主异常穿透防护（issue #664）：捕获口径见 fft_exec_helper.h 公共包装
    return AclfftExecGuardExceptions(
        "aclfftExecC2C_1D", [&] { return AclfftExecC2C1DInner(plan, idata, odata, direction); });
}
} // extern "C"
