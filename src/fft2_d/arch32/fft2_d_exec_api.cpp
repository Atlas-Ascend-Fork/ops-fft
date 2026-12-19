/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft2_d.h"
#include "fft_exec_helper.h"
// DD 尺寸域谓词收敛（issue #286）：IsDdSize 原为本文件 static 实现，与 lib 创建期
// 校验两处口径易漂移，统一引用 fft_plan_validate.h 的单一事实源
#include "fft_plan_validate.h"

// 入口主体（issue #664 同族口径拆分）：ACLFFT_CHECK_PARAM 校验链与错误翻译逻辑
// 保持不变，异常由 extern "C" 薄壳的公共包装统一捕获
static aclfftResult AclfftExecC2C2DInner(aclfftHandle plan,
                                         aclfftComplex* idata,
                                         aclfftComplex* odata,
                                         int direction)
{
    aclfftHandle_t* impl = plan;
    ACLFFT_CHECK_PARAM(impl != nullptr && idata != nullptr && odata != nullptr, ACLFFT_INVALID_VALUE);
    // plan 初始化状态与类型校验（issue #191）：weak 符号可被直接调用，lib 层
    // 校验可被绕过；须先校验 is_initialized 再校验 rank，避免 aclfftCreate()
    // 产出的未初始化 handle（rank=0）被误判为 ACLFFT_INVALID_VALUE
    ACLFFT_CHECK_PARAM(impl->is_initialized, ACLFFT_INVALID_PLAN);
    ACLFFT_CHECK_PARAM(impl->rank == 2, ACLFFT_INVALID_VALUE);
    ACLFFT_EXEC_EXPECT_TYPE(impl, aclfftType::ACLFFT_C2C, "C2C 2D arch32");
    // direction 域校验（issue #147）：weak 符号可被直接调用，非法值不得静默按逆变换执行
    ACLFFT_CHECK_PARAM(direction == ACLFFT_FORWARD || direction == ACLFFT_BACKWARD, ACLFFT_INVALID_VALUE);
    // 校验 lengths/batch 为正数（对齐 1D exec 入口口径）：weak 符号可被绕过 lib 层直调，
    // 非正值会在隐式转 uint32_t 时回绕或被误翻译为 ACLFFT_NOT_IMPLEMENTED
    ACLFFT_CHECK_PARAM(impl->lengths[0] > 0 && impl->lengths[1] > 0 && impl->batch > 0, ACLFFT_INVALID_VALUE);

    int64_t fftSizeX = impl->lengths[0];
    int64_t fftSizeY = impl->lengths[1];

    if (!FftPlanIsDdSize(fftSizeX) || !FftPlanIsDdSize(fftSizeY)) {
        std::cerr << "[ops-fft] FFT2D DD: unsupported size (" << fftSizeX << "x" << fftSizeY
                  << "), only {32,64,128}x{32,64,128} is supported" << std::endl;
        // 尺寸域不支持与 1D 同口径返回 NOT_IMPLEMENTED（issue #314）：1D 纵向尺寸域
        // 不支持时返回 ACLFFT_NOT_IMPLEMENTED（fft1_d_exec_api.cpp），本处原返回
        // NOT_SUPPORTED 造成同族接口错误码分裂；该分支为 #286 创建期校验前移后的
        // 防御性二次检查
        return ACLFFT_NOT_IMPLEMENTED;
    }

    int isForward = direction == ACLFFT_FORWARD ? 1 : 0;
    aclError err = aclfftFft2DDd(reinterpret_cast<float*>(idata),
                                  reinterpret_cast<float*>(odata),
                                  static_cast<uint32_t>(fftSizeX), static_cast<uint32_t>(fftSizeY),
                                  static_cast<uint32_t>(impl->batch), isForward, impl->stream);

    // 错误翻译与 1D 收敛（issue #314，对齐 #97 口径）：内层 ACL_ERROR_INVALID_PARAM
    // 翻译为文档承诺的 ACLFFT_NOT_IMPLEMENTED，其余运行期失败为 EXEC_FAILED；
    // 原先全部折叠为 EXEC_FAILED
    if (err == ACL_SUCCESS)
        return ACLFFT_SUCCESS;
    if (err == ACL_ERROR_INVALID_PARAM)
        return ACLFFT_NOT_IMPLEMENTED;
    return ACLFFT_EXEC_FAILED;
}

extern "C" {
aclfftResult aclfftExecC2C_2D(aclfftHandle plan,
                              aclfftComplex* idata,
                              aclfftComplex* odata,
                              int direction)
{
    // 宿主异常穿透防护（issue #664）：补齐 1D 五个 exec 入口同款公共包装，
    // 2D 入口为六个 exec 入口中最后一个未设防的
    return AclfftExecGuardExceptions("aclfftExecC2C_2D",
                                     [&] { return AclfftExecC2C2DInner(plan, idata, odata, direction); });
}
} // extern "C"
