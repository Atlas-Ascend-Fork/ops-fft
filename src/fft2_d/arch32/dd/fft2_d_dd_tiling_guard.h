/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT2_D_DD_TILING_GUARD_H
#define FFT2_D_DD_TILING_GUARD_H

#include <stdint.h>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

namespace FFT2DKernel {

constexpr int32_t FFT2_D_DD_SIZE_32 = 32;
constexpr int32_t FFT2_D_DD_SIZE_64 = 64;
constexpr int32_t FFT2_D_DD_SIZE_128 = 128;
constexpr int32_t FFT2_D_DD_BATCH_BUDGET = 8192;

__aicore__ inline bool IsSupportedFft2DDdSize(int32_t size)
{
    return size == FFT2_D_DD_SIZE_32 || size == FFT2_D_DD_SIZE_64 || size == FFT2_D_DD_SIZE_128;
}

__aicore__ inline int32_t ExpectedFft2DDdBatchNumsPerLoop(int32_t dftX, int32_t dftY)
{
    if (!IsSupportedFft2DDdSize(dftX) || !IsSupportedFft2DDdSize(dftY)) {
        return -1;
    }
    if (dftX == FFT2_D_DD_SIZE_128 && dftY == FFT2_D_DD_SIZE_128) {
        return 1;
    }
    const int32_t area = dftX * dftY;
    if (area == 0) {
        return -1;
    }
    return FFT2_D_DD_BATCH_BUDGET / area;
}

__aicore__ inline bool ValidateFft2DDdTiling(const __gm__ int32_t* tilingPara, int64_t blockNum)
{
    if (tilingPara == nullptr || blockNum <= 0) {
        return false;
    }
    const int32_t batchSize = tilingPara[0];
    const int32_t dftX = tilingPara[1];
    const int32_t dftY = tilingPara[2];
    const int32_t batchNumsPerLoop = tilingPara[3];
    const int32_t expectedBatchNums = ExpectedFft2DDdBatchNumsPerLoop(dftX, dftY);
    if (batchSize <= 0 || expectedBatchNums <= 0 || batchNumsPerLoop != expectedBatchNums) {
        return false;
    }
    return true;
}

} // namespace FFT2DKernel

#endif // FFT2_D_DD_TILING_GUARD_H
