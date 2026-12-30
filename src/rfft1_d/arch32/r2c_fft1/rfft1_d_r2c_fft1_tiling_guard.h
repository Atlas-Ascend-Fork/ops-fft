/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RFFT1_D_R2C_FFT1_TILING_GUARD_H
#define RFFT1_D_R2C_FFT1_TILING_GUARD_H

#include <stdint.h>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

namespace Rfft1DR2CFft1Kernel {

constexpr int32_t FFT1_MIN_N = 2;
constexpr int32_t FFT1_MAX_N = 128;
constexpr int32_t FFT1_BLOCK_M_ALIGN = 128;
constexpr int32_t FFT1_MAX_BATCH = INT32_MAX - (FFT1_BLOCK_M_ALIGN - 1);
constexpr int32_t FFT1_MAX_BLOCK_NUM = INT32_MAX / 2;

struct Fft1TilingParams {
    int32_t N;
    int32_t batch;
    int blockNum;
};

__aicore__ inline bool IsValidFft1Tiling(const Fft1TilingParams& p)
{
    if (p.N < FFT1_MIN_N || p.N > FFT1_MAX_N) {
        return false;
    }
    if ((p.N & (p.N - 1)) != 0) {
        return false;
    }
    if (p.batch <= 0 || p.batch > FFT1_MAX_BATCH) {
        return false;
    }
    if (p.blockNum <= 0 || p.blockNum > FFT1_MAX_BLOCK_NUM) {
        return false;
    }
    return true;
}

} // namespace Rfft1DR2CFft1Kernel

#endif // RFFT1_D_R2C_FFT1_TILING_GUARD_H
