/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RFFT1_D_R2C_FFT4_TILING_GUARD_H
#define RFFT1_D_R2C_FFT4_TILING_GUARD_H

#include <stdint.h>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

namespace Rfft1DR2CFft4Kernel {

constexpr int32_t FFT4_STEP_N = 128;

struct Fft4TilingParams {
    int32_t N;
    int32_t batch;
    int32_t n1;
    int32_t n2;
    int32_t n3;
    int32_t n4;
    int blockNum;
};

__aicore__ inline bool IsStepAlignedDim(int64_t dim)
{
    if (dim < FFT4_STEP_N || dim > INT32_MAX) {
        return false;
    }
    return (dim % FFT4_STEP_N) == 0;
}

__aicore__ inline bool IsValidFft4Tiling(const Fft4TilingParams& p)
{
    if (p.N <= 0 || (p.N & 1) != 0) {
        return false;
    }
    if (p.batch <= 0 || p.blockNum <= 0) {
        return false;
    }
    if (p.n1 <= 0 || p.n2 <= 0) {
        return false;
    }
    if (p.n3 <= 0 || p.n4 <= 0) {
        return false;
    }
    const int64_t row64 = static_cast<int64_t>(p.n1) * p.n2;
    const int64_t col64 = static_cast<int64_t>(p.n3) * p.n4;
    if (!IsStepAlignedDim(row64) || col64 == 0 || !IsStepAlignedDim(col64)) {
        return false;
    }
    const int64_t n64 = static_cast<int64_t>(p.N);
    if (row64 > n64 / col64) {
        return false;
    }
    return row64 * col64 == n64;
}

} // namespace Rfft1DR2CFft4Kernel

#endif // RFFT1_D_R2C_FFT4_TILING_GUARD_H
