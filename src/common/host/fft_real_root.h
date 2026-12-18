/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_FFT_REAL_ROOT_H
#define OPS_FFT_REAL_ROOT_H

#include <cmath>
#include <cstdint>
#include "fft_common_core.h"

// The stage indices are nonnegative. Identify exact quarter turns before
// converting to radians: even sin(pi) rounded in double can swamp a small
// imaginary component after multiplication by a large real input.
static inline void RealFftRoot(int64_t index, int64_t period, double sign, float& real, float& imag)
{
    const int64_t length = period > 0 ? period : 1;
    int64_t phase = index % length;
    if (phase < 0) {
        phase += length;
    }
    if (phase == 0 || ((length % 2 == 0) && (phase == length / 2))) {
        real = phase == 0 ? 1.0f : -1.0f;
        imag = 0.0f;
    } else if ((length % 4 == 0) && (phase == length / 4 || phase == (length / 4) * 3)) {
        real = 0.0f;
        imag = static_cast<float>(phase == length / 4 ? sign : -sign);
    } else {
        const double angle = sign * K_2PI * phase / length;
        real = static_cast<float>(std::cos(angle));
        imag = static_cast<float>(std::sin(angle));
    }
}

#endif // OPS_FFT_REAL_ROOT_H
