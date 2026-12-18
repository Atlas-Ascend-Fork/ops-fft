/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_FFT_C2C_ROOT_H
#define OPS_FFT_C2C_ROOT_H

#include "fft_real_root.h"

// C2CRoot shares the single implementation in fft_real_root.h (issue #822):
// both entries must stay behavior-identical, so delegation replaces the copy.
static inline void C2CRoot(int64_t index, int64_t period, double sign, float& real, float& imag)
{
    RealFftRoot(index, period, sign, real, imag);
}

#endif // OPS_FFT_C2C_ROOT_H
