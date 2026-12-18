/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_DFT_TILING_GUARD_H
#define FFT_DFT_TILING_GUARD_H

#include <stdint.h>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

namespace FftDftTilingGuard {
constexpr int32_t L0AB_PINGPONG_BUFFER_LEN = 32 * 1024 / sizeof(float);

/**
 * dft r2c/c2r 共享 tiling 入口校验（issue #848，rfft 侧口径同 #842 的 17f8cee）。
 * 核函数直读 GM tiling（tiling_para[0..8]），恶意/异常 tiling 下 m_loop/n_loop/k_loop
 * 与 loop_idx % GetBlockNum() 会除零、mn_max 超预算时 k_part_len 归零再除零。
 * 校验失败由调用方在计算循环步数与 SetFlag 之前直接 return。
 * M0/N0 上界 kMaxTile 同时保证 k_part_len = L0AB/mn_max/16*16 恒为正。
 */
__aicore__ inline bool IsValidFftDftTiling(const __gm__ int32_t *tiling_para, int32_t blockNum)
{
    const int32_t batchSize = tiling_para[0];
    const int32_t M = tiling_para[1];
    const int32_t N = tiling_para[2];
    const int32_t K = tiling_para[3];
    const int32_t M0 = tiling_para[6];
    const int32_t N0 = tiling_para[7];
    const int32_t K0 = tiling_para[8];
    constexpr int32_t kMaxTile = L0AB_PINGPONG_BUFFER_LEN / 16;
    if (batchSize <= 0 || M <= 0 || N <= 0 || K <= 0 || blockNum <= 0) {
        return false;
    }
    return M0 > 0 && N0 > 0 && K0 > 0 && M0 <= kMaxTile && N0 <= kMaxTile;
}
}

#endif  // FFT_DFT_TILING_GUARD_H
