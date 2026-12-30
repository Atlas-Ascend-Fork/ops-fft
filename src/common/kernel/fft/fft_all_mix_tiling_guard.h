/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_ALL_MIX_TILING_GUARD_H
#define FFT_ALL_MIX_TILING_GUARD_H

#include <cstdint>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

constexpr int32_t FFT_ALL_MIX_MAX_RADIX_LIST_LEN = 64;
// 因子域对齐 host IsMixRadixValid 的 [RADIX_ADDR_END, RADIX_ADDR_START] = [2, 128]
constexpr int32_t FFT_ALL_MIX_MIN_RADIX = 2;
constexpr int32_t FFT_ALL_MIX_MAX_RADIX = 128;

/**
 * mix 路径（C2C fft_mix / R2C r2c_fft / C2R c2r_fft 共 18 个 arch32 内核入口共用
 * stock_fft_mix_aic / stock_fft_mix_aiv / stock_fft_c2r_mix_even_aiv /
 * stock_fft_r2c_mix_even_aiv 四入口）设备侧 tiling 校验（issue #1160，对齐 fft_b
 * #849 / fft_n #841 / dft #848 / fft_stride #1156 已确立的防线口径）：
 * - batch_size / fft_n / radix_list_len 正性与 radixListLen 上界；
 * - 因子链一致性：radix_list[0..radixListLen-1] 与 host 侧 IsMixRadixValid 同域
 *   （fft_n == 1 仅 {1}；fft_n > 1 每级 ∈ [2, 128]），累计乘积中途超过 fft_n 即拒绝，
 *   最终乘积必须等于 fft_n。不一致链使 stock_fft_mix_aiv/aic 的 N2 = N / N1 / N0
 *   提前归 0 走 else 收敛分支，complex_combination 写 N1*N2*2 float 少于 2*N 的
 *   期望跨度，产生越界写与静默错算（与 #1156 修复前危害同类）。
 * 校验失败由 CUBE/VEC 分支在任何核间同步前对称早退。
 */
__aicore__ inline bool ValidateFftAllMixTiling(int64_t batch_size, int64_t fft_n, int32_t radix_list_len,
                                               const __gm__ int32_t *radix_list)
{
    if (radix_list == nullptr) {
        return false;
    }
    if (batch_size <= 0 || fft_n <= 0) {
        return false;
    }
    if (radix_list_len <= 0 || radix_list_len > FFT_ALL_MIX_MAX_RADIX_LIST_LEN) {
        return false;
    }
    if (fft_n == 1) {
        return radix_list_len == 1 && radix_list[0] == 1;
    }
    int64_t product = 1;
    for (int32_t i = 0; i < radix_list_len; i++) {
        const int32_t radix = radix_list[i];
        if (radix < FFT_ALL_MIX_MIN_RADIX || radix > FFT_ALL_MIX_MAX_RADIX) {
            return false;
        }
        if (product > fft_n / radix) {
            return false;
        }
        product *= radix;
    }
    return product == fft_n;
}

#endif  // FFT_ALL_MIX_TILING_GUARD_H
