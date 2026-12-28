/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT1_D_STRIDE_TILING_GUARD_H
#define FFT1_D_STRIDE_TILING_GUARD_H

#include <cstdint>

#include "fft1_d_stride_tilingdata.h"

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

// 校验派生量（issue #1156 抽取自 fft1_d_stride_kernel.h 内联校验函数）：
// 与内核体同名常量 UB_BUF_REAL1_OFFSET（48KB ASCEND_UB real1 分区基址，字节）/
// COMPLEX_DOUBLE（复数元素跨度，float 个数）取值一致，为避免与
// kernel/fft_common_kernel.h 全局同名常量重定义，此处以独立命名承载
constexpr int32_t FFT1_D_STRIDE_UB_REAL1_BYTES = 48 * 1024;
constexpr int64_t FFT1_D_STRIDE_COMPLEX_SPAN = 2;

/**
 * fft_stride 核函数 tiling 入口校验（issue #1156，对齐 fft_b #849 / fft_n #841 /
 * dft #848 已确立的设备侧 tiling 防线口径，抽取独立头以支持宿主负向单测）：
 * - tiling_para 判空；
 * - batch_size/fft_length/fft_stride/S0 正性与 S0 UB 容量上界、iter_count 上界、
 *   GetBlockNum/GetTaskRation 正性（原校验保留）；
 * - 因子链一致性：iter_count 级因子 tiling_para[5+i] 均为正且乘积 == fft_length。
 *   CUBE 侧 tempRemain 从 fft_length 起逐级除以因子派生矩阵乘尺寸
 *   （TransposeAndMatmul 尺寸 tempRemain * S0_current），不一致链（如 fft_length=32
 *   配因子 {4,4,4}）两轮即归 0，产生零尺寸/错误尺寸启动；VEC 侧
 *   fft_length / 末级因子亦依赖该不变式。乘积中途超过 fft_length 即拒绝：
 *   既拦截超积链，也阻断后续迭代的乘积无界增长（host 正常生成
 *   InitFft1DStrideRadix 配置表恒满足乘积一致）。
 * 校验失败由 CUBE/VEC 分支在任何核间同步前对称早退。
 */
__aicore__ inline bool ValidateFft1DStrideTiling(const __gm__ int32_t *tiling_para)
{
    if (tiling_para == nullptr) {
        return false;
    }
    const int32_t batch_size = tiling_para[0];
    const int32_t fft_length = tiling_para[1];
    const int32_t fft_stride = tiling_para[2];
    const int32_t iter_count = tiling_para[4];
    const int32_t S0 = tiling_para[10];
    const int32_t maxS0 =
        static_cast<int32_t>(FFT1_D_STRIDE_UB_REAL1_BYTES / (FFT1_D_STRIDE_COMPLEX_SPAN * sizeof(float)));
    if (batch_size <= 0 || fft_length <= 0 || fft_stride <= 0 || iter_count <= 0 ||
        iter_count > static_cast<int32_t>(FFT1_D_STRIDE_MAX_ITERATION) ||
        S0 <= 0 || S0 > maxS0 || static_cast<int64_t>(AscendC::GetBlockNum()) <= 0 ||
        static_cast<int64_t>(AscendC::GetTaskRation()) <= 0) {
        return false;
    }
    int64_t factor_product = 1;
    for (int32_t i = 0; i < iter_count; i++) {
        const int32_t factor = tiling_para[5 + i];
        if (factor <= 0) {
            return false;
        }
        factor_product *= factor;
        if (factor_product > static_cast<int64_t>(fft_length)) {
            return false;
        }
    }
    return factor_product == static_cast<int64_t>(fft_length);
}

#endif  // FFT1_D_STRIDE_TILING_GUARD_H
