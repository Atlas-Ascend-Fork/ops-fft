/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSFFT_FFT_ND2NZ_COPY_H
#define OPSFFT_FFT_ND2NZ_COPY_H

#include "kernel_operator.h"
#include "fft_stride_limit.h"

// Nd2Nz 分段搬运公共实现（issue #466，PR !285 codecheck 重复代码整改）：
// fft_common_kernel.h 的 load_matrix_zZ 模板版与 kernel_utils.h 的 batch==1 分支
// 原各持一份逐段重复的三分支实现（srcNdStride/srcNStride < UINT16_STRIDE_LIMIT
// 两档 + 逐行搬运），任一处修复其余副本不会同步（#318 host/device 同构实现漂移
// 同类隐患）。两档分段搬运收敛到本头文件单一实现，两个公共头各自包含；
// 不并入任一公共头是因其使用方存在同名全局常量，互相包含会重定义。
// 逐行搬运分支两处 API 不同（Nd2NzParams 与 DataCopyParams），属各自调用方的
// 既有实现，保留在调用方，不参与本次收敛。

// 行数非 R0 整数倍时的尾块搬运：单 Nd 拷贝剩余行（ndNum 为已拷贝的整 R0 块数，
// dst/src 偏移据此越过已拷贝区域；参数顺序与 Nd2NzParams 一致）
template <typename DTYPE = float>
__aicore__ __attribute__((always_inline)) inline void nd2nz_copy_tail(
    AscendC::LocalTensor<DTYPE> dst,
    AscendC::GlobalTensor<DTYPE> src,
    int32_t ndNum, int32_t remains, int32_t validCol,
    int64_t srcNStride, int64_t stride, int32_t C, int32_t R0)
{
    if (remains > 0 && ndNum >= 0 && R0 > 0 && validCol > 0) {
        AscendC::DataCopy(
            dst[static_cast<int64_t>(ndNum) * R0 * C], src[static_cast<int64_t>(ndNum) * R0 * stride],
            AscendC::Nd2NzParams(
                1, remains, validCol, 0,                // ndNum/nValue/dValue/srcNdMatrixStride
                srcNStride, R0, 1, 0)                   // srcDValue/dstNzC0Stride/dstNzNStride/dstNzMatrixStride
        );
    }
}

// 两档分段搬运：srcNdStride < 上限时整矩阵单次 Nd2Nz（含尾块）；仅 srcNStride <
// 上限时逐 R0 块搬运（含尾块）。两档均不命中时返回 false，由调用方执行其逐行
// 搬运路径。矩阵维跨度与 GM 下标均以 int64 表达式计算（issue #520/#528）：
// stride 形参为 int64_t，与调用方 load_matrix_zZ 的 int64 stride 口径一致，
// 调用链不再发生 int64→int32 隐式窄化击穿判限；分支下标先提升 int64 再相乘，
// 避免 validRow * stride 乘积在 int32 域先溢出再拓宽
template <typename DTYPE = float>
__aicore__ __attribute__((always_inline)) inline bool nd2nz_copy_segmented(
    AscendC::LocalTensor<DTYPE> dst,
    AscendC::GlobalTensor<DTYPE> src,
    int32_t validRow, int32_t validCol,
    int64_t stride, int32_t C, int32_t R0)
{
    int64_t srcNdStride = static_cast<int64_t>(R0) * stride;
    int64_t srcNStride = stride;
    if (srcNdStride < UINT16_STRIDE_LIMIT) {
        int32_t ndNum = validRow / R0;
        int32_t remains = validRow % R0;
        if (ndNum > 0) {
            AscendC::DataCopy(
                dst, src,
                AscendC::Nd2NzParams(
                    ndNum, R0, validCol, R0 * stride,   // ndNum/nValue/dValue/srcNdMatrixStride
                    srcNStride, R0, 1, R0 * C)          // srcDValue/dstNzC0Stride/dstNzNStride/dstNzMatrixStride
            );
        }
        nd2nz_copy_tail(dst, src, ndNum, remains, validCol, srcNStride, stride, C, R0);
        return true;
    }
    if (srcNStride < UINT16_STRIDE_LIMIT) {
        int32_t ndNum = validRow / R0;
        int32_t remains = validRow % R0;
        for (int32_t i = 0; i < ndNum; i++) {
            AscendC::DataCopy(
                dst[i * R0 * C], src[static_cast<int64_t>(i) * R0 * stride],
                AscendC::Nd2NzParams(
                    1, R0, validCol, 0,                 // ndNum/nValue/dValue/srcNdMatrixStride
                    srcNStride, R0, 1, 0)               // srcDValue/dstNzC0Stride/dstNzNStride/dstNzMatrixStride
            );
        }
        nd2nz_copy_tail(dst, src, ndNum, remains, validCol, srcNStride, stride, C, R0);
        return true;
    }
    return false;
}

#endif
