/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_COMMON_KERNEL_H
#define FFT_COMMON_KERNEL_H

#include "kernel_operator.h"
#include "common.h"
#include "common_func.h"
#include "simd.h"
#include "mem.h"
#include "utils.h"
// Nd2Nz uint16 索引上限单一命名（issue #466）：常量定义收敛至 fft/fft_stride_limit.h，
// 与 kernel_utils.h 共用同一份 UINT16_STRIDE_LIMIT（原 FFT_UINT16_STRIDE_LIMIT 双名删除；
// 不直接包含 kernel_utils.h 是因其与本头文件使用方存在同名全局常量，互相包含会重定义）
#include "fft/fft_stride_limit.h"
// Nd2Nz 分段搬运公共实现（issue #466）：与 kernel_utils.h 的 batch==1 分支共用
#include "fft/fft_nd2nz_copy.h"

// ASCENDFFT_FORWARD/INVERSE 全局常量统一由 kernel/fft/kernel_utils.h 单一定义
// 提供（issue #445，对齐 #303 整改方向）：本头文件原全局命名空间重复定义
// ASCENDFFT_FORWARD 并附带全仓零引用的 ASCENDFFT_FORWARD_VAL/ASCENDFFT_INVERSE_VAL，
// 任一编译单元同时包含本头文件与 kernel_utils.h 即触发重定义编译失败；
// 三个死常量删除后，既有使用方（fft1_d_b_kernel.h）经 kernel_utils.h 获取单一定义

constexpr uint64_t INTER_CORE_SYNC_FLAG_ID = 0;
constexpr int16_t INTER_CORE_SYNC_MODE = 0;
constexpr uint64_t VC_SYNC_FLAG_ID = 6;
constexpr uint64_t CV_SYNC_FLAG_ID = 7;
constexpr uint64_t CV_SYNC_MODE = 2;

constexpr uint32_t AIC_PING_SET_FLAG = 2;
constexpr uint32_t AIC_PING_WAIT_FLAG = 3;
constexpr uint32_t AIC_PONG_SET_FLAG = 4;
constexpr uint32_t AIC_PONG_WAIT_FLAG = 5;

constexpr uint32_t AIV_PING_SET_FLAG = 3;
constexpr uint32_t AIV_PING_WAIT_FLAG = 2;
constexpr uint32_t AIV_PONG_SET_FLAG = 5;
constexpr uint32_t AIV_PONG_WAIT_FLAG = 4;

constexpr int32_t BLOCK_LEN_32B = 32 / sizeof(float);
constexpr int32_t COMPLEX_DOUBLE = 2;

constexpr int32_t FFT_BLOCK_SIZE = 16;
constexpr int32_t FFT_C0_SIZE = 32 / sizeof(float);
constexpr int32_t FFT_CUBE_MATRIX_SIZE = FFT_BLOCK_SIZE * FFT_C0_SIZE;
constexpr int32_t FFT_L0AB_PINGPONG_LEN = 32 * 1024 / sizeof(float);
constexpr int32_t FFT_L0C_PINGPONG_LEN = 64 * 1024 / sizeof(float);
constexpr int32_t FFT_L1_PINGPONG_LEN = 256 * 1024 / sizeof(float);

template <typename DTYPE = float>
__aicore__ __attribute__((always_inline)) inline void load_matrix_zZ(
    AscendC::LocalTensor<DTYPE> dst,
    AscendC::GlobalTensor<DTYPE> src,
    int32_t R, int32_t C,
    int32_t valid_row, int32_t valid_col,
    int32_t stride
) {
    constexpr int32_t R0 = 16;
    constexpr int32_t C0 = 32 / sizeof(DTYPE);

    if (valid_row <= 0 || valid_col <= 0) {
        return;
    }

    // 两档分段搬运收敛到 fft/fft_nd2nz_copy.h 单一实现（issue #466，
    // PR !285 codecheck 重复代码整改）；不命中两档时走下方逐行搬运
    if (nd2nz_copy_segmented(dst, src, valid_row, valid_col, stride, C, R0)) {
        return;
    }
    for (int32_t i = 0; i < valid_row; i++) {
        int32_t idxR0 = i / R0;
        int32_t idxInR0 = i % R0;

        AscendC::DataCopy(
            dst[static_cast<int64_t>(idxR0) * R0 * C + static_cast<int64_t>(idxInR0) * C0],
            src[static_cast<int64_t>(i) * stride],
            AscendC::Nd2NzParams(
                1,              // ndNum
                1,              // nValue
                valid_col,      // dValue
                0,              // srcNdMatrixStride
                0,              // srcDValue
                R0,             // dstNzC0Stride
                0,              // dstNzNStride
                0)              // dstNzMatrixStride
        );
    }
}

#endif
