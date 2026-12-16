/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSFFT_COMMON_KERNEL_UTILS
#define OPSFFT_COMMON_KERNEL_UTILS

#include "common.h"
#include "common_func.h"
#include "simd.h"
#include "utils.h"
// W 矩阵分块参数单一实现（issue #318）：与 host 侧 getTile 共用
#include "fft_tile_common.h"
// Nd2Nz uint16 索引上限单一命名（issue #466）：常量定义收敛至 fft_stride_limit.h
#include "fft_stride_limit.h"
// Nd2Nz 分段搬运公共实现（issue #466）：与 fft_common_kernel.h 的 load_matrix_zZ 模板共用
#include "fft_nd2nz_copy.h"

constexpr int32_t L0AB_PINGPONG_BUFFER_LEN = 32 * 1024 / sizeof(float);  // 32KB
constexpr int32_t L0C_PINGPONG_BUFFER_LEN = 64 * 1024 / sizeof(float);   // 64KB
constexpr int16_t BLOCK_SIZE = 16;
constexpr int16_t BLOCK_SIZE_LOG2 = 4;
constexpr int16_t C0_SIZE = 32 / sizeof(float);
constexpr int16_t CUBE_MATRIX_SIZE = BLOCK_SIZE * C0_SIZE;              // 16 * 8
constexpr int32_t L1_PINGPONG_BUFFER_LEN = 256 * 1024 / sizeof(float);  // 256KB
constexpr int64_t UINT32_STRIDE_LIMIT = 4294967296;
constexpr int32_t ASCENDFFT_FORWARD = -1;  // Forward FFT
constexpr int32_t ASCENDFFT_INVERSE = 1;   // Inverse FFT
constexpr int32_t COPY_CALC_3 = 3;
constexpr int32_t COPY_CALC_5 = 5;
constexpr int32_t COPY_CALC_7 = 7;
constexpr int32_t POW_MOV_2 = 2;
constexpr int32_t POW_MOV_8 = 8;
// get_tile 专用常量（R0_SIZE/N1_SIZE_45/N1_SIZE_64/N2_SIZE_8/TILE_128/CALC_TWO/
// CALC_THREE）已随实现并入 tiling/fft_tile_common.h 的 FFT_TILE_* 命名
// （issue #318 常量统一）

__aicore__ __inline__ void __attribute__((always_inline)) isSeq357(int64_t N, bool &result)
{
    int64_t input_len = N;
    int64_t copy = input_len;

    bool is3 = true;
    bool is5 = true;
    bool is7 = true;
    while (copy > 1 && copy % COPY_CALC_3 == 0) {
        copy /= COPY_CALC_3;
    }
    is3 = (copy == 1);

    copy = input_len;
    while (copy > 1 && copy % COPY_CALC_5 == 0) {
        copy /= COPY_CALC_5;
    }
    is5 = (copy == 1);

    copy = input_len;
    while (copy > 1 && copy % COPY_CALC_7 == 0) {
        copy /= COPY_CALC_7;
    }
    is7 = (copy == 1);

    result = (is3 || is5 || is7);
}

/**
 * @brief num 向上按照 padding_num 的倍数取整
 * @param [in] int64_t num：需要取整的数
 * @param [in] int64_t padding_num：需要向上取整的最小粒度
 * @return int64_t 向上取整的值
 */
__aicore__ inline int64_t __attribute__((always_inline)) ROUND(int64_t num, int64_t padding_num)
{
    if (padding_num == 0) {
        return num;
    }
    return ((num + padding_num - 1) / padding_num * padding_num);
}

/**
 * @brief 用于构建AIC和AIV同步的config
 * @param [in] int64_t mode：同步模式
 * @param [in] int64_t flagId：区分不同的同步
 * @return int64_t config：ffts_cross_core_sync第二个参数
 */
__aicore__ inline int64_t __attribute__((always_inline)) GET_FFST_MSG(int64_t mode, int64_t flagId)
{
    int64_t modeOffset = 4;
    int64_t flagOffset = 8;
    return 1 | (mode << modeOffset) | (flagId << flagOffset);
}

/**
 * @brief 取最大值
 * @param [in] int64_t x: 输入数据
 * @param [in] int64_t y: 输入数据
 * @return 最大值
 */

__aicore__ inline int64_t __attribute__((always_inline)) MAX(int64_t x, int64_t y)
{
    return x < y ? y : x;
}

/**
 * @brief 取最小值
 * @param [in] int64_t x: 输入数据
 * @param [in] int64_t y: 输入数据
 * @return 最小值
 */
__aicore__ inline int64_t __attribute__((always_inline)) MIN(int64_t x, int64_t y)
{
    return x < y ? x : y;
}

__aicore__ __inline__ void __attribute__((always_inline))
get_tile(int32_t N1, int64_t N2, int32_t step_index, int32_t step_len, int32_t &tile_M0, int32_t &tile_N0,
         int32_t &tile_K0)
{
    // 收敛为单一实现（issue #318）：原设备版与 host 侧 getTile
    // （common/host/fft_common_core.h）逐行同构但已漂移（防护/常量两侧不对称），
    // 统一走 tiling/fft_tile_common.h 的 FftGetTileParams，本函数保留原签名与
    // aicore 属性作为 kernel 侧入口
    FftGetTileParams(N1, N2, step_index, step_len, tile_M0, tile_N0, tile_K0);
}

__aicore__ __inline__ void __attribute__((always_inline))
get_tile_N0(int32_t N1, int64_t N2, int32_t step_index, int32_t step_len, int32_t &tile_N0)
{
    int32_t tile_M0;
    int32_t tile_K0;
    get_tile(N1, N2, step_index, step_len, tile_M0, tile_N0, tile_K0);
}

/**
 * @brief AIV函数：将行优先的nD矩阵GM读取到UB
 * @param [in] LocalTensor<float> dst：UB 目的地址
 * @param [in] GlobalTensor<float> src: GM 源地址
 * @param [in] int32_t m_actual：在GM中矩阵的列数（不需要对齐）
 * @param [in] int32_t n_actual：在GM中矩阵的行数（不需要对齐）
 * @param [in] int64_t srcStride：在GM中矩阵两行之间的距离（不需要对齐）
 * @param [in] int64_t dstStride：在UB中矩阵两行之间的距离（需要32B对齐）
 */
__aicore__ __inline__ void copy_gm2ubuf(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                        int32_t n_actual, int32_t m_actual, int64_t srcStride, int64_t dstStride)
{
    int32_t m_round = ROUND(m_actual, C0_SIZE);
    if (m_round == srcStride && m_round == dstStride) {
        AscendC::DataCopyPad(dst, src,
            AscendC::DataCopyExtParams(1, static_cast<size_t>(n_actual) * static_cast<size_t>(m_round) * sizeof(float),
                                       0, 0, 0),
            AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        return;
    }
    int32_t stride_SIZE = C0_SIZE;
    if (srcStride % 2 == 0) {
        stride_SIZE = C0_SIZE / 2;
    }
    if (srcStride % 4 == 0) {
        stride_SIZE = C0_SIZE / 4;
    }
    if (srcStride % C0_SIZE == 0 && srcStride < UINT32_STRIDE_LIMIT / sizeof(float)) {
        AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams(
            n_actual,
            static_cast<uint32_t>(static_cast<size_t>(m_actual) * sizeof(float)),
            static_cast<uint32_t>(static_cast<size_t>(srcStride - m_actual) * sizeof(float)),
            (dstStride - m_round) / C0_SIZE, 0),
            AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
    } else if (srcStride * stride_SIZE < UINT32_STRIDE_LIMIT / sizeof(float)) {
        int32_t stride_SIZE_loop = n_actual / stride_SIZE;
        int32_t stride_SIZE_remain = n_actual % stride_SIZE;
        int32_t loop = (stride_SIZE_loop > 0 ? stride_SIZE : stride_SIZE_remain);

        for (int32_t i = 0; i < loop; i++) {
            AscendC::DataCopyPad(dst[i * dstStride], src[i * srcStride],
                AscendC::DataCopyExtParams(stride_SIZE_loop + (i < stride_SIZE_remain), m_actual * sizeof(float),
                (srcStride * stride_SIZE - m_actual) * sizeof(float), (dstStride * stride_SIZE - m_round) / C0_SIZE, 0),
                AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        }
    } else {
        auto dst_inc = dst;
        auto src_inc = src;
        auto m_byte = m_actual * sizeof(float);
        for (int32_t i = 0; i < n_actual; i++) {
            AscendC::DataCopyPad(dst_inc, src_inc,
                AscendC::DataCopyExtParams(1, m_byte, 0, 0, 0),
                AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
            dst_inc = dst_inc[dstStride];
            src_inc = src_inc[srcStride];
        }
    }
}

/**
 * @brief AIV函数：将列优先的nD矩阵从UB读取到GM
 * @param [in] GlobalTensor<float dst：GM 目的地址
 * @param [in] LocalTensor<float> src: UB 源地址
 * @param [in] int64_t m_actual：在UB中矩阵的列数（不需要对齐）
 * @param [in] int64_t n_actual：在UB中矩阵的行数（不需要对齐）
 * @param [in] int64_t srcStride：在UB中矩阵两行之间的距离（需要32B对齐）
 * @param [in] int64_t dstStride：在GM中矩阵两行之间的距离（不需要对齐）
 */
__aicore__ __inline__ void copy_ubuf2gm(AscendC::GlobalTensor<float> dst, AscendC::LocalTensor<float> src,
                                        int32_t n_actual, int32_t m_actual, int64_t srcStride, int64_t dstStride)
{
    int32_t m_round = ROUND(m_actual, C0_SIZE);
    if (m_round == srcStride && m_round == dstStride) {
        AscendC::DataCopyPad(dst, src,
                AscendC::DataCopyExtParams(
                    1, static_cast<size_t>(n_actual) * static_cast<size_t>(m_round) * sizeof(float), 0, 0, 0));
        return;
    }
    int32_t stride_SIZE = C0_SIZE;
    if (dstStride % 2 == 0) {
        stride_SIZE = C0_SIZE / 2;
    }
    if (dstStride % 4 == 0) {
        stride_SIZE = C0_SIZE / 4;
    }

    if (dstStride % C0_SIZE == 0 && dstStride < UINT32_STRIDE_LIMIT / sizeof(float)) {
        AscendC::DataCopyPad(dst, src,
                AscendC::DataCopyExtParams(n_actual, m_actual * sizeof(float),
                (srcStride - m_round) / C0_SIZE,  (dstStride - m_actual) * sizeof(float), 0));
    } else if (dstStride * stride_SIZE < UINT32_STRIDE_LIMIT / sizeof(float)) {
        int32_t stride_SIZE_loop = n_actual / stride_SIZE;
        int32_t stride_SIZE_remain = n_actual % stride_SIZE;

        for (int32_t i = 0; i < (stride_SIZE_loop > 0 ? stride_SIZE : stride_SIZE_remain); i++) {
            AscendC::DataCopyPad(dst[i * dstStride], src[i * srcStride],
                AscendC::DataCopyExtParams(stride_SIZE_loop + (i < stride_SIZE_remain), m_actual * sizeof(float),
                                           (srcStride * stride_SIZE - m_round) / C0_SIZE,
                                           (dstStride * stride_SIZE - m_actual) * sizeof(float), 0));
        }
    } else {
        auto dst_inc = dst;
        auto src_inc = src;
        auto m_byte = m_actual * sizeof(float);
        for (int32_t i = 0; i < n_actual; i++) {
            AscendC::DataCopyPad(dst_inc, src_inc,
                AscendC::DataCopyExtParams(1, m_byte, 0, 0, 0));
            dst_inc = dst_inc[dstStride];
            src_inc = src_inc[srcStride];
        }
    }
}

// 单批 zN 搬运核心（batch==1 分支原实现；issue #473 批量超限降级路径复用）：
// 行步长在 uint16 限内走单次 Nd2Nz，超限走逐行搬运兜底
__aicore__ __inline__ void load_matrix_zN_single(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                                 int32_t R, int32_t C,
                                                 int32_t valid_row, int32_t valid_col, int64_t stride)
{
    constexpr int32_t C0 = 32 / sizeof(float);

    if (stride < UINT16_STRIDE_LIMIT) {
        AscendC::DataCopy(
            dst, src,
            AscendC::Nd2NzParams(
                1,            // ndNum
                valid_row,             // nValue
                valid_col,      // dValue
                0,          // srcNdMatrixStride
                stride,     // srcDValue
                R,             // dstNzC0Stride
                1,              // dstNzNStride
                0)         // dstNzMatrixStride
        );
    } else {
        for (int32_t i = 0; i < valid_row; i++) {
            AscendC::DataCopy(
                dst[i * C0], src[i * stride],
                AscendC::DataCopyParams(
                    (valid_col + C0_SIZE - 1) / C0_SIZE,   // nBurst
                    1,     // lenBurst
                    0,                                      // srcGap
                    R - 1                                       // dstGap
                )
            );
        }
    }
}

__aicore__ __inline__ void load_matrix_zN(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                          int32_t R, int32_t C,
                                          int32_t valid_row, int32_t valid_col, int64_t stride, int32_t batch_size = 1,
                                          int64_t matrix_stride = 1)
{
    if (batch_size == 1) {
        load_matrix_zN_single(dst, src, R, C, valid_row, valid_col, stride);
    } else {
        // 批量路径 uint16 步长防护（issue #473）：Nd2NzParams 的 srcNdMatrixStride/
        // srcDValue 为 uint16_t 宽度，matrix_stride/stride 任一 ≥ UINT16_STRIDE_LIMIT
        // 时直传静默截断按错误跨度搬运（调用点 fftmatmul.h 传计算值 ldb * N 等，可超限
        // 且无任何报错）。对齐单矩阵路径口径：两步长均在限内保持单次批量 Nd2Nz
        // （正常 shape 零改动）；任一超限降级为逐批搬运，每批复用单矩阵路径的两档
        // 分段逻辑（批间矩阵跨度不再进入 Nd2Nz 字段，经 dst/src 基址偏移表达）
        if (matrix_stride < UINT16_STRIDE_LIMIT && stride < UINT16_STRIDE_LIMIT) {
            AscendC::DataCopy(
                dst, src,
                AscendC::Nd2NzParams(
                    batch_size,            // ndNum
                    valid_row,             // nValue
                    valid_col,      // dValue
                    matrix_stride,          // srcNdMatrixStride
                    stride,     // srcDValue
                    R,             // dstNzC0Stride
                    1,              // dstNzNStride
                    R * C)         // dstNzMatrixStride
            );
        } else {
            for (int32_t b = 0; b < batch_size; b++) {
                load_matrix_zN_single(dst[static_cast<int64_t>(b) * R * C],
                                      src[b * matrix_stride], R, C,
                                      valid_row, valid_col, stride);
            }
        }
    }
}

// 行步长超限逐行兜底（issue #473）：对齐单矩阵路径第三档逐行 DataCopy
// （每行 C0 对齐块、块间 dstGap=R0-1，与逐 R0 块 Nd2Nz 的 NZ 布局一致）
__aicore__ __inline__ void load_matrix_zZ_batch_rows(AscendC::LocalTensor<float> dst,
                                                     AscendC::GlobalTensor<float> src,
                                                     int32_t C,
                                                     int32_t valid_row, int32_t valid_col, int64_t stride,
                                                     int64_t srcBatchOffset, int64_t dstBatchOffset)
{
    constexpr int32_t R0 = 16;
    constexpr int32_t C0 = 32 / sizeof(float);

    int32_t loop = (valid_row + R0 - 1) / R0;
    int32_t remains = valid_row % R0;
    for (int32_t i = 0; i < loop; i++) {
        int32_t actual = (i == loop - 1 && remains > 0) ? remains : R0;
        for (int32_t j = 0; j < actual; j++) {
            AscendC::DataCopy(
                dst[dstBatchOffset + i * R0 * C + j * C0],
                src[srcBatchOffset + i * R0 * stride + j * stride],
                AscendC::DataCopyParams(
                    (valid_col + C0_SIZE - 1) / C0_SIZE,   // nBurst
                    1,     // lenBurst
                    0,                                      // srcGap
                    R0 - 1                                  // dstGap
                )
            );
        }
    }
}

// 批量 zZ 超限降级搬运（issue #473）：矩阵跨度或行步长超 uint16 上限时逐批搬运；
// 行步长在限内逐 R0 块 Nd2Nz（批间跨度经 dst/src 基址偏移表达，不再进入
// Nd2NzParams 字段），行步长超限时逐行 DataCopy 兜底
__aicore__ __inline__ void load_matrix_zZ_batched_fallback(AscendC::LocalTensor<float> dst,
                                                           AscendC::GlobalTensor<float> src,
                                                           int32_t R, int32_t C,
                                                           int32_t valid_row, int32_t valid_col, int64_t stride,
                                                           int32_t batch_size, int64_t matrix_stride)
{
    constexpr int32_t R0 = 16;

    int32_t loop = (valid_row + R0 - 1) / R0;
    int32_t remains = valid_row % R0;
    for (int32_t b = 0; b < batch_size; b++) {
        int64_t batchOffset = static_cast<int64_t>(b) * matrix_stride;
        int64_t dstBatchOffset = static_cast<int64_t>(b) * R * C;
        if (stride < UINT16_STRIDE_LIMIT) {
            for (int32_t i = 0; i < loop; i++) {
                int32_t actual = R0;
                if (i == loop - 1 && remains > 0) {
                    actual = remains;
                }
                AscendC::DataCopy(
                    dst[dstBatchOffset + i * R0 * C], src[batchOffset + i * R0 * stride],
                    AscendC::Nd2NzParams(
                        1, actual, valid_col, 0,      // ndNum/nValue/dValue/srcNdMatrixStride
                        stride, R0, 1, 0)             // srcDValue/dstNzC0Stride/dstNzNStride/dstNzMatrixStride
                );
            }
        } else {
            load_matrix_zZ_batch_rows(dst, src, C, valid_row, valid_col, stride,
                                      batchOffset, dstBatchOffset);
        }
    }
}

// batch>1 场景：按 R0 分块循环搬运，批间矩阵跨度 matrix_stride（自 load_matrix_zZ
// 拆出的独立实现，PR !285 触碰函数规模收敛；issue #473 增补 uint16 步长防护）
__aicore__ __inline__ void load_matrix_zZ_batched(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                                  int32_t R, int32_t C, int32_t valid_row, int32_t valid_col,
                                                  int64_t stride, int32_t batch_size, int64_t matrix_stride)
{
    constexpr int32_t R0 = 16;

    // 批量路径 uint16 步长防护（issue #473，口径同 load_matrix_zN 批量分支）：
    // matrix_stride/stride 任一 ≥ UINT16_STRIDE_LIMIT 时直传 Nd2NzParams 静默截断；
    // 两步长均在限内保持原分段循环（正常 shape 零改动），任一超限走降级搬运
    if (matrix_stride < UINT16_STRIDE_LIMIT && stride < UINT16_STRIDE_LIMIT) {
        int64_t srcNdStride = matrix_stride;
        int64_t srcNStride = stride;
        int32_t loop = (valid_row + R0 - 1) / R0;
        int32_t ndNum = batch_size;
        int32_t remains = valid_row % R0;
        for (int32_t i = 0; i < loop; i++) {
            int32_t actual = R0;
            if (i == loop - 1 && remains > 0) {
                actual = remains;
            }
            AscendC::DataCopy(
                dst[i * R0 * C], src[i * R0 * srcNStride],
                AscendC::Nd2NzParams(
                    ndNum,            // ndNum
                    actual,             // nValue
                    valid_col,      // dValue
                    srcNdStride,          // srcNdMatrixStride
                    srcNStride,     // srcDValue
                    R0,             // dstNzC0Stride
                    1,              // dstNzNStride
                    R * C)         // dstNzMatrixStride
            );
        }
        return;
    }
    load_matrix_zZ_batched_fallback(dst, src, R, C, valid_row, valid_col, stride, batch_size, matrix_stride);
}

__aicore__ __inline__ void load_matrix_zZ(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                          int32_t R, int32_t C,
                                          int32_t valid_row, int32_t valid_col, int64_t stride, int32_t batch_size = 1,
                                          int64_t matrix_stride = 1)
{
    if (batch_size == 1) {
        constexpr int32_t R0 = 16;
        constexpr int32_t C0 = 32 / sizeof(float);

        // 两档分段搬运收敛到 fft/fft_nd2nz_copy.h 单一实现（issue #466，
        // PR !285 codecheck 重复代码整改）；不命中两档时走下方逐行搬运。
        // 逐行搬运与模板版的 API 不同（DataCopyParams 对 Nd2NzParams），
        // 属本调用方既有实现，不做语义合并
        if (nd2nz_copy_segmented(dst, src, valid_row, valid_col, stride, C, R0)) {
            return;
        }
        for (int32_t i = 0; i < valid_row; i++) {
            int32_t idxR0 = i / R0;
            int32_t idxInR0 = i % R0;
            AscendC::DataCopy(
                dst[idxR0 * R0 * C + idxInR0 * C0], src[i * stride],
                AscendC::DataCopyParams(
                    (valid_col + C0_SIZE - 1) / C0_SIZE,   // nBurst
                    1,     // lenBurst
                    0,                                      // srcGap
                    15                                       // dstGap
                )
            );
        }
    } else {
        // batch>1 分段循环搬运已拆分至 load_matrix_zZ_batched（PR !285 触碰函数规模收敛）
        load_matrix_zZ_batched(dst, src, R, C, valid_row, valid_col, stride, batch_size, matrix_stride);
    }
}

#endif
