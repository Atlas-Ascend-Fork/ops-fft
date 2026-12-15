/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rfft1_d_fast.h
 * \brief
 */

#ifndef RFFT1_D_FAST_H
#define RFFT1_D_FAST_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../../../common/host/fft_matmul_headers.h"
#include "common_func.h"

using DTYPE_X = float;
using DTYPE_Y = float;

using namespace matmul;

constexpr uint32_t BLOCK_LEN_FP32 = 8;
constexpr uint32_t MAX_VEC_ELEMS_PER_REP = 64;
constexpr uint32_t MAX_FACTORS_LEN = 3;
constexpr uint32_t RFFT_HALF = 2;
constexpr uint32_t COMPLEX = 2;

constexpr uint32_t NZ_BORDER = 8;
constexpr uint32_t NZ_BLOCK = 16;

constexpr uint32_t TILING_FAST_BASE_M = 128;
constexpr uint32_t TILING_FAST_BASE_N = 128;
constexpr uint32_t TILING_FAST_BASE_K = 64;
constexpr uint32_t TILING_FAST_BASE_DEFAULT = 16;
constexpr uint32_t TILING_FAST_DEPTH_A = 8;
constexpr uint32_t TILING_FAST_DEPTH_B = 7;

class KernelRfftFastDFT {
private:
    const uint32_t fftLength;
    // norm 成员已删除：全程无读取，归一化实际在 host 生成 DFT 矩阵时烤入
    // （Rfft1DDftGen 的 normParam，issue #121）
    const uint32_t batchesPerCore;
    const uint32_t leftOverBatches;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_X> dftGm;

    uint32_t dftOverallSize;
    const __gm__ float* dftMatrix;

public:
    TPipe pipe;
    using inputAType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_X>;
    using inputBType = MatmulType<TPosition::GM, CubeFormat::NZ, DTYPE_X>;
    using outputCType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_Y>;
    Matmul<inputAType, inputAType, outputCType> matmulObj;
    Matmul<inputAType, inputBType, outputCType> matmulObjNZ;

    uint32_t batches;
    uint32_t advancedBatches;
    uint32_t totalBatches;
    uint32_t modeLength;
    uint32_t cores;
    uint32_t batchesPerCoreCeil;

public:
    // 构造参数 factors 已删除：原参数接收后从未存储、从未使用（issue #99）
    __aicore__ inline KernelRfftFastDFT(
        const uint32_t& length, const uint32_t& batchesPerCore, const uint32_t& leftOverBatches,
        const uint32_t& dftOverallSize)
        : fftLength(length),
          batchesPerCore(batchesPerCore),
          leftOverBatches(leftOverBatches),
          dftOverallSize(dftOverallSize)
    {
        modeLength = (fftLength / RFFT_HALF + 1) * COMPLEX;

        cores = GetBlockNum();
        ASSERT(cores != 0 && "block dim can not be zero!");
        if (cores == 0) {
            batches = 0;
            advancedBatches = 0;
            totalBatches = 0;
            batchesPerCoreCeil = 0;
            return;
        }

        batches = batchesPerCore * cores + leftOverBatches;
        advancedBatches = (leftOverBatches == 0 || leftOverBatches >= cores) ? 0 : cores - leftOverBatches;
        // ceil 补齐批数与每核批数按 uint64 计算后再窄化（issue #516）：全 uint32
        // 链路在 batches 接近 UINT32_MAX 时回绕（整除组合回绕为 0 触发
        // CountWholeDft 除零、非整除组合批数错值），入口 >INT32_MAX 门禁下
        // batches+advancedBatches < 2^32，窄化无损；正常路径数值不变
        uint64_t totalBatches64 = static_cast<uint64_t>(batches) + advancedBatches;
        totalBatches = static_cast<uint32_t>(totalBatches64);
        batchesPerCoreCeil = static_cast<uint32_t>(totalBatches64 / cores);
    }

    // The host partitions batches by AIC. Only sub-block zero drives each
    // AIV group, so convert its physical index to the matching AIC index.
    __aicore__ inline uint32_t BatchCoreIndex() const
    {
        const uint32_t index = GetBlockIdx();
        if (g_coreType != AIV) {
            return index;
        }
        const uint32_t ratio = GetTaskRation();
        return ratio > 1 ? index / ratio : index;
    }

    // 每核 matmul 行数（issue #525）：满核处理 ceil 行，尾核只处理 rem 行，与
    // CountWholeDft 的分段边界（fullBlocks * ceil 起算）配套；原全核统一 ceil 行
    // 叠加"尾核从 batches - ceil 起算"导致尾核与倒数第二个满核重叠 ceil-rem 行。
    // 不参与计算的核保持原 ceil 口径（CountWholeDft 中提前返回，matmul 不启动）
    __aicore__ inline uint32_t LocalBatches() const
    {
        if (cores == 0 || batches == 0 || batchesPerCoreCeil == 0) {
            return 0;
        }
        uint32_t coreIdx = BatchCoreIndex();
        if (batches <= cores) {
            return batchesPerCoreCeil;
        }
        uint32_t fullBlocks = batches / batchesPerCoreCeil;
        uint32_t rem = batches % batchesPerCoreCeil;
        if (coreIdx < fullBlocks) {
            return batchesPerCoreCeil;
        }
        if (rem > 0 && coreIdx == fullBlocks) {
            return rem;
        }
        return batchesPerCoreCeil;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dftMatrix, GM_ADDR y)
    {
        // 缓冲上界按 uint64 计算后再传参（issue #516）：SetGlobalBuffer 形参为
        // uint64_t，uint32 乘积先回绕再提升会得到错误上界；寻址偏移本就为 int64，
        // 此处仅修上界口径
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, static_cast<uint64_t>(totalBatches) * fftLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y, static_cast<uint64_t>(batches) * modeLength);

        dftGm.SetGlobalBuffer((__gm__ DTYPE_X*)dftMatrix, dftOverallSize);
    }

    // 数据流为 matmul 直读/直写 GM（CubeDftMul 系列直接以 GlobalTensor 参与
    // IterateAll），无独立 UB 搬入/搬出阶段；原 CopyIn/CopyOut 为守卫后空体的纯
    // no-op，注释却声称 GM↔UB 搬运，误导数据流理解，已删除（issue #409），
    // Process 仅保留计算段（子核守卫在 CountWholeDft 内）
    __aicore__ inline void Process()
    {
        Compute();
    }

private:
    __aicore__ void CubeDftMul(
        GlobalTensor<DTYPE_X>& a1, GlobalTensor<DTYPE_X>& b1, GlobalTensor<DTYPE_Y>& c1, bool accumulate = false)
    {
        matmulObj.SetTensorA(a1);
        matmulObj.SetTensorB(b1);
        matmulObj.IterateAll(c1, accumulate);

        matmulObj.End();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ void CubeDftMul1(
        GlobalTensor<DTYPE_X>& a1, GlobalTensor<DTYPE_X>& b1, GlobalTensor<DTYPE_Y>& c1, bool accumulate = false)
    {
        matmulObjNZ.SetTensorA(a1);
        matmulObjNZ.SetTensorB(b1);
        matmulObjNZ.IterateAll(c1, accumulate);

        matmulObjNZ.End();
        PipeBarrier<PIPE_ALL>();
    }

    // Count DFT directly (the entire input is multiplied on 1 DFT matrix)
    __aicore__ inline void CountWholeDft()
    {
        if (g_coreType == AIV and GetSubBlockIdx() != 0) {
            return;
        }
        if (cores == 0 || batches == 0 || batchesPerCoreCeil == 0 || fftLength == 0) {
            return;
        }
        int64_t offset;
        uint32_t coreIdx = BatchCoreIndex();
        if (batches <= cores) {
            if (coreIdx < batches) {
                offset = static_cast<int64_t>(totalBatches / cores) * coreIdx;
            } else {
                return;
            }
        } else {
            uint32_t fullBlocks = batches / batchesPerCoreCeil;
            uint32_t rem = batches % batchesPerCoreCeil;
            if (coreIdx < fullBlocks) {
                offset = static_cast<int64_t>(batchesPerCoreCeil) * coreIdx;
            } else if (rem > 0 && coreIdx == fullBlocks) {
                // 尾核从 fullBlocks * ceil 起算（issue #525）：原从 batches - ceil
                // 起算，ceil > rem 时与倒数第二个满核区间重叠，重复计算且同址
                // 并发双写；改后各核区间两两不相交且并集恰好覆盖全部 batch，
                // 行数由 LocalBatches() 同步给 matmul M 维
                offset = static_cast<int64_t>(batchesPerCoreCeil) * fullBlocks;
            } else {
                return;
            }
        }
        int64_t offsetX = fftLength * offset;
        int64_t offsetY = modeLength * offset;

        GlobalTensor<DTYPE_X> inputX = xGm[offsetX];
        GlobalTensor<DTYPE_X> inputDFT = dftGm;
        GlobalTensor<DTYPE_Y> outputY = yGm[offsetY];
        if (fftLength % NZ_BLOCK && fftLength % NZ_BLOCK <= NZ_BORDER) {
            CubeDftMul(inputX, inputDFT, outputY);
        } else {
            CubeDftMul1(inputX, inputDFT, outputY);
        }
    }

    // Depending on the input length perform an FFT computation
    __aicore__ inline void Compute()
    {
        CountWholeDft();
    }
};

__aicore__ inline TCubeTiling PrepareTiling(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    if (k % NZ_BLOCK > 0 && k % NZ_BLOCK <= NZ_BORDER) {
        tiling.Kb = k;
    } else {
        // NZ 分支的 DFT 权重矩阵在 host 侧按 DftMatrPadLen<NZ_BLOCK> 恒补齐（含 k%16==0）；
        // 若按 BLOCK_LEN_FP32(=8) 计算，k 为 16 的倍数时 Kb 少 8 行导致 matmul 错位。
        tiling.Kb = k + (NZ_BLOCK - k % NZ_BLOCK);
    }
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    bool good_tiling = (k > MAX_VEC_ELEMS_PER_REP) || ((k & (k - 1)) == 0);
    tiling.baseM = good_tiling ? TILING_FAST_BASE_M : TILING_FAST_BASE_DEFAULT;
    tiling.baseN = good_tiling ? TILING_FAST_BASE_N : TILING_FAST_BASE_DEFAULT;
    tiling.baseK = good_tiling ? TILING_FAST_BASE_K : TILING_FAST_BASE_DEFAULT;
    tiling.depthA1 = TILING_FAST_DEPTH_A;
    tiling.depthB1 = TILING_FAST_DEPTH_B;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

#endif // RFFT1_D_FAST_H
