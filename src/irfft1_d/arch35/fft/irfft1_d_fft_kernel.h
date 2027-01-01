/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef IRFFT1_D_FFT_KERNEL_H
#define IRFFT1_D_FFT_KERNEL_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;

constexpr uint32_t VF_MAX_THREAD_NUM = 512;
constexpr int32_t MAX_FFT_STAGES = 32;

__simt_callee__ inline void ComplexMul(
    float ar, float ai, float br, float bi, float &cr, float &ci)
{
    cr = ar * br - ai * bi;
    ci = ar * bi + ai * br;
}

__simt_vf__ LAUNCH_BOUND(VF_MAX_THREAD_NUM) __aicore__ void FftC2RHermitianExpand(
    __gm__ float * __restrict__ gm_input,
    __gm__ float * __restrict__ gm_workspace,
    int64_t batchSize,
    int64_t fftN,
    int64_t wsOffset)
{
    int64_t D = fftN / 2 + 1;
    int64_t totalComplex = batchSize * fftN;

    int64_t tid = static_cast<int64_t>(Simt::GetThreadIdx<0>());
    int64_t stride = static_cast<int64_t>(Simt::GetThreadNum<0>());

    int64_t wsFloatOffset = wsOffset / sizeof(float);

    for (int64_t idx = tid; idx < totalComplex; idx += stride) {
        int64_t b = (batchSize == 1) ? 0 : idx / fftN;
        int64_t k = (batchSize == 1) ? idx : idx % fftN;

        int64_t outFloatIdx = wsFloatOffset + (b * fftN + k) * 2;

        if (k < D) {
            int64_t inFloatIdx = (b * D + k) * 2;
            const bool isRealOnlyBin = (k == 0) || ((fftN % 2 == 0) && (k == fftN / 2));
            gm_workspace[outFloatIdx]     = gm_input[inFloatIdx];
            gm_workspace[outFloatIdx + 1] = isRealOnlyBin ? 0.0f : gm_input[inFloatIdx + 1];
        } else {
            int64_t i = fftN - k;
            if (i >= 1 && i < D) {
                int64_t inFloatIdx = (b * D + i) * 2;
                gm_workspace[outFloatIdx]     =  gm_input[inFloatIdx];
                gm_workspace[outFloatIdx + 1] = -gm_input[inFloatIdx + 1];
            } else {
                gm_workspace[outFloatIdx]     = 0.0f;
                gm_workspace[outFloatIdx + 1] = 0.0f;
            }
        }
    }
}

// A partial sum may overflow before later terms cancel. The retry reserves
// four bits for at most seven complex terms and restores the scale after rotation.
template <bool scaled>
__simt_callee__ inline void C2RButterfly(
    __gm__ float *inputBuf, __gm__ float *fftMat, __gm__ float *twMat,
    int32_t radix, int64_t M, bool rotate, float &resultRe, float &resultIm)
{
    constexpr float guard = 16.0f;
    resultRe = 0.0f;
    resultIm = 0.0f;

    for (int32_t v = 0; v < radix; v++) {
        float wrRe = fftMat[v];
        float wrIm = fftMat[radix + v];
        int64_t xFloatIdx = v * M * 2;
        float xRe = inputBuf[xFloatIdx];
        float xIm = inputBuf[xFloatIdx + 1];
        if constexpr (scaled) {
            xRe *= 1.0f / guard;
            xIm *= 1.0f / guard;
        }
        float mulRe, mulIm;
        ComplexMul(wrRe, wrIm, xRe, xIm, mulRe, mulIm);
        resultRe += mulRe;
        resultIm += mulIm;
    }

    if (rotate) {
        float tRe = twMat[0];
        float tIm = twMat[M];

        float tmpRe, tmpIm;
        ComplexMul(resultRe, resultIm, tRe, tIm, tmpRe, tmpIm);
        resultRe = tmpRe;
        resultIm = tmpIm;
    }

    if constexpr (scaled) {
        resultRe *= guard;
        resultIm *= guard;
    }
}

__simt_vf__ LAUNCH_BOUND(VF_MAX_THREAD_NUM) __aicore__ void FftC2RStockhamForwardStage(
    __gm__ float * __restrict__ inputBuf,
    __gm__ float * __restrict__ outputBuf,
    __gm__ float * __restrict__ fftMat,
    __gm__ float * __restrict__ twMat,
    int32_t radix,
    int64_t M,
    int64_t currentBatch,
    int32_t step,
    int32_t radixListLen)
{
    int64_t tid = static_cast<int64_t>(Simt::GetThreadIdx<0>());
    int64_t stride = static_cast<int64_t>(Simt::GetThreadNum<0>());

    int64_t totalOutputComplex = currentBatch * radix * M;

    for (int64_t outIdx = tid; outIdx < totalOutputComplex; outIdx += stride) {
        int64_t batchIdx = outIdx / (radix * M);
        int64_t rem = outIdx - batchIdx * (radix * M);
        int64_t u = rem / M;
        int64_t n2 = rem - u * M;

        auto input = inputBuf + (batchIdx * radix * M + n2) * 2;
        auto weights = fftMat + 2 * u * radix;
        auto twiddle = twMat + 2 * u * M + n2;
        bool rotate = step < radixListLen - 1;
        float resultRe, resultIm;
        C2RButterfly<false>(input, weights, twiddle, radix, M, rotate, resultRe, resultIm);
        constexpr float maxFloat = 0x1.fffffep127f;
        if (!(resultRe >= -maxFloat && resultRe <= maxFloat && resultIm >= -maxFloat && resultIm <= maxFloat)) {
            C2RButterfly<true>(input, weights, twiddle, radix, M, rotate, resultRe, resultIm);
        }

        int64_t outComplexIdx = (batchIdx * radix + u) * M + n2;
        int64_t outFloatIdx = outComplexIdx * 2;
        outputBuf[outFloatIdx]     = resultRe;
        outputBuf[outFloatIdx + 1] = resultIm;
    }
}

__simt_vf__ LAUNCH_BOUND(VF_MAX_THREAD_NUM) __aicore__ void FftC2RTransposeStage(
    __gm__ float * __restrict__ inputBuf,
    __gm__ float * __restrict__ outputBuf,
    int32_t radix,
    int64_t M,
    int64_t currentBatch)
{
    int64_t tid = static_cast<int64_t>(Simt::GetThreadIdx<0>());
    int64_t stride = static_cast<int64_t>(Simt::GetThreadNum<0>());
    int64_t totalComplex = currentBatch * radix * M;

    for (int64_t outIdx = tid; outIdx < totalComplex; outIdx += stride) {
        int64_t batchIdx = outIdx / (M * radix);
        int64_t rem = outIdx - batchIdx * (M * radix);
        int64_t n2 = rem / radix;
        int64_t k1 = rem - n2 * radix;

        int64_t inComplexIdx = batchIdx * radix * M + k1 * M + n2;
        int64_t inFloatIdx = inComplexIdx * 2;

        float re = inputBuf[inFloatIdx];
        float im = inputBuf[inFloatIdx + 1];

        int64_t outFloatIdx = outIdx * 2;
        outputBuf[outFloatIdx]     = re;
        outputBuf[outFloatIdx + 1] = im;
    }
}

__simt_vf__ LAUNCH_BOUND(VF_MAX_THREAD_NUM) __aicore__ void FftC2RRealNormalize(
    __gm__ float * __restrict__ gm_workspace,
    __gm__ float * __restrict__ gm_output,
    int64_t batchSize,
    int64_t fftN,
    int64_t wsOffset)
{
    int64_t totalElements = batchSize * fftN;

    int64_t tid = static_cast<int64_t>(Simt::GetThreadIdx<0>());
    int64_t stride = static_cast<int64_t>(Simt::GetThreadNum<0>());

    int64_t wsFloatOffset = wsOffset / sizeof(float);

    for (int64_t idx = tid; idx < totalElements; idx += stride) {
        float re = gm_workspace[wsFloatOffset + idx * 2];
        gm_output[idx] = re;  // hfft: no normalization by N
    }
}

class FftC2RKernelMultiCore {
public:
    __aicore__ inline FftC2RKernelMultiCore() {}

    __aicore__ inline void Init(
        __gm__ float * __restrict__ gm_input,
        __gm__ float * __restrict__ gm_fft_matrix_array,
        __gm__ float * __restrict__ gm_tw_matrix_array,
        __gm__ float * __restrict__ radix_list,
        __gm__ float * __restrict__ gm_output,
        __gm__ float * __restrict__ gm_workspace,
        __gm__ uint8_t * __restrict__ gm_tiling_para);

    __aicore__ inline void Process();

private:
    __gm__ float * __restrict__ gm_input_core_;
    __gm__ float * __restrict__ gm_fft_matrix_array_;
    __gm__ float * __restrict__ gm_tw_matrix_array_;
    __gm__ float * __restrict__ gm_output_core_;
    __gm__ float * __restrict__ gm_workspace_core_;

    int64_t batchSize_;
    int64_t fftN_;
    int32_t radixListLen_;
    int64_t workspaceOffsets_[5];  // Original tiling offsets (not used in multi-core)

    int64_t localWorkspaceOffsets_[2];

    __gm__ int32_t * __restrict__ gm_radix_arr_;
    __gm__ int64_t * __restrict__ gm_M_arr_;
    __gm__ int64_t * __restrict__ gm_fft_offset_arr_;
    __gm__ int64_t * __restrict__ gm_tw_offset_arr_;

    int64_t blockIdx_;
    int64_t blockNum_;
    int64_t batchStart_;
    int64_t localBatchSize_;
};

__aicore__ inline bool ValidateC2RTilingParams(
    int64_t batchSize,
    int64_t fftN,
    int32_t radixListLen,
    __gm__ int32_t * __restrict__ gmRadixArr,
    __gm__ int64_t * __restrict__ gmMArr)
{
    if (batchSize <= 0 || fftN <= 1 || radixListLen <= 0 || radixListLen > MAX_FFT_STAGES) {
        return false;
    }
    if (gmRadixArr == nullptr || gmMArr == nullptr) {
        return false;
    }
    // Stockham 因子链一致性校验（issue #1155，对齐 43618f5 在 C2C 的实现口径）：
    // 分解对象为 fftN 本身（host SetTilingData 以 tempN=fftN 逐级分解并校验收敛），
    // 各级 radix >= 2、remaining 整除 radix、M == remaining/radix、末级 remaining == 1。
    // 消费侧 FftC2RStockhamForwardStage/FftC2RTransposeStage 按 currentBatch×radix×M
    // 与 tempBatch /= radix 展开 workspace 双缓冲写入，不一致链（如 radix=2、M=9999）
    // 通过正性校验后按错误几何越过缓冲边界造成 GM 越界写
    int64_t remaining = fftN;
    for (int32_t step = 0; step < radixListLen; step++) {
        const int64_t radix = static_cast<int64_t>(gmRadixArr[step]);
        const int64_t mVal = gmMArr[step];
        if (radix < 2 || mVal <= 0) {
            return false;
        }
        if ((remaining % radix) != 0) {
            return false;
        }
        const int64_t expectedM = remaining / radix;
        if (mVal != expectedM) {
            return false;
        }
        remaining = expectedM;
    }
    return remaining == 1;
}

__aicore__ inline void FftC2RKernelMultiCore::Init(
    __gm__ float * __restrict__ gm_input,
    __gm__ float * __restrict__ gm_fft_matrix_array,
    __gm__ float * __restrict__ gm_tw_matrix_array,
    __gm__ float * __restrict__ radix_list,
    __gm__ float * __restrict__ gm_output,
    __gm__ float * __restrict__ gm_workspace,
    __gm__ uint8_t * __restrict__ gm_tiling_para)
{
    auto tiling_buf = reinterpret_cast<__gm__ uint8_t *>(gm_tiling_para);

    batchSize_ = (*(__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf));
    fftN_ = (*(__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf + 8));
    radixListLen_ = (*(__gm__ int32_t *)((__gm__ uint8_t *)tiling_buf + 16));

    for (int32_t i = 0; i < 5; i++) {
        workspaceOffsets_[i] = (*(__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf + 24 + 8 * i));
    }

    int64_t baseOffset = 24 + 5 * 8;
    gm_radix_arr_ = (__gm__ int32_t *)((__gm__ uint8_t *)tiling_buf + baseOffset);
    gm_M_arr_ = (__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf + baseOffset + MAX_FFT_STAGES * 4);
    gm_fft_offset_arr_ = (__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf + baseOffset + MAX_FFT_STAGES * 4 +
                                            MAX_FFT_STAGES * 8);
    gm_tw_offset_arr_ = (__gm__ int64_t *)((__gm__ uint8_t *)tiling_buf + baseOffset + MAX_FFT_STAGES * 4 +
                                           MAX_FFT_STAGES * 8 * 2);

    if (!ValidateC2RTilingParams(batchSize_, fftN_, radixListLen_, gm_radix_arr_, gm_M_arr_)) {
        localBatchSize_ = 0;
        return;
    }

    blockIdx_ = static_cast<int64_t>(GetBlockIdx());
    blockNum_ = static_cast<int64_t>(GetBlockNum());
    if (blockNum_ <= 0) {
        blockNum_ = 1;
    }

    int64_t batchesPerCore = batchSize_ / blockNum_;
    int64_t extraBatches = batchSize_ % blockNum_;

    if (blockIdx_ < 0 || blockIdx_ >= blockNum_) {
        batchStart_ = 0;
        localBatchSize_ = 0;
    } else if (blockIdx_ < extraBatches) {
        batchStart_ = blockIdx_ * (batchesPerCore + 1);
        localBatchSize_ = batchesPerCore + 1;
    } else {
        batchStart_ = extraBatches * (batchesPerCore + 1) + (blockIdx_ - extraBatches) * batchesPerCore;
        localBatchSize_ = batchesPerCore;
    }

    int64_t perBatchComplexBytes = fftN_ * static_cast<int64_t>(sizeof(float)) * 2;

    int64_t inputByteOffset = batchStart_ * (fftN_ / 2 + 1) * static_cast<int64_t>(sizeof(float)) * 2;
    int64_t outputByteOffset = batchStart_ * fftN_ * static_cast<int64_t>(sizeof(float));

    gm_input_core_ = (__gm__ float *)((__gm__ uint8_t *)gm_input + inputByteOffset);
    gm_output_core_ = (__gm__ float *)((__gm__ uint8_t *)gm_output + outputByteOffset);
    gm_workspace_core_ = gm_workspace;  // Same global pointer for all cores
    gm_fft_matrix_array_ = gm_fft_matrix_array;
    gm_tw_matrix_array_ = gm_tw_matrix_array;

    localWorkspaceOffsets_[0] = workspaceOffsets_[0] + batchStart_ * perBatchComplexBytes;
    localWorkspaceOffsets_[1] = workspaceOffsets_[1] + batchStart_ * perBatchComplexBytes;
}

__aicore__ inline void FftC2RKernelMultiCore::Process()
{
    // 原 blockIdx_ > blockNum_ - 1 恒假守卫已删除：GetBlockIdx() 恒小于 GetBlockNum()，
    // 多余核的早退防线由下方 localBatchSize_ <= 0 承担
    if (localBatchSize_ <= 0) {
        return;
    }

    Simt::VF_CALL<FftC2RHermitianExpand>(
        Simt::Dim3{VF_MAX_THREAD_NUM, 1, 1},
        gm_input_core_,
        gm_workspace_core_,
        localBatchSize_,
        fftN_,
        localWorkspaceOffsets_[0]);

    int64_t tempBatch = localBatchSize_;
    for (int32_t step = 0; step < radixListLen_; step++) {
        __gm__ float * __restrict__ inputBuf;
        __gm__ float * __restrict__ outputBuf;
        if (step % 2 == 0) {
            inputBuf  = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[0]);
            outputBuf = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[1]);
        } else {
            inputBuf  = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[1]);
            outputBuf = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[0]);
        }

        __gm__ float * __restrict__ fftMat = gm_fft_matrix_array_ + gm_fft_offset_arr_[step];
        __gm__ float * __restrict__ twMat  = gm_tw_matrix_array_  + gm_tw_offset_arr_[step];

        Simt::VF_CALL<FftC2RStockhamForwardStage>(
            Simt::Dim3{VF_MAX_THREAD_NUM, 1, 1},
            inputBuf,
            outputBuf,
            fftMat,
            twMat,
            gm_radix_arr_[step],
            gm_M_arr_[step],
            tempBatch,
            step,
            radixListLen_);

        tempBatch *= gm_radix_arr_[step];
    }

    bool useWs1 = (radixListLen_ % 2 == 1);
    tempBatch = localBatchSize_;

    for (int32_t s = 0; s < radixListLen_; s++) {
        tempBatch *= gm_radix_arr_[s];
    }

    for (int32_t step = radixListLen_ - 1; step >= 0; step--) {
        __gm__ float * __restrict__ inputBuf;
        __gm__ float * __restrict__ outputBuf;
        if (useWs1) {
            inputBuf  = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[1]);
            outputBuf = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[0]);
        } else {
            inputBuf  = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[0]);
            outputBuf = (__gm__ float *)((__gm__ uint8_t *)gm_workspace_core_ + localWorkspaceOffsets_[1]);
        }

        Simt::VF_CALL<FftC2RTransposeStage>(
            Simt::Dim3{VF_MAX_THREAD_NUM, 1, 1},
            inputBuf,
            outputBuf,
            gm_radix_arr_[step],
            gm_M_arr_[step],
            tempBatch / gm_radix_arr_[step]);

        tempBatch /= gm_radix_arr_[step];
        useWs1 = !useWs1;
    }

    Simt::VF_CALL<FftC2RRealNormalize>(
        Simt::Dim3{VF_MAX_THREAD_NUM, 1, 1},
        gm_workspace_core_,
        gm_output_core_,
        localBatchSize_,
        fftN_,
        localWorkspaceOffsets_[0]);

    return;
}

#endif

extern "C" __global__ __aicore__ void fft_c2r_multi_core(
    __gm__ float * __restrict__ gm_input,
    __gm__ float * __restrict__ gm_fft_matrix_array,
    __gm__ float * __restrict__ gm_tw_matrix_array,
    __gm__ float * __restrict__ radix_list,
    __gm__ float * __restrict__ gm_output,
    __gm__ float * __restrict__ gm_workspace,
    __gm__ uint8_t * __restrict__ gm_tiling_para)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::GlobalTensor<uint64_t> global;
    AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        global);
    FftC2RKernelMultiCore kernel;
    kernel.Init(gm_input, gm_fft_matrix_array, gm_tw_matrix_array, radix_list,
                gm_output, gm_workspace, gm_tiling_para);
    kernel.Process();
#endif
}

#endif
