/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT1_D_C2C_MIX_KERNEL_H
#define FFT1_D_C2C_MIX_KERNEL_H
// FftAllMixTilingData 统一取自公共定义（issue #254，原 arch35 本地副本已删除）
#include "fft_all_mix_tiling_data.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;

constexpr int THREAD_NUM_RAD2 = 1024;
constexpr int THREAD_NUM_RAD3 = 512;
constexpr int THREAD_NUM = 256;
constexpr int32_t MAX_FFT_STAGES_TILING = 32;
constexpr int64_t MAX_STOCKHAM_GENERAL_RADIX = 19;
constexpr int64_t MAX_GENERAL_RADIX = 20;
constexpr int jTILE = 512;
constexpr float MIX_OVERFLOW_GUARD = 128.0f;
constexpr float MIX_OVERFLOW_INV_GUARD = 1.0f / MIX_OVERFLOW_GUARD;
constexpr float MIX_MAX_FINITE = 3.402823466e+38f;

__simt_callee__ inline void FftMixSplitStockhamIndex(
    int64_t value, int64_t divisor, int64_t& quotient, int64_t& remainder)
{
    if (divisor == 1) {
        quotient = value;
        remainder = 0;
    } else if (divisor == 2) {
        quotient = value >> 1;
        remainder = value & 1;
    } else if (divisor == 4) {
        quotient = value >> 2;
        remainder = value & 3;
    } else if (divisor == 8) {
        quotient = value >> 3;
        remainder = value & 7;
    } else if (divisor == 16) {
        quotient = value >> 4;
        remainder = value & 15;
    } else if (divisor == 32) {
        quotient = value >> 5;
        remainder = value & 31;
    } else if (divisor == 64) {
        quotient = value >> 6;
        remainder = value & 63;
    } else {
        quotient = value / divisor;
        remainder = value - quotient * divisor;
    }
}

__simt_callee__ inline void FftMixDecodeStockhamIndices(
    int64_t i, int64_t batch, int64_t perBatch, int64_t blocks, int64_t prev,
    int64_t& bid, int64_t& block, int64_t& j)
{
    int64_t rem;
    if (batch == 1) {
        bid = 0;
        rem = i;
    } else {
        FftMixSplitStockhamIndex(i, perBatch, bid, rem);
    }
    if (blocks == 1) {
        block = 0;
        j = rem;
        return;
    }
    FftMixSplitStockhamIndex(rem, prev, block, j);
}

__simt_callee__ inline bool IsFiniteMix(float v)
{
    return (v >= -MIX_MAX_FINITE) && (v <= MIX_MAX_FINITE);
}

template <bool TRANSPOSE>
__simt_callee__ inline int64_t MixOutOffset(
    int64_t batchBase, int64_t realBid, int64_t x, int64_t N, int64_t M, int64_t y)
{
    if constexpr (TRANSPOSE) {
        return ((realBid * N + y) * M + x) << 1;
    }
    return (batchBase + y) << 1;
}

template <bool SCALE_OUT>
__simt_callee__ inline void ComputeRadix2Pair(
    float uRe, float uIm, float vRe, float vIm, float wRe, float wIm, float scale, float& y0Re, float& y0Im,
    float& y1Re, float& y1Im)
{
    float tRe = vRe * wRe - vIm * wIm;
    float tIm = vRe * wIm + vIm * wRe;
    y0Re = uRe + tRe;
    y0Im = uIm + tIm;
    y1Re = uRe - tRe;
    y1Im = uIm - tIm;
    if constexpr (SCALE_OUT) {
        y0Re *= scale;
        y0Im *= scale;
        y1Re *= scale;
        y1Im *= scale;
    }
    if (!IsFiniteMix(y0Re) || !IsFiniteMix(y0Im) || !IsFiniteMix(y1Re) || !IsFiniteMix(y1Im)) {
        const float suRe = uRe * MIX_OVERFLOW_INV_GUARD;
        const float suIm = uIm * MIX_OVERFLOW_INV_GUARD;
        const float svRe = vRe * MIX_OVERFLOW_INV_GUARD;
        const float svIm = vIm * MIX_OVERFLOW_INV_GUARD;
        const float stRe = svRe * wRe - svIm * wIm;
        const float stIm = svRe * wIm + svIm * wRe;
        const float outScale = SCALE_OUT ? (MIX_OVERFLOW_GUARD * scale) : MIX_OVERFLOW_GUARD;
        y0Re = (suRe + stRe) * outScale;
        y0Im = (suIm + stIm) * outScale;
        y1Re = (suRe - stRe) * outScale;
        y1Im = (suIm - stIm) * outScale;
    }
}

template <int R, bool SCALE_OUT, typename DftArr>
__simt_callee__ inline void RecomputeFixedRadixBin(
    const float xRe[R], const float xIm[R], const float wRe[R], const float wIm[R], const DftArr& dft, int q,
    float scale, float& yRe, float& yIm)
{
    yRe = xRe[0] * MIX_OVERFLOW_INV_GUARD;
    yIm = xIm[0] * MIX_OVERFLOW_INV_GUARD;
    for (int p = 1; p < R; ++p) {
        const float sxRe = xRe[p] * MIX_OVERFLOW_INV_GUARD;
        const float sxIm = xIm[p] * MIX_OVERFLOW_INV_GUARD;
        const float sbRe = sxRe * wRe[p] - sxIm * wIm[p];
        const float sbIm = sxRe * wIm[p] + sxIm * wRe[p];
        if (q == 0) {
            yRe += sbRe;
            yIm += sbIm;
        } else {
            const float dRe = dft[0][q][p];
            const float dIm = dft[1][q][p];
            yRe += sbRe * dRe - sbIm * dIm;
            yIm += sbRe * dIm + sbIm * dRe;
        }
    }
    const float outScale = SCALE_OUT ? (MIX_OVERFLOW_GUARD * scale) : MIX_OVERFLOW_GUARD;
    yRe *= outScale;
    yIm *= outScale;
}

template <int R, bool SCALE_OUT, bool TRANSPOSE, typename DftArr>
__simt_callee__ inline void ComputeFixedRadixOutputs(
    const float xRe[R], const float xIm[R], const float wRe[R], const float wIm[R], const DftArr& dft,
    __gm__ float* out, int64_t batchBase, int64_t realBid, int64_t x, int64_t N, int64_t M, int64_t outBase,
    int64_t prev, float scale)
{
    float bRe[R];
    float bIm[R];
    bRe[0] = xRe[0];
    bIm[0] = xIm[0];
    for (int p = 1; p < R; ++p) {
        bRe[p] = xRe[p] * wRe[p] - xIm[p] * wIm[p];
        bIm[p] = xRe[p] * wIm[p] + xIm[p] * wRe[p];
    }
    for (int q = 0; q < R; ++q) {
        float yRe = bRe[0];
        float yIm = bIm[0];
        for (int p = 1; p < R; ++p) {
            if (q == 0) {
                yRe += bRe[p];
                yIm += bIm[p];
            } else {
                const float dRe = dft[0][q][p];
                const float dIm = dft[1][q][p];
                yRe += bRe[p] * dRe - bIm[p] * dIm;
                yIm += bRe[p] * dIm + bIm[p] * dRe;
            }
        }
        if constexpr (SCALE_OUT) {
            yRe *= scale;
            yIm *= scale;
        }
        if (!IsFiniteMix(yRe) || !IsFiniteMix(yIm)) {
            RecomputeFixedRadixBin<R, SCALE_OUT>(xRe, xIm, wRe, wIm, dft, q, scale, yRe, yIm);
        }
        const int64_t outOff = MixOutOffset<TRANSPOSE>(batchBase, realBid, x, N, M, outBase + q * prev);
        out[outOff] = yRe;
        out[outOff + 1] = yIm;
    }
}

template <bool TRANSPOSE>
__simt_callee__ inline void ComputeTransposeCoords(
    int64_t bid, int64_t batchOffset, int64_t M, int64_t& realBid, int64_t& x)
{
    if constexpr (TRANSPOSE) {
        const int64_t realBatch = bid + batchOffset;
        realBid = realBatch / M;
        x = realBatch - realBid * M;
    } else {
        realBid = 0;
        x = 0;
    }
}

template <typename DftArr>
__simt_callee__ inline void LoadMixDftTile(__gm__ const float* dftMat, int64_t radix, DftArr& dft)
{
    const int64_t total = radix * radix * 2;
    for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
        const int64_t c = i & 1;
        const int64_t idx = i >> 1;
        const int64_t q = idx / radix;
        const int64_t p = idx - q * radix;
        dft[c][q][p] = dftMat[i];
    }
}

template <int R, bool SCALE_OUT, bool TRANSPOSE, typename DftArr>
__simt_callee__ inline void StockhamFixedRadixBody(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* dftMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N,
    int64_t batchOffset, int64_t len, int64_t prev, int64_t part, DftArr& dft)
{
    if (len <= 0 || prev <= 0 || N <= 0 || (TRANSPOSE && M <= 0)) {
        return;
    }
    LoadMixDftTile(dftMat, R, dft);
    asc_syncthreads();

    const float scale = SCALE_OUT ? (1.0f / static_cast<float>(N)) : 1.0f;
    const int64_t blocks = N / len;
    const int64_t perBatch = blocks * prev;
    if (perBatch <= 0) {
        asc_syncthreads();
        return;
    }
    const int64_t total = batch * perBatch;
    for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
        int64_t bid;
        int64_t block;
        int64_t j;
        FftMixDecodeStockhamIndices(i, batch, perBatch, blocks, prev, bid, block, j);
        const int64_t batchBase = bid * N;
        const int64_t base = batchBase + block * prev + j;

        float xRe[R];
        float xIm[R];
        float wRe[R];
        float wIm[R];
        wRe[0] = 1.0f;
        wIm[0] = 0.0f;
        for (int p = 0; p < R; ++p) {
            const int64_t inOff = (base + p * part) << 1;
            xRe[p] = in[inOff];
            xIm[p] = in[inOff + 1];
            if (p > 0) {
                const int64_t twOff = (p * prev + j) << 1;
                wRe[p] = twMat[twOff];
                wIm[p] = twMat[twOff + 1];
            }
        }
        int64_t realBid = 0;
        int64_t x = 0;
        ComputeTransposeCoords<TRANSPOSE>(bid, batchOffset, M, realBid, x);
        ComputeFixedRadixOutputs<R, SCALE_OUT, TRANSPOSE>(
            xRe, xIm, wRe, wIm, dft, out, batchBase, realBid, x, N, M, block * len + j, prev, scale);
    }
    asc_syncthreads();
}

template <bool SCALE_OUT, bool TRANSPOSE>
__simt_vf__ __launch_bounds__(THREAD_NUM_RAD2) inline void stockhamForwardRadix2(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N, int64_t batchOffset,
    int64_t len, int64_t prev, int64_t part)
{
    if (len <= 0 || prev <= 0 || N <= 0 || (TRANSPOSE && M <= 0)) {
        return;
    }
    const int64_t blocks = N / len;
    const int64_t perBatch = blocks * prev;
    if (perBatch <= 0) {
        return;
    }
    const int64_t total = batch * perBatch;
    const float scale = SCALE_OUT ? (1.0f / static_cast<float>(N)) : 1.0f;

    for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
        int64_t bid;
        int64_t block;
        int64_t j;
        FftMixDecodeStockhamIndices(i, batch, perBatch, blocks, prev, bid, block, j);
        const int64_t batchBase = bid * N;
        const int64_t base = batchBase + block * prev + j;
        const int64_t inOff0 = base << 1;
        const int64_t inOff1 = (base + part) << 1;
        const int64_t twOff = (prev + j) << 1;

        float y0Re = 0.0f;
        float y0Im = 0.0f;
        float y1Re = 0.0f;
        float y1Im = 0.0f;
        ComputeRadix2Pair<SCALE_OUT>(
            in[inOff0], in[inOff0 + 1], in[inOff1], in[inOff1 + 1], twMat[twOff], twMat[twOff + 1], scale, y0Re, y0Im,
            y1Re, y1Im);
        int64_t realBid = 0;
        int64_t x = 0;
        if constexpr (TRANSPOSE) {
            const int64_t realBatch = bid + batchOffset;
            realBid = realBatch / M;
            x = realBatch - realBid * M;
        }
        const int64_t y0 = block * len + j;
        const int64_t outOff0 = MixOutOffset<TRANSPOSE>(batchBase, realBid, x, N, M, y0);
        const int64_t outOff1 = MixOutOffset<TRANSPOSE>(batchBase, realBid, x, N, M, y0 + prev);
        out[outOff0] = y0Re;
        out[outOff0 + 1] = y0Im;
        out[outOff1] = y1Re;
        out[outOff1 + 1] = y1Im;
    }
}

template <bool SCALE_OUT, bool TRANSPOSE>
__simt_vf__ __launch_bounds__(THREAD_NUM_RAD3) inline void stockhamForwardRadix3(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* dftMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N,
    int64_t batchOffset, int64_t len, int64_t prev, int64_t part)
{
    __ubuf__ float dft[2][3][3];
    StockhamFixedRadixBody<3, SCALE_OUT, TRANSPOSE>(
        in, twMat, dftMat, out, batch, M, N, batchOffset, len, prev, part, dft);
}

template <bool SCALE_OUT, bool TRANSPOSE>
__simt_vf__ __launch_bounds__(THREAD_NUM) inline void stockhamForwardRadix5(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* dftMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N,
    int64_t batchOffset, int64_t len, int64_t prev, int64_t part)
{
    __ubuf__ float dft[2][5][5];
    StockhamFixedRadixBody<5, SCALE_OUT, TRANSPOSE>(
        in, twMat, dftMat, out, batch, M, N, batchOffset, len, prev, part, dft);
}

template <bool SCALE_OUT, bool TRANSPOSE>
__simt_vf__ __launch_bounds__(THREAD_NUM) inline void stockhamForwardRadix7(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* dftMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N,
    int64_t batchOffset, int64_t len, int64_t prev, int64_t part)
{
    __ubuf__ float dft[2][7][7];
    StockhamFixedRadixBody<7, SCALE_OUT, TRANSPOSE>(
        in, twMat, dftMat, out, batch, M, N, batchOffset, len, prev, part, dft);
}

template <bool SCALE_OUT, typename DftArr, typename TwArr>
__simt_callee__ inline void RecomputeGeneralBinScaled(
    __gm__ float* in, int64_t blockBaseIn, int64_t part, int64_t radix, int64_t q, int64_t j, const DftArr& dft,
    const TwArr& tw, float scale, float& resRe, float& resIm)
{
    int64_t inIdx = blockBaseIn;
    resRe = in[inIdx << 1] * MIX_OVERFLOW_INV_GUARD;
    resIm = in[(inIdx << 1) + 1] * MIX_OVERFLOW_INV_GUARD;
    inIdx += part;
    for (int p = 1; p < radix; ++p) {
        const int64_t inOff = inIdx << 1;
        const float sxRe = in[inOff] * MIX_OVERFLOW_INV_GUARD;
        const float sxIm = in[inOff + 1] * MIX_OVERFLOW_INV_GUARD;
        const float twRe = tw[0][p][j];
        const float twIm = tw[1][p][j];
        const float dftRe = dft[0][q][p];
        const float dftIm = dft[1][q][p];
        const float sbRe = sxRe * twRe - sxIm * twIm;
        const float sbIm = sxRe * twIm + sxIm * twRe;
        resRe += sbRe * dftRe - sbIm * dftIm;
        resIm += sbRe * dftIm + sbIm * dftRe;
        inIdx += part;
    }
    const float outScale = SCALE_OUT ? (MIX_OVERFLOW_GUARD * scale) : MIX_OVERFLOW_GUARD;
    resRe *= outScale;
    resIm *= outScale;
}

template <bool SCALE_OUT, typename DftArr, typename TwArr>
__simt_callee__ inline void ComputeGeneralBin(
    __gm__ float* in, int64_t blockBaseIn, int64_t part, int64_t radix, int64_t q, int64_t j, const DftArr& dft,
    const TwArr& tw, float scale, float& resRe, float& resIm)
{
    int64_t inIdx = blockBaseIn;
    resRe = in[inIdx << 1];
    resIm = in[(inIdx << 1) + 1];
    inIdx += part;
    for (int p = 1; p < radix; ++p) {
        const int64_t inOff = inIdx << 1;
        const float xRe = in[inOff];
        const float xIm = in[inOff + 1];
        const float twRe = tw[0][p][j];
        const float twIm = tw[1][p][j];
        const float dftRe = dft[0][q][p];
        const float dftIm = dft[1][q][p];
        const float bRe = xRe * twRe - xIm * twIm;
        const float bIm = xRe * twIm + xIm * twRe;
        resRe += bRe * dftRe - bIm * dftIm;
        resIm += bRe * dftIm + bIm * dftRe;
        inIdx += part;
    }
    if constexpr (SCALE_OUT) {
        resRe *= scale;
        resIm *= scale;
    }
    if (!IsFiniteMix(resRe) || !IsFiniteMix(resIm)) {
        RecomputeGeneralBinScaled<SCALE_OUT>(in, blockBaseIn, part, radix, q, j, dft, tw, scale, resRe, resIm);
    }
}

template <typename TwArr>
__simt_callee__ inline void LoadGeneralTwTile(
    __gm__ const float* twMat, int64_t radix, int64_t prev, int64_t jBase, int64_t tail, TwArr& tw)
{
    if (tail <= 0) {
        return;
    }
    const int64_t twCount = radix * tail * 2;
    for (int64_t i = threadIdx.x; i < twCount; i += blockDim.x) {
        const int64_t c = i & 1;
        const int64_t id = i >> 1;
        const int64_t p = id / tail;
        const int64_t j = id - p * tail;
        tw[c][p][j] = twMat[(p * prev + jBase + j) * 2 + c];
    }
}

template <bool SCALE_OUT, bool TRANSPOSE>
__simt_vf__ __launch_bounds__(THREAD_NUM) inline void stockhamForwardGeneral(
    __gm__ float* in, __gm__ float* twMat, __gm__ float* dftMat, __gm__ float* out, int64_t batch, int64_t M, int64_t N,
    int64_t batchOffset, int64_t len, int64_t radix, int64_t prev, int64_t part)
{
    if (radix <= 0 || radix > MAX_STOCKHAM_GENERAL_RADIX || len <= 0 || prev <= 0 || N <= 0 || (TRANSPOSE && M <= 0)) {
        return;
    }
    __ubuf__ float dft[2][MAX_GENERAL_RADIX][MAX_GENERAL_RADIX];
    __ubuf__ float tw[2][MAX_GENERAL_RADIX][jTILE];
    LoadMixDftTile(dftMat, radix, dft);

    const float scale = SCALE_OUT ? (1.0f / static_cast<float>(N)) : 1.0f;
    const int64_t blocks = N / len;
    if (blocks <= 0) {
        return;
    }
    for (int64_t jBase = 0; jBase < prev; jBase += jTILE) {
        const int64_t tail = (prev - jBase < jTILE) ? (prev - jBase) : jTILE;
        LoadGeneralTwTile(twMat, radix, prev, jBase, tail, tw);
        asc_syncthreads();

        const int64_t radixTail = radix * tail;
        const int64_t perBatch = blocks * radixTail;
        const int64_t total = batch * perBatch;
        for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
            int64_t bid;
            int64_t block;
            int64_t r;
            FftMixDecodeStockhamIndices(i, batch, perBatch, blocks, radixTail, bid, block, r);
            int64_t q;
            int64_t j;
            FftMixSplitStockhamIndex(r, tail, q, j);
            const int64_t globalJ = jBase + j;
            const int64_t batchBase = bid * N;
            int64_t realBid = 0;
            int64_t x = 0;
            ComputeTransposeCoords<TRANSPOSE>(bid, batchOffset, M, realBid, x);
            float resRe = 0.0f;
            float resIm = 0.0f;
            ComputeGeneralBin<SCALE_OUT>(
                in, batchBase + block * prev + globalJ, part, radix, q, j, dft, tw, scale, resRe, resIm);
            const int64_t outOff =
                MixOutOffset<TRANSPOSE>(batchBase, realBid, x, N, M, block * len + q * prev + globalJ);
            out[outOff] = resRe;
            out[outOff + 1] = resIm;
        }
        asc_syncthreads();
    }
}

#endif

extern "C" __global__ __vector__ void fft_c2c_arch35_mix_multi_core(
    __gm__ float* input, __gm__ float* dftMatrix, __gm__ float* twMat, __gm__ int32_t* radixList, __gm__ float* output,
    __gm__ float* workspace, __gm__ uint8_t* tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

    AscendC::GlobalTensor<uint64_t> global;
    AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        global);
    auto tilingData = reinterpret_cast<__gm__ FftAllMixTilingData*>(tiling);

    int64_t batchSize64 = tilingData->batchSize;
    int64_t fftN = tilingData->fftN;
    int32_t radixListLen = tilingData->radixListLen;
    int64_t outer = tilingData->outer;
    int32_t scaleOut = tilingData->scaleOut;
    int32_t transpose = tilingData->transpose;

    int64_t blockIdx64 = AscendC::GetBlockIdx();
    int64_t blockNum64 = AscendC::GetBlockNum();
    if (batchSize64 <= 0 || batchSize64 > INT32_MAX || fftN <= 0 || fftN > INT32_MAX || blockNum64 <= 0 ||
        blockIdx64 < 0 || blockIdx64 >= blockNum64 || radixListLen <= 0 || radixListLen > MAX_FFT_STAGES_TILING ||
        (transpose != 0 && outer <= 0)) {
        return;
    }

    int64_t localBatch64 = (batchSize64 + blockNum64 - 1) / blockNum64;
    int64_t batchStart64 = localBatch64 * blockIdx64;

    if (batchStart64 >= batchSize64) {
        return;
    }

    localBatch64 = (localBatch64 < batchSize64 - batchStart64) ? localBatch64 : (batchSize64 - batchStart64);
    int64_t localBatch = localBatch64;
    int64_t batchStart = batchStart64;

    int64_t localOffset = batchStart64 * fftN * 2;
    int64_t fullBufferFloats = batchSize64 * fftN * 2;

    __gm__ float* inputLocal = input + localOffset;
    __gm__ float* workspaceLocal0 = workspace + localOffset;
    __gm__ float* workspaceLocal1 = workspace + fullBufferFloats + localOffset;
    __gm__ float* outputLocal = output + localOffset;

    int64_t len = 1;
    int64_t twOffset = 0;
    int64_t dftOffset = 0;

    for (int32_t stage = 0; stage < radixListLen; ++stage) {
        int64_t radix = radixList[stage];
        if (radix <= 0 || radix > MAX_STOCKHAM_GENERAL_RADIX || (fftN % radix) != 0 || len > fftN / radix) {
            return;
        }

        int64_t prev = len;
        len *= radix;

        int64_t part = fftN / radix;
        bool isLast = (stage == radixListLen - 1);

        __gm__ float* stageInput = inputLocal;
        if (stage > 0) {
            stageInput = ((stage - 1) & 1) ? workspaceLocal1 : workspaceLocal0;
        }

        __gm__ float* stageOutput = outputLocal;

        if (isLast) {
            if (transpose) {
                stageOutput = output;
            } else {
                stageOutput = outputLocal;
            }
        } else {
            stageOutput = (stage & 1) ? workspaceLocal1 : workspaceLocal0;
        }

        __gm__ float* twStage = twMat + twOffset * 2;
        __gm__ float* dftStage = dftMatrix + dftOffset * 2;

        AscendC::PipeBarrier<PIPE_V>();

        if (isLast) {
            if (scaleOut) {
                if (transpose) {
                    if (radix == 2) {
                        asc_vf_call<stockhamForwardRadix2<true, true>>(
                            dim3(THREAD_NUM_RAD2), stageInput, twStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 3) {
                        asc_vf_call<stockhamForwardRadix3<true, true>>(
                            dim3(THREAD_NUM_RAD3), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 5) {
                        asc_vf_call<stockhamForwardRadix5<true, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 7) {
                        asc_vf_call<stockhamForwardRadix7<true, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else {
                        asc_vf_call<stockhamForwardGeneral<true, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, radix, prev, part);
                    }
                } else {
                    if (radix == 2) {
                        asc_vf_call<stockhamForwardRadix2<true, false>>(
                            dim3(THREAD_NUM_RAD2), stageInput, twStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 3) {
                        asc_vf_call<stockhamForwardRadix3<true, false>>(
                            dim3(THREAD_NUM_RAD3), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 5) {
                        asc_vf_call<stockhamForwardRadix5<true, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 7) {
                        asc_vf_call<stockhamForwardRadix7<true, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else {
                        asc_vf_call<stockhamForwardGeneral<true, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, radix, prev, part);
                    }
                }
            } else {
                if (transpose) {
                    if (radix == 2) {
                        asc_vf_call<stockhamForwardRadix2<false, true>>(
                            dim3(THREAD_NUM_RAD2), stageInput, twStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 3) {
                        asc_vf_call<stockhamForwardRadix3<false, true>>(
                            dim3(THREAD_NUM_RAD3), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 5) {
                        asc_vf_call<stockhamForwardRadix5<false, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 7) {
                        asc_vf_call<stockhamForwardRadix7<false, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else {
                        asc_vf_call<stockhamForwardGeneral<false, true>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, radix, prev, part);
                    }
                } else {
                    if (radix == 2) {
                        asc_vf_call<stockhamForwardRadix2<false, false>>(
                            dim3(THREAD_NUM_RAD2), stageInput, twStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 3) {
                        asc_vf_call<stockhamForwardRadix3<false, false>>(
                            dim3(THREAD_NUM_RAD3), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 5) {
                        asc_vf_call<stockhamForwardRadix5<false, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else if (radix == 7) {
                        asc_vf_call<stockhamForwardRadix7<false, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, prev, part);
                    } else {
                        asc_vf_call<stockhamForwardGeneral<false, false>>(
                            dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                            batchStart, len, radix, prev, part);
                    }
                }
            }
        } else {
            if (radix == 2) {
                asc_vf_call<stockhamForwardRadix2<false, false>>(
                    dim3(THREAD_NUM_RAD2), stageInput, twStage, stageOutput, localBatch, outer, fftN, batchStart, len,
                    prev, part);
            } else if (radix == 3) {
                asc_vf_call<stockhamForwardRadix3<false, false>>(
                    dim3(THREAD_NUM_RAD3), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN,
                    batchStart, len, prev, part);
            } else if (radix == 5) {
                asc_vf_call<stockhamForwardRadix5<false, false>>(
                    dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN, batchStart,
                    len, prev, part);
            } else if (radix == 7) {
                asc_vf_call<stockhamForwardRadix7<false, false>>(
                    dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN, batchStart,
                    len, prev, part);
            } else {
                asc_vf_call<stockhamForwardGeneral<false, false>>(
                    dim3(THREAD_NUM), stageInput, twStage, dftStage, stageOutput, localBatch, outer, fftN, batchStart,
                    len, radix, prev, part);
            }
        }

        twOffset += radix * prev;
        dftOffset += radix * radix;
    }

#endif
}

#endif // FFT1_D_C2C_MIX_KERNEL_H
