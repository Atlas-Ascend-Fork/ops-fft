/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_RADIX2_HOST_COMMON_H
#define FFT_RADIX2_HOST_COMMON_H

#include <cstdint>
#include <limits>
#include <vector>

#include "fft_common_core.h"

// radix-2 族（fft_b/fft_n）host 侧 W/T 矩阵生成公共实现（!131 codecheck 重复代码收敛：
// 两入口原各持一份逐字重复实现，仅注释与换行差异；!102 codecheck 跨文件同构块收敛先例）

inline bool ComputeWMatrixTotalPairs(uint32_t radix, size_t& totalPairs)
{
    if (radix == 0) {
        return false;
    }
    const size_t r = static_cast<size_t>(radix);
    if (r > std::numeric_limits<size_t>::max() / r) {
        return false;
    }
    totalPairs = r * r;
    if (totalPairs > std::numeric_limits<size_t>::max() / 4ULL ||
        totalPairs > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    return true;
}

inline void FillWMatrixRadix2(
    std::vector<float>& matrix, uint32_t radix, bool forward, bool isLastIter, size_t totalPairs)
{
    const double sign = forward ? -1.0 : 1.0;
    const size_t r = static_cast<size_t>(radix);
    for (size_t k = 0; k < totalPairs; ++k) {
        const size_t i = k / r;
        const size_t j = k % r;
        const size_t row0 = isLastIter ? i : (2 * i);
        const size_t row1 = isLastIter ? (i + r) : (2 * i + 1);
        const double negAngle = -1.0 * K_2PI / static_cast<double>(r) * static_cast<double>(i) * static_cast<double>(j);
        const float cosVal = static_cast<float>(cos(negAngle));
        matrix[row0 * 2 * r + j] = cosVal;
        matrix[row0 * 2 * r + r + j] = static_cast<float>(sin(negAngle) * sign);
        matrix[row1 * 2 * r + j] = static_cast<float>(sin(-negAngle) * sign);
        matrix[row1 * 2 * r + r + j] = cosVal;
    }
}

// W 矩阵（radix-2 点级旋转矩阵）：isLastIter 区分末级（row i / i+radix 布局）与非末级
// （row 2*i / 2*i+1 布局）；forward 翻转 sin 项符号，方向语义由 kernel 按 fftDirection 消费
inline std::vector<float> InitWMatrixRadix2(uint32_t radix, bool forward, bool isLastIter)
{
    size_t totalPairs = 0;
    if (!ComputeWMatrixTotalPairs(radix, totalPairs)) {
        return {};
    }
    const size_t size = 4ULL * totalPairs;
    std::vector<float> matrix(size, 0.f);
    FillWMatrixRadix2(matrix, radix, forward, isLastIter, totalPairs);
    return matrix;
}

// T 矩阵（级间旋转矩阵，仅迭代 0..size-2，末级无 T 矩阵）：函数体仅使用 radixVec 与
// iterIndex——fftN/forward 形参已删除（issue #279），T 矩阵不区分方向，方向由 kernel
// 按 fftDirection 处理；K_2PI 复用 fft_common_core.h 公共常量（issue #271）
inline std::vector<float> InitTMatrix(const std::vector<uint32_t>& radixVec, uint32_t iterIndex)
{
    if (iterIndex >= radixVec.size() || radixVec[iterIndex] == 0) {
        return {};
    }
    const size_t radix = static_cast<size_t>(radixVec[iterIndex]);
    size_t tempCol = 1;
    for (size_t j = static_cast<size_t>(iterIndex) + 1; j < radixVec.size(); j++) {
        if (radixVec[j] == 0) {
            return {};
        }
        const size_t nextRadix = static_cast<size_t>(radixVec[j]);
        if (tempCol > std::numeric_limits<size_t>::max() / nextRadix) {
            return {};
        }
        tempCol *= nextRadix;
    }

    if (radix > std::numeric_limits<size_t>::max() / 2 || (radix * 2) > std::numeric_limits<size_t>::max() / tempCol) {
        return {};
    }
    const size_t size = radix * 2 * tempCol;
    std::vector<float> matrix(size, 0.f);

    // Formula: angle = -2*pi/(radix * tempCol) * i * j
    const double angle_base = -1.0 * K_2PI / (static_cast<double>(radix) * static_cast<double>(tempCol));

    for (size_t i = 0; i < radix; ++i) {
        for (size_t j = 0; j < tempCol; ++j) {
            // Layout: [2*i*tempCol + j] for real, [(2*i+1)*tempCol + j] for imag
            const double angle = angle_base * static_cast<double>(i) * static_cast<double>(j);
            matrix[2 * i * tempCol + j] = static_cast<float>(cos(angle));
            matrix[(2 * i + 1) * tempCol + j] = static_cast<float>(sin(angle));
        }
    }
    return matrix;
}

#endif // FFT_RADIX2_HOST_COMMON_H
