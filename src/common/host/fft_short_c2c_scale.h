/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_SHORT_C2C_SCALE_H
#define FFT_SHORT_C2C_SCALE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace OpsFft {
// Short DFT and mixed-radix kernels can overflow a partial sum before
// cancellation. Keep each transform independent, including in-place calls.
class ShortC2CScale {
public:
    const float* Prepare(const float* input, uint32_t n, uint32_t batches)
    {
        buffer_.clear();
        scaled_.clear();
        constexpr uint32_t shortLimit = 256;
        if (n < 2 || n > shortLimit) {
            return input;
        }
        width_ = 2 * static_cast<size_t>(n);
        const size_t count = width_ * batches;
        for (size_t offset = 0; offset < count; offset += width_) {
            const float factor = ScaleFactor(input + offset, width_);
            if (factor == 1.0f) {
                continue;
            }
            if (buffer_.empty()) {
                buffer_.assign(input, input + count);
            }
            scaled_.emplace_back(offset, factor);
            for (size_t j = offset; j < offset + width_; ++j) {
                buffer_[j] *= 1.0f / factor;
            }
        }
        return buffer_.empty() ? input : buffer_.data();
    }

    void Restore(float* output) const
    {
        for (const auto& row : scaled_) {
            for (size_t j = row.first; j < row.first + width_; ++j) {
                output[j] *= row.second;
            }
        }
    }

private:
    static float ScaleFactor(const float* row, size_t width)
    {
        float peak = 0.0f;
        float smallest = std::numeric_limits<float>::max();
        for (size_t j = 0; j < width; ++j) {
            const float value = std::fabs(row[j]);
            if (!std::isfinite(value)) {
                return 1.0f;
            }
            peak = std::max(peak, value);
            if (value > 0.0f) {
                smallest = std::min(smallest, value);
            }
        }
        // Each component sums at most 2*n real products. Use powers of
        // two and avoid pushing a small nonzero input into the FTZ range.
        const float limit = std::numeric_limits<float>::max() / static_cast<float>(width);
        float factor = 1.0f;
        while (peak >= limit) {
            peak *= 0.5f;
            factor *= 2.0f;
        }
        return smallest < std::numeric_limits<float>::min() * factor ? 1.0f : factor;
    }

    size_t width_ = 0;
    std::vector<float> buffer_;
    std::vector<std::pair<size_t, float>> scaled_;
};
} // namespace OpsFft

#endif
