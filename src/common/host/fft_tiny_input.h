/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_TINY_INPUT_H
#define FFT_TINY_INPUT_H

#include <cmath>
#include <cstddef>
#include <vector>

namespace OpsFft {
// A power-of-two lift keeps small products and partial sums normal on
// devices that flush subnormals to zero. Scale the entire input or none
// of it so interleaved and contiguous transforms use the same rule.
class TinyFftInput {
public:
    TinyFftInput(const float* input, size_t bytes) : input_(input)
    {
        const size_t count = bytes / sizeof(float);
        bool nonzero = false;
        for (size_t i = 0; i < count; ++i) {
            const float magnitude = std::fabs(input[i]);
            // Leave at least 32 exponent bits for growth after scaling.
            if (!(magnitude <= 0x1p-96f)) {
                return;
            }
            nonzero = nonzero || magnitude != 0.0f;
        }
        if (nonzero) {
            scaled_.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                scaled_.push_back(input[i] * factor_);
            }
        }
    }

    const float* Data() const
    {
        return scaled_.empty() ? input_ : scaled_.data();
    }

    // R2C and C2R do not have equal input and output byte counts.
    void Restore(float* output, size_t bytes) const
    {
        if (!scaled_.empty()) {
            for (size_t i = 0; i < bytes / sizeof(float); ++i) {
                output[i] *= 1.0f / factor_;
            }
        }
    }

private:
    static constexpr float factor_ = 0x1p64f;
    const float* input_;
    std::vector<float> scaled_;
};
} // namespace OpsFft

#endif
