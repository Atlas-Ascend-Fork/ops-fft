/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSFFT_FFT_STRIDE_LIMIT_H
#define OPSFFT_FFT_STRIDE_LIMIT_H

// Nd2Nz 分段搬运 uint16 索引上限单一命名（issue #466）：原 kernel_utils.h 的
// UINT16_STRIDE_LIMIT 与 fft_common_kernel.h 的 FFT_UINT16_STRIDE_LIMIT 双名并存、
// 三个算子 kernel 另持局部 constexpr STRIDE_LIMIT，任一处调整其余不会同步
// （#318 host/device 同构实现漂移同类隐患）。本头文件仅含该常量定义，
// 供两个公共头各自包含；不并入 kernel_utils.h 是因为 fft_common_kernel.h 的
// 使用方与 kernel_utils.h 存在同名全局常量（BLOCK_SIZE/C0_SIZE 等），直接互相
// 包含会触发重定义编译失败
constexpr int64_t UINT16_STRIDE_LIMIT = 65536;

#endif
