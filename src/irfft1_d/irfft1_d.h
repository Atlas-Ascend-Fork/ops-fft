/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef IRFFT1_D_H
#define IRFFT1_D_H

#include <cstdint>
#include "acl/acl.h"

/* 导出宏定义（issue #523）：Windows 下以 ACLFFT_EXPORTS 区分库构建与库消费，
 * 构建本库时定义得到 dllexport，消费侧包含本头并链接库时得到 dllimport；
 * 非 Windows 平台保持 default 可见性不变 */
#if defined(_WIN32) || defined(__CYGWIN__)
    #ifdef ACLFFT_EXPORTS
        #define ACLFFT_API __declspec(dllexport)
    #else
        #define ACLFFT_API __declspec(dllimport)
    #endif
#else
    #define ACLFFT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * norm 归一化模式：当前版本两个带 norm 参数的入口（Irfft1DFft/Irfft1DDft）均仅支持
 * 0=BACKWARD（无缩放），传非 0 值返回 ACL_ERROR_INVALID_PARAM，后续版本再扩展
 * ORTHO/FORWARD 语义（issue #91）。
 */
ACLFFT_API aclError
aclfftIrfft1DFft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream);

ACLFFT_API aclError
aclfftIrfft1DDft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream);

// isForward 契约（issue #240）：C2R 恒为逆变换，仅接受 0
ACLFFT_API aclError aclfftIrfft1DC2RFft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches,
                                        int isForward, void* stream);

#ifdef __cplusplus
}
#endif

#endif
