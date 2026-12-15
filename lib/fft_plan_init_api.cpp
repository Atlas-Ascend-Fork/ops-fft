/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <iostream>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"
#include "fft_error.h"
#include "fft_plan_validate.h"

static const uint32_t COMPLEX_PART = 2;

/**
 * @brief 计算数据大小和元素大小
 */
// 计算数据大小（issue #136）：返回 aclfftResult 便于上浮溢出错误；
// 乘积全程 __builtin_mul_overflow 防回绕，溢出返回 ACLFFT_INVALID_SIZE
static aclfftResult calculate_data_sizes(aclfftHandle_t* plan) {
    // element_size 为本函数局部中间量（issue #214：句柄 input/output/element_size
    // 死字段删除后，尺寸计算保留其溢出防护价值，结果不再写入句柄）
    size_t element_size = 0;
    switch (plan->type) {
        case ACLFFT_C2C:
        case ACLFFT_R2C:
        case ACLFFT_C2R:
            element_size = sizeof(float);  // 单精度
            break;
        case ACLFFT_Z2Z:
        case ACLFFT_D2Z:
        case ACLFFT_Z2D:
            element_size = sizeof(double);  // 双精度
            break;
        default:
            element_size = sizeof(float);
            break;
    }

    // 防溢出乘法助手：任意一步回绕即失败
    auto mul_checked = [](size_t a, size_t b, size_t& out) -> bool {
        return !__builtin_mul_overflow(a, b, &out);
    };

    // 计算实数侧全量元素数（所有维度乘积 × batch）
    size_t full_elements = 1;
    for (int i = 0; i < plan->rank; ++i) {
        if (!mul_checked(full_elements, static_cast<size_t>(plan->lengths[i]), full_elements)) {
            return ACLFFT_INVALID_SIZE;
        }
    }
    if (!mul_checked(full_elements, static_cast<size_t>(plan->batch), full_elements)) {
        return ACLFFT_INVALID_SIZE;
    }

    // Hermitian packed 元素数：最后一维用 floor(n/2)+1，其余维不变
    size_t packed_elements = 1;
    for (int i = 0; i < plan->rank - 1; ++i) {
        if (!mul_checked(packed_elements, static_cast<size_t>(plan->lengths[i]), packed_elements)) {
            return ACLFFT_INVALID_SIZE;
        }
    }
    if (!mul_checked(packed_elements, static_cast<size_t>(plan->lengths[plan->rank - 1] / 2 + 1), packed_elements) ||
        !mul_checked(packed_elements, static_cast<size_t>(plan->batch), packed_elements)) {
        return ACLFFT_INVALID_SIZE;
    }

    // 根据类型调整大小（含 ×COMPLEX_PART 与 ×element_size 的溢出防护）
    size_t complex_full = 0;
    size_t complex_packed = 0;
    if (!mul_checked(full_elements, static_cast<size_t>(COMPLEX_PART), complex_full) ||
        !mul_checked(packed_elements, static_cast<size_t>(COMPLEX_PART), complex_packed)) {
        return ACLFFT_INVALID_SIZE;
    }

    // 尺寸计算结果仅作溢出校验（issue #214：input_size/output_size 死字段删除，
    // 溢出防护保留，乘积写入丢弃型局部量）
    size_t input_size = 0;
    size_t output_size = 0;
    if (plan->type == ACLFFT_R2C || plan->type == ACLFFT_D2Z) {
        // 实数到复数：输入是实数全量，输出按 Hermitian packed
        if (!mul_checked(full_elements, element_size, input_size) ||
            !mul_checked(complex_packed, element_size, output_size)) {
            return ACLFFT_INVALID_SIZE;
        }
    } else if (plan->type == ACLFFT_C2R || plan->type == ACLFFT_Z2D) {
        // 复数到实数：输入按 Hermitian packed，输出是实数全量
        if (!mul_checked(complex_packed, element_size, input_size) ||
            !mul_checked(full_elements, element_size, output_size)) {
            return ACLFFT_INVALID_SIZE;
        }
    } else {
        // C2C 或 Z2Z：输入输出都是复数全量
        if (!mul_checked(complex_full, element_size, input_size) ||
            !mul_checked(complex_full, element_size, output_size)) {
            return ACLFFT_INVALID_SIZE;
        }
    }
    return ACLFFT_SUCCESS;
}

/**
 * @brief 初始化 1D FFT Plan
 *
 * @param plan Plan 句柄
 * @param nx X 维度大小
 * @param type 变换类型
 * @param batch 批量大小
 * @param dimType 维度方向，必须为 ACLFFT_HORIZONTAL 或 ACLFFT_VERTICAL
 * @param workSize 输出参数：返回所需工作空间大小（bytes），可为 nullptr
 * @return aclfftResult 错误码
 */
aclfftResult aclfftMakePlan1d(aclfftHandle plan, int nx, aclfftType type, int batch,
                              int dimType, size_t* workSize) {
    aclfftHandle_t* impl = plan;

    // 参数验证
    ACLFFT_CHECK_PLAN_NOT_INITIALIZED(impl);
    ACLFFT_CHECK_PARAM(nx > 0, ACLFFT_INVALID_SIZE);
    ACLFFT_CHECK_PARAM(batch > 0, ACLFFT_INVALID_SIZE);
    ACLFFT_CHECK_PARAM(dimType == ACLFFT_HORIZONTAL || dimType == ACLFFT_VERTICAL, ACLFFT_INVALID_VALUE);
    ACLFFT_CHECK_PARAM(aclfft_is_valid_type(type), ACLFFT_INVALID_TYPE);
    // 创建期拒绝当前无 1D 执行实现的类型（issue #171，对齐 #135 的 2D 处理）：
    // Z2Z/D2Z/Z2D 执行入口为恒 NOT_IMPLEMENTED 空桩，原行为"创建成功、执行期
    // 报错"使错误暴露过晚。1D 执行层当前仅支持 C2C/R2C/C2R，
    // 待双精度实现落地后放开对应分支。
    if (type != ACLFFT_C2C && type != ACLFFT_R2C && type != ACLFFT_C2R) {
        std::cerr << "[ops-fft] aclfftMakePlan1d: type=" << static_cast<int>(type)
                  << " has no 1D execution implementation yet" << std::endl;
        return ACLFFT_NOT_SUPPORTED;
    }
    // 创建期按 dimType 强制 FFT_1D.md 声明的 fftSize 域约束（issue #190）：
    // 横向 nx ≤ 2^27；纵向 nx ∈ [256, 2^18] 且为 2 的幂。原仅校验 nx > 0，
    // 非法尺寸 plan 创建成功、错误推迟到执行期才暴露。
    // 域校验收敛为共享实现（issue #270），与 aclfftPlan1d 单点维护
    if (FftPlanValidate1DSize(dimType, nx, "aclfftMakePlan1d") != ACLFFT_SUCCESS) {
        return ACLFFT_INVALID_SIZE;
    }

    // 设置基本参数
    impl->rank = 1;
    impl->lengths[0] = nx;
    impl->batch = batch;
    impl->type = type;

    // batch/stride 先定型，再计算数据大小（issue #138）：
    // VERTICAL 编码为 batch=1/stride=batch（有意设计），sizes 必须在定型后计算，
    // 保证 plan 元数据自洽（总量 = batch × 单份）
    if (dimType == ACLFFT_VERTICAL) {
        impl->batch = 1;
        impl->stride[0] = batch;
    } else {
        impl->stride[0] = 1;
    }

    // 计算数据大小（issue #136）：乘积全程用 __builtin_mul_overflow 防溢出回绕，
    // 溢出时置 0 并返回 INVALID_SIZE（当前无消费方，接入前不会误用回绕值）
    if (calculate_data_sizes(impl) != ACLFFT_SUCCESS) {
        return ACLFFT_INVALID_SIZE;
    }

    // 返回工作空间大小（暂时设为 0）
    if (workSize != nullptr) {
        *workSize = 0;
    }

    // 标记为已初始化
    impl->is_initialized = true;

    return ACLFFT_SUCCESS;
}

/**
 * @brief 初始化 2D FFT Plan
 *
 * @param plan Plan 句柄
 * @param batch 批量大小
 * @param nx X 维度大小
 * @param ny Y 维度大小
 * @param type 变换类型
 * @param workSize 输出参数：返回所需工作空间大小（bytes），可为 nullptr
 * @return aclfftResult 错误码
 */
aclfftResult aclfftMakePlan2d(aclfftHandle plan, int batch, int nx, int ny, aclfftType type,
                              size_t* workSize) {
    aclfftHandle_t* impl = plan;

    ACLFFT_CHECK_PLAN_NOT_INITIALIZED(impl);
    ACLFFT_CHECK_PARAM(nx > 0, ACLFFT_INVALID_SIZE);
    ACLFFT_CHECK_PARAM(ny > 0, ACLFFT_INVALID_SIZE);
    ACLFFT_CHECK_PARAM(batch > 0, ACLFFT_INVALID_SIZE);
    ACLFFT_CHECK_PARAM(aclfft_is_valid_type(type), ACLFFT_INVALID_TYPE);
    // 创建期拒绝当前无 2D 执行实现的类型（issue #208，对齐 #171 1D 门禁与
    // #135 Plan2d 包装口径）：2D 执行层仅 C2C 有实现（R2C/C2R 为 weak 声明
    // 全仓无定义，Z2Z/D2Z/Z2D 无 2D 分发），原行为"创建成功、执行期报错"
    // 使错误暴露过晚。待 2D R2C/C2R 实现落地后放开对应分支
    if (type != ACLFFT_C2C) {
        std::cerr << "[ops-fft] aclfftMakePlan2d: type=" << static_cast<int>(type)
                  << " has no 2D execution implementation yet" << std::endl;
        return ACLFFT_NOT_SUPPORTED;
    }

    // 创建期按执行层实际支持域校验尺寸（issue #286，对齐 #190 1D 创建期补域口径）：
    // 2D 执行层仅 {32,64,128}×{32,64,128} 有 DD 实现，原仅校验 nx/ny > 0，
    // 非 DD 尺寸 plan 创建成功、直到 aclfftExecC2C 才报 NOT_SUPPORTED，错误
    // 暴露时点后移；域谓词与执行层收敛于 fft_plan_validate.h 单一事实源
    if (FftPlanValidate2DSize(nx, ny, "aclfftMakePlan2d") != ACLFFT_SUCCESS) {
        return ACLFFT_NOT_SUPPORTED;
    }

    impl->rank = 2;
    impl->lengths[0] = nx;
    impl->lengths[1] = ny;
    impl->batch = batch;
    impl->type = type;
    impl->stride[0] = 1;
    impl->stride[1] = 1;

    // issue #136：溢出防护版本，失败上浮给调用方（aclfftPlan2d 会清理 plan）
    if (calculate_data_sizes(impl) != ACLFFT_SUCCESS) {
        return ACLFFT_INVALID_SIZE;
    }

    if (workSize != nullptr) {
        *workSize = 0;
    }

    impl->is_initialized = true;

    return ACLFFT_SUCCESS;
}

/**
 * @brief 初始化 3D FFT Plan

 * 占位实现，返回 ACLFFT_NOT_IMPLEMENTED
 * @param plan Plan 句柄
 * @param nx X 维度大小
 * @param ny Y 维度大小
 * @param nz Z 维度大小
 * @param type 变换类型
 * @param workSize 输出参数：返回所需工作空间大小（bytes），可为 nullptr
 * @return aclfftResult 错误码
 */
aclfftResult aclfftMakePlan3d(aclfftHandle plan, int nx, int ny, int nz, aclfftType type,
                              size_t* workSize) {
    // 3 维执行当前为 NOT_IMPLEMENTED 桩，(void) 消参与同族桩口径一致（issue #281，
    // 消除 -Wunused-parameter 告警）
    (void)plan;
    (void)nx;
    (void)ny;
    (void)nz;
    (void)type;
    (void)workSize;
    // 暂不实现
    return ACLFFT_NOT_IMPLEMENTED;
}
