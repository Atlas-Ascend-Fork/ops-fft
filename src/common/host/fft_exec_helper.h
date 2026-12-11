/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_EXEC_HELPER_H
#define FFT_EXEC_HELPER_H

#include <cmath>
#include <exception>
#include <new>
#include <vector>
#include <algorithm>
#include <iostream>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"
#include "fft_error.h"
#include "tiling/platform/platform_ascendc.h"

constexpr int K_RADIX_2 = 2;
constexpr int K_RADIX_MIX = -2;
constexpr int K_RADIX_ANY = -1;
constexpr int K_N_FFT_256 = 256;
constexpr int K_N_FFT_32768 = 32768;

// R2C/C2R 1D exec 入口公共校验（arch32/arch35 共用，消除跨文件重复）：
// 统一校验空指针、is_initialized 与 rank=1（weak 符号可被直接调用，lib 层校验
// 可被绕过，未初始化 plan 的 lengths/stride 为 0 值垃圾语义，issue #191）。
// 调用方须紧随其后执行 ACLFFT_EXEC_EXPECT_TYPE 校验 plan 类型（类型不匹配返回
// ACLFFT_INVALID_TYPE），再检查 stride[0] > 1 拒绝 VERTICAL 布局（issue #75）：
// 不在此宏提前返回 ACLFFT_NOT_IMPLEMENTED，以免掩盖类型错误并导致调用方的
// post-type stride 检查成为死代码。
// 注意：fft1_d C2C 不适用本宏（Ascend910B 的 Stride kernel 支持纵向布局）。
#define ACLFFT_EXEC_1D_ENTRY_CHECKS(impl, idata, odata, tag) \
    do { \
        (void)(tag); \
        ACLFFT_CHECK_PARAM((impl) != nullptr && (idata) != nullptr && (odata) != nullptr, ACLFFT_INVALID_VALUE); \
        ACLFFT_CHECK_PARAM((impl)->is_initialized, ACLFFT_INVALID_PLAN); \
        ACLFFT_CHECK_PARAM((impl)->rank == 1, ACLFFT_INVALID_VALUE); \
    } while (0)

// 类型校验（issue #191）：与 ACLFFT_EXEC_1D_ENTRY_CHECKS 配套使用，直连入口
// 收到类型不匹配的 plan（如 R2C plan 传给 ExecC2R_1D）时返回错误而非按错误
// 类型语义访问输入缓冲。
// 宏名更名（issue #281）：该宏实为通用的 rank 后类型校验，1D/2D 入口共用，
// 原 ACLFFT_EXEC_1D_EXPECT_TYPE 的 "1D" 命名对 2D 调用方构成语义误导
#define ACLFFT_EXEC_EXPECT_TYPE(impl, expectedType, tag) \
    do { \
        if ((impl)->type != (expectedType)) { \
            std::cerr << "[ops-fft] " << tag << ": plan type=" << static_cast<int>((impl)->type) \
                      << " does not match expected " << static_cast<int>(expectedType) << std::endl; \
            return ACLFFT_INVALID_TYPE; \
        } \
    } while (0)

// 1D exec 入口异常边界公共包装（issue #664，对齐 fft1_d_n.cpp !369 捕获口径）：
// 六个 extern "C" 入口的宿主侧 std::vector 分配（orderedFactorize/deDuplicates、
// GetFftConfigs 静态表首次构造等）在内存紧张时可抛异常，统一经本包装捕获
// std::bad_alloc/std::exception 并返回 ACLFFT_INTERNAL_ERROR，避免异常穿透
// extern "C" 边界导致 std::terminate。收敛为公共 helper 消除六处跨文件重复
// 代码块（对齐 !102 codecheck 重复代码整改口径）；catch (...) 兜底非
// std::exception 派生异常（issue #689，对齐 #683/#686 已落码口径）
template <typename Func>
inline aclfftResult AclfftExecGuardExceptions(const char* entry, Func&& fn)
{
    try {
        return fn();
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] " << entry << ": host memory allocation failed: " << e.what() << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] " << entry << ": unexpected exception: " << e.what() << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] " << entry << ": unknown exception" << std::endl;
        return ACLFFT_INTERNAL_ERROR;
    }
}

inline const char* SocVersionToString(platform_ascendc::SocVersion v) {
    using SV = platform_ascendc::SocVersion;
    switch (v) {
        case SV::ASCEND910:    return "Ascend910";
        case SV::ASCEND910B:   return "Ascend910B";
        case SV::ASCEND950:    return "Ascend950";
        case SV::ASCEND310P:   return "Ascend310P";
        case SV::ASCEND310B:   return "Ascend310B";
        case SV::ASCEND910_93: return "Ascend910_93";
        default:               return "Unknown";
    }
}

inline std::vector<int64_t> RADIX_2 = {2};
inline std::vector<int64_t> RADIX_MIX = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};

inline std::vector<int64_t> orderedFactorize(int64_t size)
{
    std::vector<int64_t> factors{};
    if (size <= 0) {
        return factors;
    }

    int64_t bound = static_cast<int64_t>(std::sqrt(size));
    for (int64_t factor = 2; factor <= bound;) {
        if (size % factor == 0) {
            factors.push_back(factor);
            size /= factor;
            bound = static_cast<int64_t>(std::sqrt(size));
        } else {
            factor++;
        }
    }

    if (size != 1) {
        factors.push_back(size);
    }

    return factors;
}

inline std::vector<int64_t> deDuplicates(const std::vector<int64_t> &duplicates)
{
    std::vector<int64_t> uniques;
    for (int64_t item : duplicates) {
        if (uniques.empty() || uniques.back() != item) {
            uniques.push_back(item);
        }
    }

    return uniques;
}

inline bool Support(const std::vector<int64_t> &uniques, const std::vector<int64_t> &radixSet)
{
    for (int64_t factor : uniques) {
        if (std::find(radixSet.begin(), radixSet.end(), factor) == radixSet.end()) {
            return false;
        }
    }
    return true;
}

inline int ChooseRadix(aclfftType fftType, const std::vector<int64_t> &uniques)
{
    if (fftType == aclfftType::ACLFFT_C2C) {
        if (Support(uniques, RADIX_2)) {
            return K_RADIX_2;
        }
    }

    if (Support(uniques, RADIX_MIX)) {
        return K_RADIX_MIX;
    }

    return K_RADIX_ANY;
}

#endif
