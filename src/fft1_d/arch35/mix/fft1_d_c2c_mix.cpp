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
 * \file fft1_d_c2c_mix.cpp
 * \brief Ascend950 C2C mixed-radix Stockham FFT host code (ported from fft_c2c_arch35_mix_multi_core).
 * Handles non-power-of-2 n (radix==mix, factors in {2,3,5,7,11,13,17,19}) routed by
 * fft1_d_exec_api.cpp (issue #410). dft/tw layout matches original exactly.
 */

#include <exception>
#include <new>

#include "../../fft1_d.h"
#include "fft_common_core.h"
// FftAllMixTilingData 统一取自公共定义（issue #254，原 arch35 本地副本已删除）
#include "fft_all_mix_tiling_data.h"
#include "fft1_d_c2c_mix_kernel.h"

static constexpr int64_t MIX_ALLOWED_RADICES[] = {2, 3, 5, 7, 11, 13, 17, 19};

// 返回类型统一 aclError 口径（issue #288，#277 同族整改口径）：原 int 成功
// 返回 0 与 ACL 错误码域混杂，成功值显式 ACL_SUCCESS，调用点同步调整
static aclError SetMixTilingData(
    FftAllMixTilingData& t, int64_t fftN, int32_t isInverse, uint32_t batches, std::vector<int32_t>& radixList)
{
    t.batchSize = static_cast<int64_t>(batches);
    t.fftN = fftN;
    t.isInverse = isInverse;
    t.outer = 1;
    t.scaleOut = 0;
    t.transpose = 0;
    t.isOddN = 0;
    for (int i = 0; i < 5; i++) {
        t.workspaceOffsets[i] = 0;
    }
    for (int i = 0; i < OpsFft::MAX_FFT_STAGES_TILING; i++) {
        t.radix_arr[i] = 0;
        t.M_arr[i] = 0;
        t.dft_offset_arr[i] = 0;
        t.tw_offset_arr[i] = 0;
    }

    radixList.clear();
    int64_t tempN = fftN;
    // tempN > 1 前置（issue #129）：n=0 直调时 0 % r == 0 恒成立且 0/r 仍为 0，
    // 原循环永不退出，调用线程宿主死循环挂死
    for (size_t i = 0; i < sizeof(MIX_ALLOWED_RADICES) / sizeof(MIX_ALLOWED_RADICES[0]); i++) {
        int64_t r = MIX_ALLOWED_RADICES[i];
        while (tempN > 1 && tempN % r == 0) {
            tempN /= r;
            radixList.push_back(static_cast<int32_t>(r));
        }
    }
    if (tempN != 1) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: unsupported factor remains: " << tempN << std::endl;
        // 质因子超出支持域属能力不支持，返回参数错误供 exec 层翻译为 NOT_IMPLEMENTED（issue #97）
        return ACL_ERROR_INVALID_PARAM;
    }
    if (radixList.empty()) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: empty radix list for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    t.radixListLen = static_cast<int32_t>(radixList.size());
    return ACL_SUCCESS;
}

// original-exact dft layout: per stage 2*r*r floats, [re,im] at (q*r+p)*2
static std::vector<float> GenerateMixDft(const std::vector<int32_t>& radixList, int32_t isInverse)
{
    double sign = (isInverse == 0) ? -1.0 : 1.0;
    size_t total = 0;
    for (auto r : radixList) {
        total += static_cast<size_t>(r) * r * 2;
    }
    std::vector<float> dft(total, 0.0f);
    size_t offset = 0;
    for (auto r : radixList) {
        for (int64_t q = 0; q < r; q++) {
            for (int64_t p = 0; p < r; p++) {
                double angle = sign * K_2PI * p * q / r;
                dft[(offset + q * r + p) * 2] = static_cast<float>(std::cos(angle));
                dft[(offset + q * r + p) * 2 + 1] = static_cast<float>(std::sin(angle));
            }
        }
        offset += static_cast<size_t>(r) * r;
    }
    return dft;
}

// original-exact twiddle layout: per stage 2*r*prev floats, [re,im] at (p*prev+j)*2
static std::vector<float> GenerateMixTwiddle(const std::vector<int32_t>& radixList, int32_t isInverse)
{
    double sign = (isInverse == 0) ? -1.0 : 1.0;
    size_t total = 0;
    int64_t prev = 1;
    int64_t len = 1;
    for (auto r : radixList) {
        len *= r;
        total += static_cast<size_t>(r) * prev * 2;
        prev = len;
    }
    std::vector<float> tw(total, 0.0f);
    size_t offset = 0;
    prev = 1;
    len = 1;
    for (auto r : radixList) {
        len *= r;
        for (int64_t p = 0; p < r; p++) {
            for (int64_t j = 0; j < prev; j++) {
                double angle = sign * K_2PI * p * j / len;
                tw[(offset + p * prev + j) * 2] = static_cast<float>(std::cos(angle));
                tw[(offset + p * prev + j) * 2 + 1] = static_cast<float>(std::sin(angle));
            }
        }
        offset += static_cast<size_t>(r) * prev;
        prev = len;
    }
    return tw;
}

static aclError ValidateFft1DC2CMixParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #52）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #90）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: norm=" << norm
                  << " is not supported (only 0=BACKWARD in this version)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #168）：合法取值仅 0(正向)/1(反向)。本入口无校验时
    // isForward=2 经 1-isForward 得 -1，GenerateMixDft/GenerateMixTwiddle 的
    // sign=(isInverse==0)?-1:+1 取到逆变换符号，tiling.isInverse 亦为 -1 下发，
    // 本意正向的调用被静默按逆向执行并返回成功
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: isForward=" << isForward
                  << " invalid (expected 0 or 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // fftSize 上界校验（issue #130，同 aclfftFft1DC2C）：文档约束 n 不超过 2^27
    if (n == 0 || n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: n=" << n << " out of supported range (0, 2^27]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #226，补齐 arch35 对 arch32 #188 同款守卫的遗漏）：
    // batches=0 时输入尺寸为 0，0 字节拷贝与空内核启动返回"成功"但输出缓冲未写入
    if (batches == 0 || batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: batches=" << batches
                  << " is out of supported range [1, INT32_MAX]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static aclError RunFft1DC2CMixDevice(
    const float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t batches,
    const FftAllMixTilingData& tilingData, const std::vector<float>& allDftMatrices,
    const std::vector<float>& allTwiddleFactors, const std::vector<int32_t>& radixListHost)
{
    // 用 size_t 计算，避免 n*batches 等中间结果在 uint32_t 域溢出截断（issue #74）
    const size_t inputSize = static_cast<size_t>(n) * batches * sizeof(float) * 2;
    const size_t outputSize = inputSize;
    // 上传尺寸 size_t 口径（issue #130 防御性修复，#74 同款）
    const size_t dftMatrixSize = allDftMatrices.size() * sizeof(float);
    const size_t twSize = allTwiddleFactors.size() * sizeof(float);
    const size_t radixListSize = radixListHost.size() * sizeof(int32_t);
    const size_t workspaceSize = 2 * static_cast<size_t>(batches) * n * sizeof(float) * 2;
    const uint32_t tilingSize = sizeof(FftAllMixTilingData);

    void* dev_input = nullptr;
    void* dev_output = nullptr;
    void* dev_dft_matrix = nullptr;
    void* dev_tw_matrix = nullptr;
    void* dev_radix_list = nullptr;
    void* dev_workspace = nullptr;
    void* dev_tiling = nullptr;

    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    CHECK_ACL(aclrtMalloc(&dev_dft_matrix, dftMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_dft_guard(dev_dft_matrix);
    CHECK_ACL(aclrtMalloc(&dev_tw_matrix, twSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tw_guard(dev_tw_matrix);
    CHECK_ACL(aclrtMalloc(&dev_radix_list, radixListSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_radix_guard(dev_radix_list);
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_ws_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, x, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(
        aclrtMemcpy(dev_dft_matrix, dftMatrixSize, allDftMatrices.data(), dftMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tw_matrix, twSize, allTwiddleFactors.data(), twSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(
        aclrtMemcpy(dev_radix_list, radixListSize, radixListHost.data(), radixListSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tiling, tilingSize, &tilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    fft_c2c_arch35_mix_multi_core<<<coreNum, nullptr, stream>>>(
        (__gm__ float*)dev_input, (__gm__ float*)dev_dft_matrix, (__gm__ float*)dev_tw_matrix,
        (__gm__ int32_t*)dev_radix_list, (__gm__ float*)dev_output, (__gm__ float*)dev_workspace,
        (__gm__ uint8_t*)dev_tiling);

    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(y, outputSize, dev_output, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));

    return ACL_SUCCESS;
}

static aclError AclfftFft1DC2CMixInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateFft1DC2CMixParams(x, y, n, norm, batches, isForward));
    // 平台管理器实例判空（issue #472，与 #468 同口径）：GetInstance() 在平台信息
    // 初始化失败时返回 nullptr，未判空即解引用取 AIV 核数导致进程崩溃；实例为空
    // 时返回内部错误码，coreNum == 0 的既有兜底保持不变
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int32_t isInverse = 1 - isForward;
    int64_t fftN = static_cast<int64_t>(n);

    // 值初始化（issue #289，#117 类残留点）：FftAllMixTilingData 无类内初始化器，
    // 栈上 tiling 整体 memcpy 上设备；SetMixTilingData 显式覆盖全部字段时未初始化
    // 字节恰好无暴露，但结构体新增字段漏填时未初始化宿主内存将随之下发，
    // 与同结构体其余用法（fft1_d_mix.cpp tilingData{} 等）口径一致
    FftAllMixTilingData tilingData{};
    std::vector<int32_t> radixListHost;
    if (SetMixTilingData(tilingData, fftN, isInverse, batches, radixListHost) != ACL_SUCCESS) {
        // 质因子不支持：按能力不支持返回参数错误，exec 层翻译为 NOT_IMPLEMENTED（issue #97）
        return ACL_ERROR_INVALID_PARAM;
    }

    std::vector<float> allDftMatrices = GenerateMixDft(radixListHost, isInverse);
    std::vector<float> allTwiddleFactors = GenerateMixTwiddle(radixListHost, isInverse);

    return RunFft1DC2CMixDevice(
        x, y, stream, coreNum, n, batches, tilingData, allDftMatrices, allTwiddleFactors, radixListHost);
}

extern "C" aclError aclfftFft1DC2CMix(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftFft1DC2CMixInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftFft1DC2CMix: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
