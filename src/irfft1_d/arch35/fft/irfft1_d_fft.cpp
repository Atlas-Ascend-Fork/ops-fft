/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <exception>
#include <limits>
#include <new>

#include "../irfft1_d.h"
#include "fft_common_core.h"
#include "irfft1_d_fft_tilingdata.h"
#include "irfft1_d_fft_kernel.h"

static int32_t FindRadixHost(int64_t n)
{
    if (n % 2 == 0)
        return 2;
    if (n % 3 == 0)
        return 3;
    if (n % 5 == 0)
        return 5;
    if (n % 7 == 0)
        return 7;
    return 0;
}

static std::vector<float> GeneratefftMatrixHost(int32_t radix, int32_t isInverse)
{
    int64_t rows = radix;
    int64_t cols = radix;
    std::vector<float> fft(2 * rows * cols, 0.0f);
    double sign = (isInverse == 0) ? -1.0 : 1.0;
    constexpr double K_2PI = 2.0 * K_PI;

    for (int64_t u = 0; u < rows; u++) {
        for (int64_t v = 0; v < cols; v++) {
            double angle = sign * K_2PI * u * v / (radix ? radix : 1);
            fft[(2 * u) * radix + v] = static_cast<float>(cos(angle));
            fft[(2 * u + 1) * radix + v] = static_cast<float>(sin(angle));
        }
    }

    return fft;
}

static std::vector<float> GenerateTwiddleFactorsHost(int32_t radix, int64_t M, int32_t isInverse)
{
    if (radix <= 0 || M <= 0) {
        return {};
    }
    int64_t totalElements = 2 * static_cast<int64_t>(radix) * M;
    std::vector<float> tw(totalElements, 0.0f);
    double sign = (isInverse == 0) ? -1.0 : 1.0;
    constexpr double K_2PI = 2.0 * K_PI;
    int64_t tempN = static_cast<int64_t>(radix) * M;

    for (int64_t u = 0; u < radix; u++) {
        for (int64_t n2 = 0; n2 < M; n2++) {
            double angle = sign * K_2PI * u * n2 / tempN;
            tw[(2 * u) * M + n2] = static_cast<float>(cos(angle));
            tw[(2 * u + 1) * M + n2] = static_cast<float>(sin(angle));
        }
    }

    return tw;
}

// n 上界与分解档位上限的耦合显式化（issue #682）：n ∈ (0, 2^27] 全 2 因子分解
// 最多 27 阶，MAX_FFT_STAGES_TILING 必须不小于该值，否则分解循环对合法 n 提前
// 截断且无任何报错；static_assert 使两常量被独立调整后关系反转在编译期即失败，
// 而非运行期静默错算
static_assert(MAX_FFT_STAGES_TILING >= 27, "MAX_FFT_STAGES_TILING too small for supported n range (issue #682)");

static aclError SetTilingData(
    Irfft1DfftTilingData& tiling, int64_t fftN, int32_t isInverse, uint32_t batches)
{
    // coreNum 死形参删除（issue #277）：函数体从不读取；返回类型统一为 aclError
    // 口径（原 int 成功返回 0 与 ACL 错误码域混杂，成功值显式 ACL_SUCCESS），
    // 与 fft1_d_c2c.cpp 同款
    tiling.batchSize = batches;
    tiling.fftN = fftN;
    tiling.isInverse = isInverse;

    int64_t tempN = fftN;
    int64_t fftOff = 0;
    int64_t twOff = 0;
    int32_t stageCount = 0;

    while (tempN > 1 && stageCount < MAX_FFT_STAGES_TILING) {
        int32_t radix = FindRadixHost(tempN);
        if (radix == 0) {
            std::cerr << "[ops-fft] aclfftIrfft1DFft: cannot factorize N=" << tempN << std::endl;
            // 质因子超出 {2,3,5,7} 支持域，返回参数错误供 exec 层翻译为 NOT_IMPLEMENTED（issue #97）
            return ACL_ERROR_INVALID_PARAM;
        }

        tiling.radix_arr[stageCount] = radix;
        tiling.M_arr[stageCount] = tempN / radix;
        tiling.fft_offset_arr[stageCount] = fftOff;
        tiling.tw_offset_arr[stageCount] = twOff;

        fftOff += 2 * radix * radix;
        twOff += 2 * radix * tiling.M_arr[stageCount];
        tempN = tiling.M_arr[stageCount];
        stageCount++;
    }

    tiling.radixListLen = stageCount;
    // 空分解拒绝（issue #337，对齐 aclfftFft1DC2CMix "empty radix list" 口径）：
    // n=1 时 while 零次迭代、radixListLen=0，空内核启动后回拷未写入的输出缓冲
    // 并按成功返回，调用方拿到未初始化数据且无任何错误指示
    if (tiling.radixListLen == 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: empty radix list for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 分解完整性校验（issue #682，与 #337 空分解校验并列）：while 以 stageCount <
    // MAX_FFT_STAGES_TILING 双条件退出，档位上限触顶提前退出时 radixListLen 只含
    // 前缀阶段，M_arr 链在末级截断，内核按不完整分解静默错算并按成功返回；
    // tempN != 1 将"分解到 1"的不变式显式化，正常路径（n ≤ 2^27 至多 27 阶 <
    // MAX_FFT_STAGES_TILING，tempN 恒收敛到 1）零行为变化
    if (tempN != 1) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: factorization truncated for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }

    int64_t singleBufferSize = static_cast<int64_t>(batches) * fftN * 2 * static_cast<int64_t>(sizeof(float));

    tiling.workspaceOffsets[0] = 0;
    tiling.workspaceOffsets[1] = singleBufferSize;
    tiling.workspaceOffsets[2] = 0;
    tiling.workspaceOffsets[3] = 0;
    tiling.workspaceOffsets[4] = 0;

    return ACL_SUCCESS;
}

static aclError ValidateIrfft1DFftParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #91）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: norm=" << norm
                  << " is not supported (only 0=BACKWARD in this version)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 契约统一（issue #240，对齐 arch32 dft 族 #169 口径）：C2R 语义上
    // 恒为逆变换，仅接受 0；原 0/1 域校验放行了语义非法的 1
    if (isForward != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: isForward=" << isForward
                  << " invalid (C2R is always inverse; expected 0)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 域校验（issue #140）：与 #130 修复的 aclfftFft1DC2C 口径一致，n ∈ (0, 2^27]。
    // 上界控制 O(n) 宿主 twiddle 分配规模；分配失败的异常穿透防护由入口 try/catch 兜底
    if (n == 0 || n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: n=" << n << " out of range (0, " << (1u << 27) << "]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #226，补齐 arch35 对 arch32 #188 同款守卫的遗漏）：
    // batches=0 时输入尺寸为 0，0 字节拷贝与空内核启动返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 上界拒绝（issue #655，对齐 fft1_d_c2c.cpp #324 同族口径）：超界
    // batches 会走完宿主构表与超量 aclrtMalloc 失败路径才失败，先拒绝快返；
    // 与同族 batches > INT32_MAX 显式拒绝拓扑对齐，防后续 tiling 字段改动引入真截断
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static void BuildIrfft1DFftHostTables(const Irfft1DfftTilingData& tilingData, int32_t isInverse,
                                      std::vector<float>& allfftMatrices,
                                      std::vector<float>& allTwiddleFactors)
{
    for (int32_t s = 0; s < tilingData.radixListLen; s++) {
        int32_t radix = tilingData.radix_arr[s];
        int64_t M = tilingData.M_arr[s];

        auto fftMat = GeneratefftMatrixHost(radix, isInverse);
        auto twMat = GenerateTwiddleFactorsHost(radix, M, isInverse);

        allfftMatrices.insert(allfftMatrices.end(), fftMat.begin(), fftMat.end());
        allTwiddleFactors.insert(allTwiddleFactors.end(), twMat.begin(), twMat.end());
    }
}

static aclError CopyIrfft1DFftTablesToDevice(
    void* dev_input, void* dev_fft_matrix, void* dev_tw_matrix, void* dev_tiling, const float* x,
    size_t inputSize, size_t fftMatrixSize, size_t twSize, const std::vector<float>& allfftMatrices,
    const std::vector<float>& allTwiddleFactors, const Irfft1DfftTilingData& tilingData)
{
    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, x, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(
        aclrtMemcpy(dev_fft_matrix, fftMatrixSize, allfftMatrices.data(), fftMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tw_matrix, twSize, allTwiddleFactors.data(), twSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(
        dev_tiling, sizeof(Irfft1DfftTilingData), &tilingData, sizeof(Irfft1DfftTilingData), ACL_MEMCPY_HOST_TO_DEVICE));
    return ACL_SUCCESS;
}

static aclError RunIrfft1DFftDevice(
    const float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t batches,
    const Irfft1DfftTilingData& tilingData, const std::vector<float>& allfftMatrices,
    const std::vector<float>& allTwiddleFactors)
{
    const size_t inputSize = static_cast<size_t>(batches) * (n / 2 + 1) * sizeof(float) * 2;
    const size_t outputSize = static_cast<size_t>(batches) * n * sizeof(float);
    const size_t fftMatrixSize = allfftMatrices.size() * sizeof(float);
    const size_t twSize = allTwiddleFactors.size() * sizeof(float);
    const size_t workspaceSize = 2 * static_cast<size_t>(batches) * n * sizeof(float) * 2;

    void* dev_input = nullptr;
    void* dev_output = nullptr;
    void* dev_fft_matrix = nullptr;
    void* dev_tw_matrix = nullptr;
    void* dev_workspace = nullptr;
    void* dev_tiling = nullptr;

    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    CHECK_ACL(aclrtMalloc(&dev_fft_matrix, fftMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_fft_guard(dev_fft_matrix);
    CHECK_ACL(aclrtMalloc(&dev_tw_matrix, twSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tw_guard(dev_tw_matrix);
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_ws_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, sizeof(Irfft1DfftTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    CHECK_ACL(CopyIrfft1DFftTablesToDevice(
        dev_input, dev_fft_matrix, dev_tw_matrix, dev_tiling, x, inputSize, fftMatrixSize, twSize,
        allfftMatrices, allTwiddleFactors, tilingData));

    fft_c2r_multi_core<<<coreNum, nullptr, stream>>>(
        (__gm__ float*)dev_input, (__gm__ float*)dev_fft_matrix, (__gm__ float*)dev_tw_matrix,
        nullptr,  // radix_list：内核不消费（issue #149），传 nullptr 占位
        (__gm__ float*)dev_output, (__gm__ float*)dev_workspace, (__gm__ uint8_t*)dev_tiling);

    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(y, outputSize, dev_output, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
    return ACL_SUCCESS;
}

static aclError AclfftIrfft1DFftInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateIrfft1DFftParams(x, y, n, norm, batches, isForward));

    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #497，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int32_t isInverse = 1 - isForward;
    Irfft1DfftTilingData tilingData = {};
    if (SetTilingData(tilingData, static_cast<int64_t>(n), isInverse, batches) != ACL_SUCCESS) {
        // 质因子不支持：按能力不支持返回参数错误，exec 层翻译为 NOT_IMPLEMENTED（issue #97）
        return ACL_ERROR_INVALID_PARAM;
    }

    std::vector<float> allfftMatrices;
    std::vector<float> allTwiddleFactors;
    BuildIrfft1DFftHostTables(tilingData, isInverse, allfftMatrices, allTwiddleFactors);

    return RunIrfft1DFftDevice(
        x, y, stream, coreNum, n, batches, tilingData, allfftMatrices, allTwiddleFactors);
}

// 宿主异常边界（对齐 rfft1_d_fft.cpp issue #522）：O(n) 宿主表分配失败会抛
// std::bad_alloc，若穿透 extern "C" 边界将触发 std::terminate；由 C ABI 包装统一
// 捕获翻译为 ACL_ERROR_INTERNAL_ERROR
extern "C" aclError aclfftIrfft1DFft(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftIrfft1DFftInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftIrfft1DFft: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
