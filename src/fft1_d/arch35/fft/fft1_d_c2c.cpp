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
 * \file fft1_d_c2c.cpp
 * \brief Ascend950 C2C Stockham radix-2 FFT host code
 * Handles power-of-2 n (n > 1) routed by fft1_d_exec_api.cpp (issue #410);
 * mixed-radix n (non-power-of-2) is handled by fft1_d_c2c_mix.cpp
 */

#include <exception>
#include <limits>
#include <new>

#include "../../fft1_d.h"
#include "fft_common_core.h"
#include "fft1_d_c2c_tilingdata.h"
#include "fft1_d_c2c_kernel.h"

static int32_t FindRadix(int64_t n)
{
    if (n % 2 == 0)
        return 2;
    if (n % 3 == 0)
        return 3;
    if (n % 5 == 0)
        return 5;
    if (n % 7 == 0)
        return 7;
    if (n % 11 == 0)
        return 11;
    if (n % 13 == 0)
        return 13;
    if (n % 17 == 0)
        return 17;
    if (n % 19 == 0)
        return 19;
    return 0;
}

static std::vector<float> GenerateDftMatrix(int32_t radix, int32_t isInverse)
{
    int64_t rows = radix;
    int64_t cols = radix;
    std::vector<float> dft(2 * rows * cols, 0.0f);
    double sign = (isInverse == 0) ? -1.0 : 1.0;
    constexpr double K_2PI = 2.0 * K_PI;

    for (int64_t u = 0; u < rows; u++) {
        for (int64_t v = 0; v < cols; v++) {
            // radix 由 SetTilingData 的 InitRadixList 校验保证非 0（issue #579），
            // 但保留 radix ? radix : 1 兜底以通过 codecheck 除零静态检查（同族文件同口径）
            double angle = sign * K_2PI * u * v / (radix ? radix : 1);
            dft[(2 * u) * radix + v] = static_cast<float>(cos(angle));
            dft[(2 * u + 1) * radix + v] = static_cast<float>(sin(angle));
        }
    }

    return dft;
}

static std::vector<float> GenerateTwiddleFactors(int32_t radix, int64_t M, int32_t isInverse)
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
    Fft1DC2CTilingData& tiling, int64_t fftN, int32_t isInverse, uint32_t batches)
{
    // coreNum 死形参删除（issue #277）：函数体从不读取；返回类型统一为 aclError
    // 口径（原 int 成功返回 0 与 ACL 错误码域混杂，成功值显式 ACL_SUCCESS）
    tiling.batchSize = batches;
    tiling.fftN = fftN;
    tiling.isInverse = isInverse;

    int64_t tempN = fftN;
    int64_t dftOff = 0;
    int64_t twOff = 0;
    int32_t stageCount = 0;

    while (tempN > 1 && stageCount < MAX_FFT_STAGES_TILING) {
        int32_t radix = FindRadix(tempN);
        if (radix == 0) {
            std::cerr << "[ops-fft] aclfftFft1DC2C: cannot factorize N=" << tempN << std::endl;
            // 质因子超出 2..19 支持域属能力不支持，返回参数错误供 exec 层翻译为
            // NOT_IMPLEMENTED（issue #97/#132，与 aclfftFft1DC2CMix 口径一致）
            return ACL_ERROR_INVALID_PARAM;
        }

        tiling.radix_arr[stageCount] = radix;
        tiling.M_arr[stageCount] = tempN / radix;
        tiling.dft_offset_arr[stageCount] = dftOff;
        tiling.tw_offset_arr[stageCount] = twOff;

        dftOff += 2 * radix * radix;
        twOff += 2 * radix * tiling.M_arr[stageCount];
        tempN = tiling.M_arr[stageCount];
        stageCount++;
    }

    tiling.radixListLen = stageCount;
    // 空分解拒绝（issue #337，对齐 aclfftFft1DC2CMix "empty radix list" 口径）：
    // n=1 时 while 零次迭代、radixListLen=0，随后矩阵/rotor 生成循环零次迭代、
    // dft/tw 以 0 字节分配启动空内核，同步回拷未写入的输出缓冲并按成功返回，
    // 调用方拿到未初始化数据且无任何错误指示
    if (tiling.radixListLen == 0) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: empty radix list for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 分解完整性校验（issue #682，与 #337 空分解校验并列）：while 以 stageCount <
    // MAX_FFT_STAGES_TILING 双条件退出，档位上限触顶提前退出时 radixListLen 只含
    // 前缀阶段，M_arr 链在末级截断，内核按不完整分解静默错算并按成功返回；
    // tempN != 1 将"分解到 1"的不变式显式化，正常路径（n ≤ 2^27 至多 27 阶 <
    // MAX_FFT_STAGES_TILING，tempN 恒收敛到 1）零行为变化
    if (tempN != 1) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: factorization truncated for N=" << fftN << std::endl;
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

static aclError ValidateFft1DC2CParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #81）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #90）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: norm=" << norm << " is not supported (only 0=BACKWARD in this version)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #147 附注；issue #160 修复嵌套错误）：合法取值仅
    // 0(正向)/1(反向)，防止垃圾值翻转方向语义。必须位于 n 范围校验之前的函数
    // 顶层——原实现被错误嵌套进 n 检查分支内，合法 n 下校验永不生效
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: isForward=" << isForward
                  << " invalid (expected 0 or 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // fftSize 上界校验（issue #130）：文档约束 n 不超过 2^27；超界时 twiddle 等
    // 宿主分配达 4n 字节量级（n=2^28 约 4GB），失败即 bad_alloc 穿透 extern "C"，
    // 且 uint32 上传尺寸回绕为 0 产生静默错误结果
    if (n == 0 || n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: n=" << n << " out of supported range (0, 2^27]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #226，补齐 arch35 对 arch32 #188 同款守卫的遗漏）：
    // batches=0 时输入尺寸为 0，0 字节拷贝与空内核启动返回"成功"但输出缓冲未写入；
    // batches > INT32_MAX 同步拒绝（issue #578，对齐 c2c_mix 同族口径）：
    // API 签名为 uint32_t，超 INT32_MAX 后在下游 int32/int64 混算处符号语义不一致
    if (batches == 0 || batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: batches=" << batches
                  << " is out of supported range [1, INT32_MAX]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static void BuildFft1DC2CHostTables(
    const Fft1DC2CTilingData& tilingData, int32_t isInverse,
    std::vector<float>& allDftMatrices, std::vector<float>& allTwiddleFactors)
{
    for (int32_t s = 0; s < tilingData.radixListLen; s++) {
        int32_t radix = tilingData.radix_arr[s];
        int64_t M = tilingData.M_arr[s];
        auto dftMat = GenerateDftMatrix(radix, isInverse);
        auto twMat = GenerateTwiddleFactors(radix, M, isInverse);
        allDftMatrices.insert(allDftMatrices.end(), dftMat.begin(), dftMat.end());
        allTwiddleFactors.insert(allTwiddleFactors.end(), twMat.begin(), twMat.end());
    }
}

static aclError RunFft1DC2CDevice(
    float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t batches,
    const Fft1DC2CTilingData& tilingData,
    const std::vector<float>& allDftMatrices, const std::vector<float>& allTwiddleFactors)
{
    // 用 size_t 计算，避免 n*batches 等中间结果在 uint32_t 域溢出截断（issue #74）
    const size_t inputSize = static_cast<size_t>(n) * batches * sizeof(float) * 2;
    const size_t outputSize = inputSize;
    // 上传尺寸 size_t 口径（issue #130 防御性修复，#74 同款）：n=2^27 时
    // twSize 达 2^30，uint32 虽未回绕但放宽上限即回绕为 0
    const size_t dftMatrixSize = allDftMatrices.size() * sizeof(float);
    const size_t twSize = allTwiddleFactors.size() * sizeof(float);
    const size_t workspaceSize = 2 * static_cast<size_t>(batches) * n * sizeof(float) * 2;
    const size_t tilingSize = sizeof(Fft1DC2CTilingData);

    void* dev_input = nullptr;
    void* dev_output = nullptr;
    void* dev_dft_matrix = nullptr;
    void* dev_tw_matrix = nullptr;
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
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_ws_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, x, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(
        aclrtMemcpy(dev_dft_matrix, dftMatrixSize, allDftMatrices.data(), dftMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tw_matrix, twSize, allTwiddleFactors.data(), twSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tiling, tilingSize, &tilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // radix_list 死代码移除（issue #149）：内核仅从 tiling_buf 读取 radix 信息
    // （radixListLen_ / radix_arr 均在 tiling 内），radix_list 参数从未被解引用，
    // 不再分配/构表/H2D 拷贝，传 nullptr 占位保持 kernel 参数签名不变
    fft_c2c_arch35_multi_core<<<coreNum, nullptr, stream>>>(
        (__gm__ float*)dev_input, (__gm__ float*)dev_dft_matrix, (__gm__ float*)dev_tw_matrix,
        nullptr,  // radix_list：内核不消费（issue #149），传 nullptr 占位
        (__gm__ float*)dev_output, (__gm__ float*)dev_workspace, (__gm__ uint8_t*)dev_tiling);

    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(y, outputSize, dev_output, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
    return ACL_SUCCESS;
}

static aclError AclfftFft1DC2CInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateFft1DC2CParams(x, y, n, norm, batches, isForward));
    // 平台管理器实例判空（issue #471，与 #468 同口径）：GetInstance() 在平台信息
    // 初始化失败时返回 nullptr，未判空即解引用取 AIV 核数导致进程崩溃；实例为空
    // 时返回内部错误码，coreNum == 0 的既有兜底保持不变
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int32_t isInverse = 1 - isForward;
    int64_t fftN = static_cast<int64_t>(n);

    Fft1DC2CTilingData tilingData = {};
    if (SetTilingData(tilingData, fftN, isInverse, batches) != ACL_SUCCESS) {
        // 透传 SetTilingData 的 ACL_ERROR_INVALID_PARAM（issue #132），不再返回魔法值 1
        return ACL_ERROR_INVALID_PARAM;
    }

    std::vector<float> allDftMatrices;
    std::vector<float> allTwiddleFactors;
    BuildFft1DC2CHostTables(tilingData, isInverse, allDftMatrices, allTwiddleFactors);

    return RunFft1DC2CDevice(
        x, y, stream, coreNum, n, batches, tilingData, allDftMatrices, allTwiddleFactors);
}

extern "C" aclError aclfftFft1DC2C(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftFft1DC2CInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftFft1DC2C: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
