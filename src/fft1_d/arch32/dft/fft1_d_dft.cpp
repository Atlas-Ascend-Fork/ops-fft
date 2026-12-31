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
 * \file fft1_d_dft.cpp
 * \brief
 */

#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "../../fft1_d.h"
#include "fft_short_c2c_scale.h"
#include "fft_common_core.h"
#include "fft_real_root.h"
#include "fft1_d_dft_tilingdata.h"
#include "fft1_d_dft_kernel.h"

// 宿主旋转矩阵仅依赖 n（与 isForward/batches 无关），构建开销 O((2n)^2)：
// n=1024 时约 16.7MB float 且逐元素含三角函数与取模，训练/推理固定 shape
// 批循环下每次 exec 调用全部重复构建（issue #616）。按 n 缓存命中后仅首次
// 构建；条目以 shared_ptr 存活，替换/清空时在途持有者（aclrtMemcpy 期间不
// 持缓存锁）仍安全读取
constexpr size_t DFT_HOST_MATRIX_CACHE_MAX_ENTRIES = 8;
static std::mutex g_dftHostMatrixCacheMutex;
static std::map<uint32_t, std::shared_ptr<const std::vector<float>>> g_dftHostMatrixCache;

static std::vector<float> BuildRotationMatrix(uint32_t nDoing)
{
    int64_t fftN = static_cast<int64_t>(nDoing);
    int64_t inSize = 2 * fftN;
    int64_t outSize = 2 * fftN;
    std::vector<float> rotationMatrixHost(outSize * inSize, INIT_VALUE);
    std::vector<float> cosTable(fftN);
    std::vector<float> sinTable(fftN);
    for (int64_t i = 0; i < fftN; i++) {
        RealFftRoot(i, fftN, 1.0, cosTable[i], sinTable[i]);
    }
    for (int64_t i = 0; i < fftN; i++) {
        for (int64_t j = 0; j < fftN; j++) {
            rotationMatrixHost[(2 * i) * (2 * fftN) + 2 * j] = cosTable[(i * j) % fftN];
            rotationMatrixHost[(2 * i) * (2 * fftN) + 2 * j + 1] = -sinTable[(i * j) % fftN];
            rotationMatrixHost[(2 * i + 1) * (2 * fftN) + 2 * j] = sinTable[(i * j) % fftN];
            rotationMatrixHost[(2 * i + 1) * (2 * fftN) + 2 * j + 1] = cosTable[(i * j) % fftN];
        }
    }
    return rotationMatrixHost;
}

static std::shared_ptr<const std::vector<float>> GetOrBuildRotationMatrix(uint32_t n)
{
    {
        std::lock_guard<std::mutex> lock(g_dftHostMatrixCacheMutex);
        auto it = g_dftHostMatrixCache.find(n);
        if (it != g_dftHostMatrixCache.end()) {
            return it->second;
        }
    }
    // 锁外构建（O((2n)^2) 数秒级最坏开销不阻塞并发调用），构建完成后再加锁登记
    std::shared_ptr<const std::vector<float>> matrix =
        std::make_shared<const std::vector<float>>(BuildRotationMatrix(n));
    std::lock_guard<std::mutex> lock(g_dftHostMatrixCacheMutex);
    // 条目数上界兜底：超限时清空重建；在途持有者经 shared_ptr 安全存活，
    // 交替多 shape 场景退化为逐次重建（与缓存前行为一致）
    if (g_dftHostMatrixCache.size() >= DFT_HOST_MATRIX_CACHE_MAX_ENTRIES) {
        g_dftHostMatrixCache.clear();
    }
    g_dftHostMatrixCache[n] = matrix;
    return matrix;
}

static aclError SetTilingData(
    Fft1DDFTTilingData& tiling, uint32_t fftN, int isInverse, uint32_t batches)
{
    // norm/coreNum 死形参删除（issue #276）：函数体仅使用 fftN/isInverse/batches，
    // norm 恒为 0 由入口校验保证、coreNum 与 tiling 布局无关联；返回类型同步为
    // aclError 口径（原 int 承载 ACL_SUCCESS）
    const int cubeDataCountPerLoopSmall = 128;

    tiling.batchSize = 1;
    tiling.m = batches;
    tiling.n = fftN * DFT_SIZE_MULTIPLIER;
    tiling.k = fftN * DFT_SIZE_MULTIPLIER;
    tiling.transA = 0;
    tiling.transB = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DDft: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    if (ascendcPlatform->GetSocVersion() == platform_ascendc::SocVersion::ASCEND910B) {
        if (static_cast<bool>(isInverse)) {
            tiling.transB = 1;
        }
    }
    tiling.m0 = cubeDataCountPerLoopSmall;
    tiling.n0 = cubeDataCountPerLoopSmall;
    tiling.k0 = cubeDataCountPerLoopSmall;
    // 原 tiling.k > thresholdK 大分块档位已删除：唯一调用方 aclfftFft1DDft 已限制
    // n <= 1024，故 tiling.k = n * 2 <= 2048，恒小于原 thresholdK=32768，分支静态不可达；
    // 日后放开 n 范围时需重新评估分块档位
    return ACL_SUCCESS;
}

// 入口主体按阶段拆分（参数校验 / 设备阶段），使各函数规模收敛在 CodeCheck
// 新增函数阈值内；ACL 调用顺序与错误返回口径与拆分前一致
static aclError RunFft1DDftDevice(float* x, float* y, void* stream, uint32_t coreNum, uint32_t n,
                                  uint32_t batches, int isForward, const std::vector<float>& matrix,
                                  uint32_t sysWorkspaceSize);

static aclError ValidateFft1DDftParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #76）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DDft: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #90）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftFft1DDft: norm=" << norm << " is not supported (only 0=BACKWARD in this version)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #167）：合法取值仅 1(正向)/0(反向)。本入口无校验时
    // isForward=2 经 1-isForward 得 -1，SetTilingData 内 static_cast<bool>(-1)
    // 恒为 true，本意正向的调用被静默按逆变换执行并返回成功
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft1DDft: isForward=" << isForward
                  << " invalid (expected 0 or 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 范围校验（issue #115）：n=0 会静默 no-op 返回成功误导调用方；超大 n 触发
    // (2n)^2 host 旋转矩阵分配，失败即 bad_alloc 穿透 extern "C" 终止进程。
    // 上限 1024 与 dispatch 路径的 DFT 内核支持域一致
    if (n == 0 || n > 1024) {
        std::cerr << "[ops-fft] aclfftFft1DDft: n=" << n << " out of range [1, 1024]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #188 补齐，PR #93 检视发现遗漏，对齐 rfft/irfft Dft
    // 口径）：batches=0 时 inputSize=0 触发 0 字节 aclrtMalloc 与空内核启动，
    // 返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftFft1DDft: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 上限门禁（issue #336，对齐 rfft1_d_dft #162/irfft1_d_dft #163/
    // fft1_d_n #119/fft2_d_dd #324 同族口径）：uint32_t batches 经 SetTilingData
    // 直赋 int32_t m，>INT32_MAX 时截断为负值下发设备，内核以负矩阵维启动行为未定义
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftFft1DDft: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static aclError AclfftFft1DDftInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    aclError ret = ValidateFft1DDftParams(x, y, n, norm, batches, isForward);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DDft: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAic();
    // 平台信息查询失败时 GetCoreNumAic 可能返回 0（同仓其余 13 处入口均已兜底），
    // 以 0 block 启动内核行为未定义，D2H 会把未写入的缓冲当结果返回（issue #112）
    if (coreNum == 0)
    {
        coreNum = 1;
    }
    auto matrix = GetOrBuildRotationMatrix(n);
    uint32_t sysWorkspaceSize = ascendcPlatform->GetLibApiWorkSpaceSize();

    return RunFft1DDftDevice(x, y, stream, coreNum, n, batches, isForward, *matrix, sysWorkspaceSize);
}

// 设备阶段：分配、H2D 拷贝、tiling 下发、内核启动、同步与 D2H 拷回；
// unique_ptr 守卫保证任一步失败时已分配的设备内存随栈展开释放
static aclError RunFft1DDftDevice(float* x, float* y, void* stream, uint32_t coreNum, uint32_t n,
                                  uint32_t batches, int isForward, const std::vector<float>& matrix,
                                  uint32_t sysWorkspaceSize)
{
    // 用 size_t 计算，避免 n*batches*8 在 uint32_t 域溢出回绕（大 batch 4GiB 场景，
    // 与 #74/#77 对 fft1_d_c2c.cpp 等的修复同款）（issue #87）
    const size_t inputSize = static_cast<size_t>(n) * batches * sizeof(float) * 2;
    const size_t matrixSize = matrix.size() * sizeof(float);
    const size_t outputSize = inputSize;

    void* dev_a = nullptr;
    void* dev_b = nullptr;
    void* dev_c = nullptr;
    void* workspace_ptr = nullptr;

    // Allocate device memory for inputs and output
    // 守卫与 malloc 交错（issue #120）：任一分配失败时前序已分配内存自动释放
    // 智能指针指定删除器，在unique_ptr析构时自动调用指定的函数释放资源
    // 设备侧旋转矩阵维持每次调用现分配与上传（issue #616，检视意见采纳）：
    // context 生命周期无可靠校验入口，aclrtDestroyContext/aclrtResetDevice 后
    // 地址复用会使命中常驻缓存返回已释放设备指针，故仅保留宿主侧按 n 缓存
    CHECK_ACL(aclrtMalloc(&dev_a, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_a_guard(dev_a);
    CHECK_ACL(aclrtMalloc(&dev_b, matrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_b_guard(dev_b);
    CHECK_ACL(aclrtMalloc(&dev_c, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_c_guard(dev_c);
    const size_t workspaceAllocSize =
        sysWorkspaceSize > 0 ? static_cast<size_t>(sysWorkspaceSize) : DFT_MIN_WORKSPACE_BYTES;
    CHECK_ACL(aclrtMalloc(&workspace_ptr, workspaceAllocSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_workspace_guard(workspace_ptr);

    // Copy inputs to device
    OpsFft::ShortC2CScale scale;
    const float* input = scale.Prepare(x, n, batches);
    CHECK_ACL(aclrtMemcpy(dev_a, inputSize, input, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_b, matrixSize, matrix.data(), matrixSize, ACL_MEMCPY_HOST_TO_DEVICE));

    Fft1DDFTTilingData tilingData = {};

    // set tiling data
    int isInverse = 1 - isForward; // 正向传播则不需要inverse
    aclError ret = SetTilingData(tilingData, n, isInverse, batches);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    // Call host-side launcher (must be implemented to actually launch kernel)

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    dft<<<coreNum, nullptr, stream>>>(
        (__gm__ float*)dev_a, (__gm__ float*)dev_b, (__gm__ float*)dev_c, (__gm__ uint8_t*)workspace_ptr, tilingData);
    CHECK_ACL(FftReadLaunchStatus());

    CHECK_ACL(FftSyncCopyOutput(stream, y, dev_c, outputSize, d_a_guard, d_b_guard, d_c_guard, d_workspace_guard));
    scale.Restore(y);
    return ACL_SUCCESS;
}

extern "C" aclError aclfftFft1DDft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward,
                                   void* stream)
{
    try {
        return AclfftFft1DDftInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftFft1DDft: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftFft1DDft: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftFft1DDft: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
