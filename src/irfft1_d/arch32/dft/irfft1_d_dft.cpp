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
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>

#include "../irfft1_d.h"
#include "fft_common_core.h"
#include "irfft1_d_dft_tilingdata.h"
#include "irfft1_d_dft_kernel.h"

static constexpr int MUL_DIV_TWO = 2;
static constexpr int CUBE_DATA_COUNT_PER_LOOP_SMALL = 128;

// 宿主 DFT 矩阵仅依赖 fftN（isForward 恒 0 由入口校验保证（issue #169），矩阵
// 实际仅依赖 fftN），构建逐元素含三角函数且每次调用整块 H2D 上行：n=1024 时约
// 8MB float，固定 shape 批循环下每次 exec 全额重复（issue #701，对照
// fft1_d_dft.cpp #616 已落地的同款缓存）。按 fftN 缓存命中后仅首次构建；条目
// 上限与在途持有者安全语义照抄现实现
constexpr size_t C2R_DFT_HOST_MATRIX_CACHE_MAX_ENTRIES = 8;
static std::mutex g_c2rDftHostMatrixCacheMutex;
static std::map<uint64_t, std::shared_ptr<const std::vector<float>>> g_c2rDftHostMatrixCache;

static std::vector<float> GenerateDftMatrixC2R(int64_t fftN, bool isForward)
{
    // G.EXP.22-CPP：除数/模数不得为 0；n==0 已被入口显式拒绝（issue #432，对齐 !231 fft2_d 口径）
    if (fftN == 0) {
        return {};
    }
    int64_t outSize = fftN;
    int64_t inSize = (fftN / 2 + 1) * 2;
    std::vector<float> dftMatrix(inSize * outSize, 0.0f);

    std::vector<float> cosTable(fftN);
    std::vector<float> sinTable(fftN);
    for (int64_t i = 0; i < fftN; i++) {
        cosTable[i] = static_cast<float>(cos(K_2PI * i / fftN));
        sinTable[i] = static_cast<float>(sin(K_2PI * i / fftN));
    }

    for (int64_t i = 0; i < fftN; i++) {
        for (int64_t j = 0; j < fftN; j++) {
            if (i < (fftN / 2 + 1)) {
                dftMatrix[(2 * i) * outSize + j] = cosTable[(i * j) % fftN];
                dftMatrix[(2 * i + 1) * outSize + j] =
                    (isForward ? 1.0f : -1.0f) * sinTable[(i * j) % fftN];
            } else {
                dftMatrix[(2 * (fftN - i)) * outSize + j] += cosTable[(i * j) % fftN];
                dftMatrix[(2 * (fftN - i) + 1) * outSize + j] +=
                    (isForward ? -1.0f : 1.0f) * sinTable[(i * j) % fftN];
            }
        }
    }

    return dftMatrix;
}

// 入口主体按阶段拆分（参数校验 / 设备阶段），使各函数规模收敛在 CodeCheck
// 新增函数阈值内；ACL 调用顺序与错误返回口径与拆分前一致
static aclError RunIrfft1DDftDevice(float* x, float* y, void* stream, uint32_t coreNum, uint32_t n,
                                    uint32_t batches, int64_t fftN, const std::vector<float>& dftMatrix,
                                    const Irfft1DDftTilingData& tilingData, uint32_t sysWorkspaceSize);

static aclError ValidateIrfft1DDftParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #91）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: norm=" << norm
                  << " is not supported (only 0=BACKWARD in this version)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #169）：C2R 语义上恒为逆变换，仅接受 0。直连传非 0
    // 时 GenerateDftMatrixC2R(fftN, isForward != 0) 会以正向符号生成 DFT 矩阵，
    // 静默产出错误结果并返回成功
    if (isForward != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: isForward=" << isForward
                  << " invalid (C2R is always inverse; expected 0)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 上界防护（issue #163，对齐 fft1_d_n.cpp #119 口径）：uint32_t 的
    // batches 直接赋给 int32_t 时 >INT32_MAX 会截断为负值写入 tilingData.m，
    // 内核循环推导为负、循环体不执行，D2H 拷回未初始化输出仍返回成功
    // batches==0 拒绝（issue #188，与 n==0 同口径）：batches=0 时 outputSize=0
    // 触发 0 字节 aclrtMalloc 与空内核启动，返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 范围校验（issue #131，与 #115 对 aclfftFft1DDft 口径一致）：文档约束
    // 1<=n<=1024；超界时 n^2 量级宿主 DFT 矩阵分配失败即 bad_alloc 穿透 C 边界
    if (n == 0 || n > 1024) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: n=" << n << " out of range [1, 1024]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static aclError AclfftIrfft1DDftInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    aclError ret = ValidateIrfft1DDftParams(x, y, n, norm, batches, isForward);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int64_t fftN = static_cast<int64_t>(n);

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Irfft1DDftTilingData tilingData{};
    tilingData.batchSize = 1;
    tilingData.m = batches;
    tilingData.n = fftN;
    tilingData.k = (fftN / 2 + 1) * MUL_DIV_TWO;
    tilingData.transA = 0;
    tilingData.transB = 0;
    tilingData.m0 = CUBE_DATA_COUNT_PER_LOOP_SMALL;
    tilingData.n0 = CUBE_DATA_COUNT_PER_LOOP_SMALL;
    tilingData.k0 = CUBE_DATA_COUNT_PER_LOOP_SMALL;
    // 原 K > THRESHOLD_K 大分块档位已删除（issue #532）：入口 n ≤ 1024 时
    // K=(n/2+1)*2 ≤ 1026，恒小于原 THRESHOLD_K=32768，分支静态不可达；
    // 日后放开 n 范围时需重新评估分块档位，而非直接恢复该档位

    // isForward 恒为 0 已由入口校验（issue #169）保证，矩阵内容仅依赖 fftN，
    // 故缓存键只取 fftN，构建方向固定为逆变换
    auto dftMatrix = GetOrBuildHostMatrixCached(g_c2rDftHostMatrixCacheMutex, g_c2rDftHostMatrixCache,
        C2R_DFT_HOST_MATRIX_CACHE_MAX_ENTRIES, static_cast<uint64_t>(fftN),
        [fftN]() { return GenerateDftMatrixC2R(fftN, false); });
    uint32_t sysWorkspaceSize = ascendcPlatform->GetLibApiWorkSpaceSize();

    return RunIrfft1DDftDevice(x, y, stream, coreNum, n, batches, fftN, *dftMatrix, tilingData, sysWorkspaceSize);
}

// 设备阶段：分配、H2D 拷贝、tiling 下发、内核启动、同步与 D2H 拷回；
// unique_ptr 守卫保证任一步失败时已分配的设备内存随栈展开释放
static aclError RunIrfft1DDftDevice(float* x, float* y, void* stream, uint32_t coreNum, uint32_t n,
                                    uint32_t batches, int64_t fftN, const std::vector<float>& dftMatrix,
                                    const Irfft1DDftTilingData& tilingData, uint32_t sysWorkspaceSize)
{
    // 用 size_t 计算，避免 batches*(fftN/2+1) 等中间结果在 uint32_t 域溢出截断（issue #77）
    size_t inputSize = static_cast<size_t>(batches) * (fftN / 2 + 1) * sizeof(float) * 2;
    // size_t 口径（issue #131）：uint32 在矩阵字节数达 2^32 时回绕为 0，
    // 造成 0 字节上传与静默错误结果（与 rfft1_d_dft.cpp:83 口径统一）
    size_t dftMatrixSize = dftMatrix.size() * sizeof(float);
    size_t outputSize = static_cast<size_t>(batches) * fftN * sizeof(float);
    uint32_t tilingSize = sizeof(Irfft1DDftTilingData);

    void* dev_input = nullptr;
    void* dev_dft = nullptr;
    void* dev_output = nullptr;
    void* dev_workspace = nullptr;
    void* dev_tiling = nullptr;

    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_dft, dftMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_dft_guard(dev_dft);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    const size_t workspaceAllocSize =
        sysWorkspaceSize > 0 ? static_cast<size_t>(sysWorkspaceSize) : DFT_MIN_WORKSPACE_BYTES;
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceAllocSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_ws_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, x, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_dft, dftMatrixSize, dftMatrix.data(), dftMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tiling, tilingSize, &tilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Irfft1DDftKernel::dft_c2r<<<coreNum, nullptr, stream>>>(
        (__gm__ float*)dev_input, (__gm__ float*)dev_dft, (__gm__ float*)dev_output, (__gm__ uint8_t*)dev_workspace,
        (__gm__ uint8_t*)dev_tiling);
    CHECK_ACL(FftReadLaunchStatus());

    return FftSyncCopyOutput(stream, y, dev_output, outputSize);
}

extern "C" aclError aclfftIrfft1DDft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward,
                                     void* stream)
{
    try {
        return AclfftIrfft1DDftInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftIrfft1DDft: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
