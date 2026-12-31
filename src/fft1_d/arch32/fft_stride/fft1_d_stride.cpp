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
 * \file fft1_d_stride.cpp
 * \brief strided radix-2 FFT host implementation (power of 2 in [2^8, 2^18], configurable row stride)
 */

#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <new>

#include "../../fft1_d.h"
#include "fft_common_core.h"
#include "fft_tiny_input.h"
#include "fft_entry_guard.h"
#include "fft1_d_stride_tilingdata.h"
#include "fft1_d_stride_kernel.h"

static uint32_t ComputeS0(uint32_t fftN, uint32_t strideSize)
{
    uint32_t s0 = 128;
    if (fftN == 32768 && strideSize >= 4096) {
        s0 = 256;
    } else if (fftN == 16384 && strideSize >= 8192) {
        s0 = 512;
    } else if (fftN >= 2048 && fftN <= 8192) {
        if (strideSize >= 512) {
            s0 = 512;
        } else if (strideSize >= 256) {
            s0 = 256;
        }
    } else {
        if (strideSize >= 1024) {
            s0 = 1024;
        } else if (strideSize >= 512) {
            s0 = 512;
        } else if (strideSize >= 256) {
            s0 = 256;
        }
    }
    return s0;
}

static aclError ValidateFft1DStrideParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t stride, uint32_t batches, int isForward)
{
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #76）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DStride: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默按
    // BACKWARD 计算（issue #224，对齐 dft/fft_n 路径口径，消除 norm 行为随档位分裂）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftFft1DStride: norm=" << norm
                  << " is not supported (only 0=BACKWARD in this version)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #229，对齐 dft/arch35 口径）：合法取值仅 1(正向)/0(反向)。
    // 本入口无校验时任意非 0 值经 isForward 真值判定静默按正向执行，方向语义与
    // 文档 0/1 两值契约不符
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft1DStride: isForward=" << isForward
                  << " invalid (expected 0 or 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 内核仅处理单个 n*stride 矩阵、host 缓冲也按单矩阵分配：batches>=2 时其余矩阵
    // 被静默跳过却返回成功，显式拒绝而非静默算错（issue #86）。
    // batches==0 同样拒绝（issue #188 补齐，PR #93 检视发现 #86 的 batches>1 检查
    // 未覆盖 0 值）：0 batch 时 kernel 不写入任何数据却返回成功
    if (batches != 1) {
        std::cerr << "[ops-fft] aclfftFft1DStride: batches=" << batches
                  << " is not supported (only single matrix batches=1 in this version)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // stride==0 拒绝（issue #238，对齐 #188 batches==0 同口径）：stride=0 时
    // inputSize=0 触发 0 字节 aclrtMalloc（ACL 语义要求 size>0）与内核空跑，
    // 返回"成功"但输出缓冲未写入
    if (stride == 0) {
        std::cerr << "[ops-fft] aclfftFft1DStride: stride=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // stride 32B 对齐校验（issue #297）：内核搬运辅助函数按每行间隔 32B block 对齐
    // 假定计算搬运块数（fft1_d_stride_kernel.h LoadDataFromGmToUbDev 对
    // srcDValue/BLOCK_SIZE 整除截断），非 4 元素倍数的 stride 使第 r 行基址
    // r*stride*2 个 float 脱离 32B 对齐，DataCopy 步进量化后静默算错或 MTE 行为
    // 未定义；入口显式拒绝，对齐 stride 的正常路径零改动
    if (stride % 8 != 0) {
        std::cerr << "[ops-fft] aclfftFft1DStride: stride=" << stride
                  << " is not 32B-aligned for real/imag plane copies (must be a multiple of 8 elements)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n*stride 乘积上界守卫（issue #234）：VERTICAL 布局按 n×stride 单矩阵组织，
    // kernel 侧 GM 元素偏移约为 n*stride*2 个 float，历史按 int32 计算，
    // n*stride > 2^30 时偏移回绕致越界读写；超界组合显式拒绝（!107 随 #234 合入），
    // n*stride ≤ 2^30 的存量形状行为不变
    if (static_cast<uint64_t>(n) * stride > (1ULL << 30)) {
        std::cerr << "[ops-fft] aclfftFft1DStride: n*stride=" << static_cast<uint64_t>(n) * stride
                  << " exceeds limit 2^30 (int32 GM offset range)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static bool InitFft1DStrideRadix(uint32_t n, std::vector<uint32_t>& radixVec)
{
    struct StrideRadixConfig {
        uint32_t n;
        uint32_t count;
        uint32_t radices[FFT1_D_STRIDE_MAX_ITERATION];
    };
    static constexpr StrideRadixConfig kConfigs[] = {
        {256, 2, {16, 16, 0}},
        {512, 2, {16, 32, 0}},
        {1024, 2, {16, 64, 0}},
        {2048, 2, {32, 64, 0}},
        {4096, 2, {64, 64, 0}},
        {8192, 3, {16, 16, 32}},
        {16384, 3, {16, 32, 32}},
        {32768, 3, {32, 32, 32}},
        {65536, 3, {32, 32, 64}},
        {131072, 3, {32, 64, 64}},
        {262144, 3, {64, 64, 64}},
    };
    for (const auto& cfg : kConfigs) {
        if (cfg.n == n) {
            radixVec.assign(cfg.radices, cfg.radices + cfg.count);
            return true;
        }
    }
    return false;
}

static std::vector<float> BuildFft1DStrideSMatrix(const std::vector<uint32_t>& radixVec, int isForward)
{
    uint32_t totalSMatrixSize = 0;
    uint32_t pre = 1;
    for (auto radix : radixVec) {
        totalSMatrixSize += pre * radix * radix * 4;
        pre *= radix;
    }

    std::vector<float> sMatrixHost(totalSMatrixSize, 0.0f);
    uint32_t offset = 0;
    pre = 1;

    for (size_t it = 0; it < radixVec.size(); it++) {
        uint32_t radix = radixVec[it];
        for (uint32_t i = 0; i < pre; i++) {
            for (uint32_t m = 0; m < radix * radix; m++) {
                uint32_t j = m / radix;
                uint32_t k = m % radix;
                // #1019：相位走 RealFftRoot 精确口径（对齐 #964 mix 宿主表收敛），
                // index=(i + j*pre)*k 上界 n*radix ≤ 2^24 远小于 int64 域，半周期/
                // 四分周期相位精确落位 ±1/0。原 sin_val = sin(angle)（angle 为负）
                // 与 sign=-1 的 imag 输出同值（imag=sin(-θ)），(cos_val, sin_val)
                // 即 RealFftRoot 的 (real, imag) 输出，isForward 方向翻转分支保留
                float cos_val;
                float sin_val;
                RealFftRoot(static_cast<int64_t>(i + j * pre) * static_cast<int64_t>(k),
                            static_cast<int64_t>(pre) * radix, -1.0, cos_val, sin_val);
                size_t base = static_cast<size_t>(offset) +
                              static_cast<size_t>(i) * 4ULL * static_cast<size_t>(radix) * static_cast<size_t>(radix);
                size_t idx = base + static_cast<size_t>(2 * j) * 2ULL * static_cast<size_t>(radix) + k;
                sMatrixHost[idx] = cos_val;
                sMatrixHost[idx + radix] = sin_val * (isForward ? (-1.0) : (1.0));
                idx = base + static_cast<size_t>(2 * j + 1) * 2ULL * static_cast<size_t>(radix) + k;
                sMatrixHost[idx] = sin_val * (isForward ? (1.0) : (-1.0));
                sMatrixHost[idx + radix] = cos_val;
            }
        }
        offset += pre * radix * radix * 4;
        pre *= radix;
    }
    return sMatrixHost;
}

// 宿主 S 矩阵依赖 (n, isForward)（radixVec 由 InitFft1DStrideRadix 按 n 唯一
// 确定），构建逐项含三角函数且每次调用整块 H2D 上行：n=262144（radixVec=
// {64,64,64}）时约 68,173,824 个 float（约 272MB），固定 shape 批循环下每次
// exec 全额重复（issue #701，对照 fft1_d_dft.cpp #616 已落地的同款缓存）。
// 缓存键为 (n << 1) | isForward（方向入键），命中后仅首次构建；条目上限与
// 在途持有者安全语义照抄现实现
constexpr size_t STRIDE_S_MATRIX_HOST_CACHE_MAX_ENTRIES = 8;
static std::mutex g_strideSMatrixHostCacheMutex;
static std::map<uint64_t, std::shared_ptr<const std::vector<float>>> g_strideSMatrixHostCache;

static aclError RunFft1DStrideDevice(
    const float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t stride, uint32_t s0,
    uint32_t sysWorkspaceSize, const Fft1DStrideTilingData& tilingData, const std::vector<float>& sMatrixHost)
{
    size_t inputSize = static_cast<size_t>(n) * stride * sizeof(float) * 2;
    size_t sMatrixSize = sMatrixHost.size() * sizeof(float);
    size_t outputSize = inputSize;
    size_t kernelWorkspaceSize = static_cast<size_t>(n) * s0 * sizeof(float) * 4;
    uint32_t tilingSize = sizeof(Fft1DStrideTilingData);
    size_t totalWorkspaceSize = kernelWorkspaceSize + sysWorkspaceSize;

    void* dev_input = nullptr;
    void* dev_s_matrix = nullptr;
    void* dev_output = nullptr;
    void* dev_workspace = nullptr;
    void* dev_tiling = nullptr;

    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_s_matrix, sMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_s_matrix_guard(dev_s_matrix);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    CHECK_ACL(aclrtMalloc(&dev_workspace, totalWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_workspace_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    OpsFft::TinyFftInput scaledInput(x, inputSize);
    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, scaledInput.Data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_s_matrix, sMatrixSize, sMatrixHost.data(), sMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tiling, tilingSize, &tilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* sync = nullptr;
    CHECK_ACL(aclrtGetHardwareSyncAddr((void**)&sync));

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    FFT1DStrideKernel::fft_stride<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t*)sync, (__gm__ float*)dev_input, (__gm__ float*)dev_s_matrix, (__gm__ float*)dev_output,
        (__gm__ float*)dev_workspace, (__gm__ uint8_t*)dev_tiling);
    CHECK_ACL(FftReadLaunchStatus());

    CHECK_ACL(FftSyncCopyOutput(
        stream, y, dev_output, outputSize, d_input_guard, d_s_matrix_guard, d_output_guard, d_workspace_guard,
        d_tiling_guard));
    scaledInput.Restore(y, outputSize);
    return ACL_SUCCESS;
}

static aclError AclfftFft1DStrideInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t stride, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateFft1DStrideParams(x, y, n, norm, stride, batches, isForward));

    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DStride: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }

    std::vector<uint32_t> radixVec;
    if (!InitFft1DStrideRadix(n, radixVec)) {
        // 不再 throw：异常会穿透 extern "C" 边界导致 C 调用方进程终止（issue #72）
        std::cerr << "[ops-fft] aclfftFft1DStride: n=" << n << " not supported (must be power of 2 in [2^8, 2^18])"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }

    const uint64_t sMatrixCacheKey = (static_cast<uint64_t>(n) << 1) | (isForward != 0 ? 1u : 0u);
    auto sMatrixHost = GetOrBuildHostMatrixCached(g_strideSMatrixHostCacheMutex, g_strideSMatrixHostCache,
        STRIDE_S_MATRIX_HOST_CACHE_MAX_ENTRIES, sMatrixCacheKey,
        [&radixVec, isForward]() { return BuildFft1DStrideSMatrix(radixVec, isForward); });
    uint32_t s0 = ComputeS0(n, stride);
    uint32_t sysWorkspaceSize = ascendcPlatform->GetLibApiWorkSpaceSize();

    // 值初始化：radixVec 等定长数组仅填 [0, iterCount) 前缀，整结构 memcpy
    // 下发设备前必须清零，避免携带栈上未初始化内存下发设备（issue #338，
    // 对齐 #117/#289 Mix 路径已整改口径）
    Fft1DStrideTilingData tilingData{};
    tilingData.batchSize = batches;
    tilingData.fftN = n;
    tilingData.fftStride = stride;
    tilingData.fftDirection = isForward ? -1 : 1;
    tilingData.iterCount = static_cast<uint32_t>(radixVec.size());
    for (size_t i = 0; i < radixVec.size() && i < FFT1_D_STRIDE_MAX_ITERATION; i++) {
        tilingData.radixVec[i] = radixVec[i];
    }
    tilingData.s0 = s0;

    return RunFft1DStrideDevice(x, y, stream, coreNum, n, stride, s0, sysWorkspaceSize, tilingData, *sMatrixHost);
}

extern "C" aclError aclfftFft1DStride(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t stride, uint32_t batches, int isForward, void* stream)
{
    // 异常屏障改走公共 FftEntryCatchGuard（issue #1019 批次触碰收敛）：原三段
    // catch 样板与 r2c_fft5 等入口逐字同构（触碰文件对 DUP-BLOCK 门禁），日志
    // 文案与返回码语义逐字保留
    return FftEntryCatchGuard("aclfftFft1DStride", [&]() {
        return AclfftFft1DStrideInner(x, y, n, norm, stride, batches, isForward, stream);
    });
}
