/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../fft2_d.h"
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include "fft_common_core.h"
#include "fft_tiny_input.h"
#include "fft_real_root.h"
#include "fft2_d_dd_tilingdata.h"
#include "fft2_d_dd_kernel.h"

static int32_t CalcBatchNumsPerLoop(int32_t x, int32_t y)
{
    if (x == 128 && y == 128) return 1;
    if (x == 128 && y == 64) return 1;
    if (x == 128 && y == 32) return 2;
    if (x == 64 && y == 128) return 1;
    if (x == 64 && y == 64) return 2;
    if (x == 64 && y == 32) return 4;
    if (x == 32 && y == 128) return 2;
    if (x == 32 && y == 64) return 4;
    if (x == 32 && y == 32) return 8;
    return -1;
}

static std::vector<float> InitPQMatrix(int64_t fftN, bool forward, bool isP)
{
    // G.EXP.22-CPP: 除数/模数不得为 0（调用点已拒绝 fftX/fftY==0）。
    if (fftN == 0) {
        return {};
    }
    int64_t inSize = 2 * fftN;
    int64_t outSize = 2 * fftN;

    std::vector<float> cosTable(fftN);
    std::vector<float> sinTable(fftN);
    for (int64_t i = 0; i < fftN; i++) {
        RealFftRoot(i, fftN, 1.0, cosTable[i], sinTable[i]);
    }

    std::vector<float> pqMatrix(outSize * inSize, 0.0f);

    for (int i = 0; i < fftN; i++) {
        for (int j = 0; j < fftN; j++) {
            if (isP) {
                pqMatrix[(2 * i) * (2 * fftN) + j] = cosTable[(i * j) % fftN];
                pqMatrix[(2 * i + 1) * (2 * fftN) + j] = (forward ? -1.0f : 1.0f) * sinTable[(i * j) % fftN];
                pqMatrix[(2 * i) * (2 * fftN) + j + fftN] = (forward ? 1.0f : -1.0f) * sinTable[(i * j) % fftN];
                pqMatrix[(2 * i + 1) * (2 * fftN) + j + fftN] = cosTable[(i * j) % fftN];
            } else {
                pqMatrix[j * (2 * fftN) + (2 * i)] = cosTable[(i * j) % fftN];
                pqMatrix[j * (2 * fftN) + (2 * i + 1)] = (forward ? -1.0f : 1.0f) * sinTable[(i * j) % fftN];
                pqMatrix[(j + fftN) * (2 * fftN) + (2 * i)] = (forward ? 1.0f : -1.0f) * sinTable[(i * j) % fftN];
                pqMatrix[(j + fftN) * (2 * fftN) + (2 * i + 1)] = cosTable[(i * j) % fftN];
            }
        }
    }

    return pqMatrix;
}

// 入口主体按阶段拆分（参数校验 / 设备阶段），使各函数规模收敛在 CodeCheck
// 新增函数阈值内；ACL 调用顺序与错误返回口径与拆分前一致
static aclError RunFft2DDdDevice(float *x, float *y, void *stream, uint32_t coreNum, uint32_t fftX,
                                 uint32_t fftY, uint32_t batches, int isForward, int32_t batchNumsPerLoop,
                                 const std::vector<float> &pMatrixHost, const std::vector<float> &qMatrixHost);

static aclError ValidateFft2DDdParams(const float *x, const float *y, uint32_t fftX, uint32_t fftY,
                                      uint32_t batches, int isForward) {
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #53）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft2DDd: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 值域校验（issue #193，对齐 1D #147/#160/#167/#168 口径）：原实现
    // 以 isForward != 0 判定方向，任意非 0 值（如 2、-1）都按 forward 静默执行
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft2DDd: isForward=" << isForward
                  << " invalid (expected 0=backward or 1=forward)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #193，对齐 1D #188 口径）：inputSize=0 触发 0 字节
    // aclrtMalloc 与空内核启动，返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftFft2DDd: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 上界拒绝（issue #324，对齐 irfft1_d_dft.cpp #163 口径）：uint32_t 形参
    // batches 直接赋给 int32_t tilingData.batchSize（fft2_d_dd_tilingdata.h），>INT32_MAX
    // 时截断为负值随 tiling 上设备，内核按负 batch 空转、D2H 回拷未初始化输出后仍返回成功；
    // 与同族 1D 直调入口的防护口径保持一致
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftFft2DDd: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // fftX/fftY==0 显式拒绝（issue #422）：原实现仅靠 CalcBatchNumsPerLoop 返回 -1
    // 偶然兜底，属巧合而非设计；与 batches==0 校验同口径，使 0 维输入不变式显式化
    if (fftX == 0 || fftY == 0) {
        std::cerr << "[ops-fft] aclfftFft2DDd: fftX/fftY=0 is not supported (fftX=" << fftX
                  << ", fftY=" << fftY << ")" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

// Each of the two DD stages sums at most 256 real products with
// coefficients bounded by one. Allow 16 bits of growth plus two guard bits.
static constexpr float DD_SCALE = 0x1p-18f;

static bool NeedsDdScaling(const float *input, size_t count)
{
    bool large = false;
    for (size_t i = 0; i < count; ++i) {
        const float magnitude = std::fabs(input[i]);
        // Do not turn a small nonzero component into a subnormal on the device.
        if (!std::isfinite(magnitude) || (magnitude != 0.0f && magnitude < 0x1p-108f)) {
            return false;
        }
        large = large || magnitude >= 0x1p110f;
    }
    return large;
}

static std::vector<float> ScaleDdInput(const float *input, size_t count, uint32_t batches,
                                       std::vector<size_t> &offsets)
{
    std::vector<float> scaled;
    for (size_t offset = 0; offset < batches * count; offset += count) {
        if (!NeedsDdScaling(input + offset, count)) {
            continue;
        }
        if (scaled.empty()) {
            scaled.assign(input, input + batches * count);
        }
        offsets.push_back(offset);
        for (size_t i = offset; i < offset + count; ++i) {
            scaled[i] *= DD_SCALE;
        }
    }
    return scaled;
}

static aclError AclfftFft2DDdInner(float *x, float *y, uint32_t fftX, uint32_t fftY,
                                   uint32_t batches, int isForward, void *stream) {
    aclError ret = ValidateFft2DDdParams(x, y, fftX, fftY, batches, isForward);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    // 平台管理器实例判空（issue #469，与 #468 同口径）：GetInstance() 在平台信息
    // 初始化失败时返回 nullptr，未判空即解引用取 AIC 核数导致进程崩溃；实例为空
    // 时返回内部错误码，coreNum == 0 的既有兜底保持不变
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft2DDd: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int32_t batchNumsPerLoop = CalcBatchNumsPerLoop(fftX, fftY);
    if (batchNumsPerLoop <= 0) {
        // 日志口径统一（issue #613）：补 [ops-fft] 入口前缀与定位参数，
        // 与同文件其余失败分支日志句式对齐，便于全仓检索
        std::cerr << "[ops-fft] aclfftFft2DDd: unsupported fft sizes " << fftX << "x" << fftY
                  << " (batchNumsPerLoop=" << batchNumsPerLoop << ")" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }

    std::vector<float> pMatrixHost = InitPQMatrix(fftX, isForward != 0, true);
    std::vector<float> qMatrixHost = InitPQMatrix(fftY, isForward != 0, false);

    const size_t count = static_cast<size_t>(fftX) * fftY * 2;
    std::vector<size_t> offsets;
    auto scaled = ScaleDdInput(x, count, batches, offsets);
    ret = RunFft2DDdDevice(scaled.empty() ? x : scaled.data(), y, stream, coreNum, fftX, fftY, batches, isForward,
                           batchNumsPerLoop, pMatrixHost, qMatrixHost);
    if (ret == ACL_SUCCESS) {
        for (size_t offset : offsets) {
            for (size_t i = offset; i < offset + count; ++i) {
                y[i] *= 1.0f / DD_SCALE;
            }
        }
    }
    return ret;
}

// 设备阶段：分配、H2D 拷贝、tiling 下发、内核启动、同步与 D2H 拷回；
// unique_ptr 守卫保证任一步失败时已分配的设备内存随栈展开释放
static aclError RunFft2DDdDevice(float *x, float *y, void *stream, uint32_t coreNum, uint32_t fftX,
                                 uint32_t fftY, uint32_t batches, int isForward, int32_t batchNumsPerLoop,
                                 const std::vector<float> &pMatrixHost, const std::vector<float> &qMatrixHost) {
    size_t inputSize = static_cast<size_t>(batches) * fftX * fftY * sizeof(float) * 2;
    size_t outputSize = inputSize;

    uint32_t pMatrixSize = pMatrixHost.size() * sizeof(float);
    uint32_t qMatrixSize = qMatrixHost.size() * sizeof(float);

    uint64_t workspaceSize = static_cast<uint64_t>(batches) * fftX * fftY * sizeof(float) * 2;

    void *dev_input = nullptr;
    void *dev_output = nullptr;
    void *dev_pMatrix = nullptr;
    void *dev_qMatrix = nullptr;
    void *dev_workspace = nullptr;
    void *dev_tiling = nullptr;

    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    CHECK_ACL(aclrtMalloc(&dev_pMatrix, pMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_pMatrix_guard(dev_pMatrix);
    CHECK_ACL(aclrtMalloc(&dev_qMatrix, qMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_qMatrix_guard(dev_qMatrix);
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_workspace_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, sizeof(Fft2DTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    OpsFft::TinyFftInput scaledInput(x, inputSize);
    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, scaledInput.Data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_pMatrix, pMatrixSize, pMatrixHost.data(), pMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_qMatrix, qMatrixSize, qMatrixHost.data(), qMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Fft2DTilingData tilingData{};
    tilingData.batchSize = batches;
    tilingData.fftX = fftX;
    tilingData.fftY = fftY;
    tilingData.batchNumsPerLoop = batchNumsPerLoop;

    CHECK_ACL(aclrtMemcpy(dev_tiling, sizeof(Fft2DTilingData), &tilingData, sizeof(Fft2DTilingData),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *sync = nullptr;
    CHECK_ACL(aclrtGetHardwareSyncAddr((void **)&sync));
    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    FFT2DKernel::dd<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t *)sync, (__gm__ float *)dev_input, (__gm__ float *)dev_pMatrix,
        (__gm__ float *)dev_qMatrix, (__gm__ float *)dev_output, (__gm__ float *)dev_workspace,
        (__gm__ uint8_t *)dev_tiling);
    CHECK_ACL(FftReadLaunchStatus());

    CHECK_ACL(FftSyncCopyOutput(
        stream, y, dev_output, outputSize, d_input_guard, d_output_guard, d_pMatrix_guard, d_qMatrix_guard,
        d_workspace_guard, d_tiling_guard));
    scaledInput.Restore(y, outputSize);
    return ACL_SUCCESS;
}

extern "C" aclError aclfftFft2DDd(float* x, float* y, uint32_t fftX, uint32_t fftY,
                                   uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftFft2DDdInner(x, y, fftX, fftY, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftFft2DDd: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftFft2DDd: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftFft2DDd: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
