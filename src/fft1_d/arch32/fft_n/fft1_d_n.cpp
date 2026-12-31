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
 * \file fft1_d_n.cpp
 * \brief radix-2 large FFT host implementation (power of 2, 32768 <= n <= 2^27)
 */

#include <exception>
#include <limits>
#include <memory>
#include <new>

#include "../../fft1_d.h"
#include "fft_common_core.h"
#include "fft_tiny_input.h"
#include "fft_radix2_host_common.h"
#include "fft1_d_n_tilingdata.h"
#include "fft1_d_n_kernel.h"

/* ========================================================================== */
/* fft_n: radix-2 large FFT (power of 2, 32768 <= n <= 2^27) implementation   */
/* ========================================================================== */
// 支持域与 docs/zh/API_Reference/FFT_1D.md（32768 <= n <= 2^27）及内核三阶段分解一致：
// n <= 4096 时 InitRadix 仅拆出 2 阶段因子，末轮 N 退化为 1 导致 combine_RI 零字节写回
// FFT1_D_N_MAX_ITERATION 统一引用 fft1_d_n_tilingdata.h 的 constexpr（issue #275）：
// 原 cpp 侧 #define 与 tilingdata 同名常量双定义，单侧调参（如迭代上限改 6）时
// 宏影响本文件循环边界、常量影响 tilingdata 数组容量，失配将导致越界或截断
constexpr int RADIXVEC_SIZE_THREE = 3;
constexpr int N_DOING_24 = 16777216;
constexpr int N_DOING_27 = 134217728;
constexpr int N_DOING_15 = 32768;
constexpr int N_DOING_19 = 524288;
constexpr int N_DOING_25 = 33554432;
constexpr int LOGN_13 = 13;
constexpr int LOGN_14 = 14;
constexpr int LOGN_15 = 15;
constexpr int LOGN_16 = 16;
constexpr int LOGN_17 = 17;
constexpr int LOGN_19 = 19;
constexpr int LOGN_20 = 20;
constexpr int LOGN_21 = 21;
constexpr int LOGN_22 = 22;
constexpr int LOGN_23 = 23;
constexpr int LOGN_25 = 25;
constexpr int LOGN_26 = 26;
constexpr int LOGN_27 = 27;

// n 为 2^13~2^17、2^19~2^23、2^25~2^27 等特殊档位时跳过通用幂区间分解，
// 直接采用经过性能调优验证的固定 radix 分解表（issue #111 系列回归口径）
static void SetRadixVecForSpecialLogN(int64_t logN, std::vector<uint32_t>& radixVec)
{
    if (logN == LOGN_13) {
        radixVec = {8, 16, 64};
    } else if (logN == LOGN_14) {
        radixVec = {16, 16, 64};
    } else if (logN == LOGN_15) {
        radixVec = {32, 16, 64};
    } else if (logN == LOGN_16) {
        radixVec = {32, 32, 64};
    } else if (logN == LOGN_17) {
        radixVec = {64, 32, 64};
    } else if (logN == LOGN_19) {
        radixVec = {2, 64, 64, 64};
    } else if (logN == LOGN_20) {
        radixVec = {32, 16, 32, 64};
    } else if (logN == LOGN_21) {
        radixVec = {16, 32, 64, 64};
    } else if (logN == LOGN_22) {
        radixVec = {16, 64, 64, 64};
    } else if (logN == LOGN_23) {
        radixVec = {64, 32, 64, 64};
    } else if (logN == LOGN_25) {
        radixVec = {32, 32, 8, 64, 64};
    } else if (logN == LOGN_26) {
        radixVec = {64, 32, 16, 32, 64};
    } else if (logN == LOGN_27) {
        radixVec = {64, 64, 16, 32, 64};
    }
}

static void InitRadix(uint32_t n, std::vector<uint32_t>& radixVec)
{
    int64_t minRadix = 8;
    int64_t maxRadix = 64;
    // 入口已校验 n 为 2 的幂，整数位扫描求 log2 精确且跨平台确定：
    // 单精度 log((float)n)/log(2.0f) 在 n=32768 时受浮点舍入影响得
    // 14.999...，截断为 14 会误入 LOGN_14 分支产生乘积 16384 的错误
    // 分解，FFT 结果静默错误（issue #111）
    int64_t logN = 0;
    for (uint32_t v = n; v > 1; v >>= 1)
    {
        ++logN;
    }
    // 档位边界整数化（issue #615）：8^k 与 64^k 恒为 2 的整数次幂，改用整数
    // 乘方比较，n 恰落边界（64/4096/262144 等）时不再依赖 pow() 浮点实现精度，
    // 与上方 logN 整数位扫描口径统一（同 #111 浮点比较退化隐患）
    const int64_t minRadixPow2 = minRadix * minRadix;
    const int64_t maxRadixPow2 = maxRadix * maxRadix;
    const int64_t minRadixPow3 = minRadixPow2 * minRadix;
    const int64_t maxRadixPow3 = maxRadixPow2 * maxRadix;
    const int64_t minRadixPow4 = minRadixPow3 * minRadix;
    const int64_t maxRadixPow4 = maxRadixPow3 * maxRadix;
    if (n >= minRadixPow2 && n <= maxRadixPow2) {
        radixVec = {8, 8};
        for (int64_t idx = 0; idx < logN - 6; idx++) {
            radixVec[1 - idx % 2] *= 2;
        }
    } else if (n >= minRadixPow3 && n <= maxRadixPow3) {
        radixVec = {8, 8, 8};
        for (int64_t idx = 0; idx < logN - 9; idx++) {
            radixVec[2 - idx % 3] *= 2;
        }
    } else if (n >= minRadixPow4 && n <= maxRadixPow4) {
        radixVec = {8, 8, 8, 8};
        for (int64_t idx = 0; idx < logN - 12; idx++) {
            radixVec[3 - idx % 4] *= 2;
        }
    } else {
        radixVec = {8, 8, 8, 8, 8};
        for (int64_t idx = 0; idx < logN - 15; idx++) {
            radixVec[4 - idx % 5] *= 2;
        }
    }
    SetRadixVecForSpecialLogN(logN, radixVec);
}
static void InitTilingArgs(
    uint32_t n, uint32_t iterCount, std::vector<uint32_t>& aicInputAddr, std::vector<uint32_t>& aivOutputAddr,
    std::vector<uint32_t>& lessTCopy, std::vector<uint32_t>& syncTilingNum)
{
    if (iterCount == RADIXVEC_SIZE_THREE) {
        aicInputAddr = {1, 1, 0};
        aivOutputAddr = {1, 0, 1};
    } else if (n <= N_DOING_24) {
        aicInputAddr = {1, 0, 1, 0};
        aivOutputAddr = {0, 1, 0, 1};
    } else if (n <= N_DOING_27) {
        aicInputAddr = {1, 0, 0, 1, 0};
        aivOutputAddr = {0, 0, 1, 0, 1};
    }
    // 原 else 分支（n > N_DOING_27）已删除（issue #577）：入口 aclfftFft1DN 已
    // 拒绝 n > 2^27，该分支静态不可达
    lessTCopy = {1, 1, 1, 1, 1};
    syncTilingNum = {4, 4, 4, 4, 4};
    if (n <= N_DOING_15) {
        syncTilingNum = {4, 6, 6, 4, 4};
    }
    if (n == N_DOING_19) {
        aicInputAddr = {0, 1, 1, 0};
        aivOutputAddr = {1, 1, 0, 1};
        syncTilingNum = {2, 2, 2, 2, 2};
    }
    if (n == N_DOING_25) {
        lessTCopy = {0, 1, 1, 1, 1};
    }
}
static void ComputeRepeatBatchSize(uint32_t n, uint32_t batch, int32_t& repeatBatchSize)
{
    float batchDataSize = float(n) * 2 * 4 / 1024 / 1024;
    float l2CacheSize = 92.0f;
    repeatBatchSize = static_cast<int32_t>(floor((l2CacheSize - 10 - 2) / 2 / batchDataSize));
    repeatBatchSize = repeatBatchSize < 1 ? static_cast<int32_t>(batch) : repeatBatchSize;
}
static void SetFft1DNTilingData(
    Fft1DNTilingData& tiling, uint32_t fftN, uint32_t batchSize, int32_t repeatBatchSize,
    const std::vector<uint32_t>& radixVec, int isForward, uint32_t coreNum)
{
    (void)coreNum;
    tiling.nFFT = fftN;
    tiling.batchSize = batchSize;
    tiling.repeatBatchSize = repeatBatchSize;
    tiling.iterCount = static_cast<uint32_t>(radixVec.size());
    for (uint32_t i = 0; i < radixVec.size() && i < FFT1_D_N_MAX_ITERATION; i++) {
        tiling.radixVec[i] = radixVec[i];
    }
    std::vector<uint32_t> aicInputAddr, aivOutputAddr, lessTCopy, syncTilingNum;
    InitTilingArgs(fftN, tiling.iterCount, aicInputAddr, aivOutputAddr, lessTCopy, syncTilingNum);
    for (uint32_t i = 0; i < tiling.iterCount && i < FFT1_D_N_MAX_ITERATION; i++) {
        tiling.aicInputAddr[i] = aicInputAddr[i];
        tiling.aivOutputAddr[i] = aivOutputAddr[i];
        tiling.lessTCopy[i] = lessTCopy[i];
        tiling.syncTilingNum[i] = syncTilingNum[i];
    }
    tiling.fftDirection = (isForward != 0) ? -1 : 1;
}

static std::vector<int32_t> InitIndexTable(uint32_t fftN, const std::vector<uint32_t>& radixVec)
{
    // index generation in FFTCoreN::InitInDevice()
    uint32_t iterCount = radixVec.size();

    // tN calculation
    int64_t tN = 1;
    constexpr int64_t CALCULATE_TWO = 2;
    if (iterCount > CALCULATE_TWO) {
        for (uint32_t it = 0; it < (iterCount - CALCULATE_TWO); ++it) {
            tN *= radixVec[it];
        }
    } else {
        tN = radixVec[0];
    }

    int64_t tM = 2 * radixVec.back();
    int64_t N0 = (tM < 128) ? 256 : 128;
    tN = (tN < N0) ? tN : N0;

    int64_t tilingNum = (tM / 2) * tN;
    std::vector<int32_t> index(tilingNum);

    // Index pattern
    for (int64_t i = 0; i < tilingNum / 2; i++) {
        index[2 * i] = i * 4;
        index[2 * i + 1] = (i + tilingNum / 2) * 4;
    }
    return index;
}

constexpr int32_t SCRATCH_SIZES = sizeof(float) * 128 * 512 * 20;
static aclError ValidateFft1DNParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    // 防护: 本函数经 ACLFFT_API 导出可被外部直接调用，需校验输入输出指针（issue #76）
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DN: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #90）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftFft1DN: norm=" << norm << " is not supported (only 0=BACKWARD in this version)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 域校验（issue #229，对齐 dft/arch35 口径）：合法取值仅 1(正向)/0(反向)。
    // 本入口无校验时任意非 0 值经 (isForward != 0) 判定静默按正向执行，方向语义与
    // 文档 0/1 两值契约不符
    if (isForward != 0 && isForward != 1) {
        std::cerr << "[ops-fft] aclfftFft1DN: isForward=" << isForward
                  << " invalid (expected 0 or 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // InitRadix 对任意 n 都会生成分解表（radixVec 恒非空），原 empty() 检查为不可达死代码；
    // 非 2 的幂的 n 会得到乘积不等于 n 的错误分解并被静默计算（issue #94），
    // 在此以真正的 2 的幂校验拦截
    if (n == 0 || (n & (n - 1)) != 0) {
        std::cerr << "[ops-fft] aclfftFft1DN: n must be power of 2, got " << n << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n < 32768（N_DOING_15）校验：64..4096 在 InitRadix 仅拆出 2 阶段因子，末轮
    // N = inputN/radix/pre_radix 退化为 1，combine_RI DataCopy blockLen=2*N0/8==0
    // 静默零字节写回；8192/16384 由 FftB 路径承接，未接入本内核；
    // 整体下界对齐 FFT_1D.md（32768<=nx<=2^27）及 exec 分发门限
    if (n < static_cast<uint32_t>(N_DOING_15)) {
        std::cerr << "[ops-fft] aclfftFft1DN: n=" << n << " below minimum supported 32768" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batch 上界校验（issue #119）：API 签名为 uint32_t，batch > INT32_MAX 时
    // ComputeRepeatBatchSize 回退分支 static_cast<int32_t> 结果为负并被写入
    // tiling.repeatBatchSize 下发，内核分块推导失真
    // batches==0 拒绝（issue #188，与 n==0 同口径）：batches=0 时 inputSize=0
    // 触发 0 字节 aclrtMalloc（ACL 语义要求 size>0，行为未定义）与空内核启动，
    // 返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftFft1DN: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftFft1DN: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 上界校验（issue #161，对齐 #130 arch35 aclfftFft1DC2C 口径与 FFT_1D.md
    // 文档 32768<=n<=2^27 约束）：上界控制 O(n) 宿主 T 矩阵内存水位，异常穿透防护由入口 try/catch 兜底
    if (n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftFft1DN: n=" << n << " out of supported range (0, 2^27]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static void BuildFft1DNHostTables(
    uint32_t n, int isForward, const std::vector<uint32_t>& radixVec, std::vector<float>& wMatrixHost,
    std::vector<float>& tMatrixHost, std::vector<int32_t>& indexHost)
{
    for (size_t i = 0; i < radixVec.size(); i++) {
        uint32_t radix = radixVec[i];
        size_t stageSize = 4ULL * static_cast<size_t>(radix) * static_cast<size_t>(radix);
        size_t wBias = wMatrixHost.size();
        wMatrixHost.resize(wBias + stageSize);
        bool isLastIter = (i == radixVec.size() - 1);
        std::vector<float> stageMatrix = InitWMatrixRadix2(radix, isForward != 0, isLastIter);
        for (size_t j = 0; j < stageSize; j++) {
            wMatrixHost[wBias + j] = stageMatrix[j];
        }
    }
    // T matrix only for iterations 0 to size-1 (exclude last iteration)
    for (size_t i = 0; i < radixVec.size() - 1; i++) {
        std::vector<float> stageT = InitTMatrix(radixVec, static_cast<uint32_t>(i));
        tMatrixHost.insert(tMatrixHost.end(), stageT.begin(), stageT.end());
    }
    indexHost = InitIndexTable(n, radixVec);
}

static aclError RunFft1DNDevice(
    const float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t batches,
    const Fft1DNTilingData& tilingData, const std::vector<float>& wMatrixHost, const std::vector<float>& tMatrixHost,
    const std::vector<int32_t>& indexHost)
{
    const size_t inputSize = static_cast<size_t>(n) * batches * sizeof(float) * 2;
    const size_t outputSize = inputSize;
    const size_t wMatrixSize = wMatrixHost.size() * sizeof(float);
    const size_t tMatrixSize = tMatrixHost.size() * sizeof(float);
    const size_t indexSize = indexHost.size() * sizeof(int32_t);
    const size_t totalWorkspaceSize = static_cast<size_t>(SCRATCH_SIZES) * static_cast<size_t>(coreNum);

    void* dev_input = nullptr;
    void* dev_output = nullptr;
    void* dev_wMatrix = nullptr;
    void* dev_tMatrix = nullptr;
    void* dev_index = nullptr;
    void* dev_workspace = nullptr;
    void* dev_tiling = nullptr;
    CHECK_ACL(aclrtMalloc(&dev_input, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_input_guard(dev_input);
    CHECK_ACL(aclrtMalloc(&dev_output, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_output_guard(dev_output);
    CHECK_ACL(aclrtMalloc(&dev_wMatrix, wMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_wMatrix_guard(dev_wMatrix);
    CHECK_ACL(aclrtMalloc(&dev_tMatrix, tMatrixSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tMatrix_guard(dev_tMatrix);
    CHECK_ACL(aclrtMalloc(&dev_index, indexSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_index_guard(dev_index);
    CHECK_ACL(aclrtMalloc(&dev_workspace, totalWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_workspace_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, sizeof(Fft1DNTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);
    OpsFft::TinyFftInput scaledInput(x, inputSize);
    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, scaledInput.Data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_wMatrix, wMatrixSize, wMatrixHost.data(), wMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tMatrix, tMatrixSize, tMatrixHost.data(), tMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_index, indexSize, indexHost.data(), indexSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(
        dev_tiling, sizeof(Fft1DNTilingData), &tilingData, sizeof(Fft1DNTilingData), ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* sync = nullptr;
    CHECK_ACL(aclrtGetHardwareSyncAddr((void**)&sync));
    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    FFT1DNKernel::fft_n<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t*)sync, (__gm__ float*)dev_input, (__gm__ float*)dev_wMatrix, (__gm__ float*)dev_tMatrix,
        (__gm__ int32_t*)dev_index, (__gm__ float*)dev_output, (__gm__ float*)dev_workspace,
        (__gm__ uint8_t*)dev_tiling);
    CHECK_ACL(FftReadLaunchStatus());
    CHECK_ACL(FftSyncCopyOutput(
        stream, y, dev_output, outputSize, d_input_guard, d_output_guard, d_wMatrix_guard, d_tMatrix_guard,
        d_index_guard, d_workspace_guard, d_tiling_guard));
    scaledInput.Restore(y, outputSize);
    return ACL_SUCCESS;
}

static aclError AclfftFft1DNInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateFft1DNParams(x, y, n, norm, batches, isForward));
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftFft1DN: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }
    std::vector<uint32_t> radixVec;
    InitRadix(n, radixVec);
    int32_t repeatBatchSize = 0;
    ComputeRepeatBatchSize(n, batches, repeatBatchSize);
    // 分块跨度上界校验（issue #513，对齐 R2C 同族 rfft1_d_r2c_host_common.h:352 的
    // int32 偏移上界口径）：内核 SeparateRIzZLayout 的 batch 维 GM 偏移
    // （batch_idx * 2 * inputN，fft1_d_n_kernel.h）以 int32 计算，n > 5242880 时
    // ComputeRepeatBatchSize 回退整批下发（repeatBatchSize=batch、nRepeats=1），跨度
    // 即 batch*2*n，超 2^31 时末段 batch 偏移回绕为负，DataCopy 越界读写且返回成功；
    // 触发形态 n∈[2^23, 2^27] 且 batch > 2^30/n（如 n=2^23、batch≥129）。分块路径
    // （n ≤ 5242880）单块跨度按 L2 预算恒 ≤ 10M float 不受限，故以实际分块跨度
    // repeatBatchSize*2*n 判定，避免误拒大 batch 小 n 的合法分块场景
    if (static_cast<uint64_t>(repeatBatchSize) * 2ULL * static_cast<uint64_t>(n) > (1ULL << 31)) {
        std::cerr << "[ops-fft] aclfftFft1DN: batch*2*n="
                  << static_cast<uint64_t>(repeatBatchSize) * 2ULL * static_cast<uint64_t>(n)
                  << " out of supported range (int32 GM-offset limit)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    std::vector<float> wMatrixHost;
    std::vector<float> tMatrixHost;
    std::vector<int32_t> indexHost;
    BuildFft1DNHostTables(n, isForward, radixVec, wMatrixHost, tMatrixHost, indexHost);

    // 值初始化：radixVec/aicInputAddr/aivOutputAddr/lessTCopy/syncTilingNum 五个
    // 定长数组仅填 [0, iterCount) 前缀，整结构 memcpy 下发设备前必须清零，避免
    // 携带栈上未初始化内存下发设备（issue #338，对齐 #117/#289 已整改口径）
    Fft1DNTilingData tilingData{};
    SetFft1DNTilingData(tilingData, n, batches, repeatBatchSize, radixVec, isForward, coreNum);
    return RunFft1DNDevice(x, y, stream, coreNum, n, batches, tilingData, wMatrixHost, tMatrixHost, indexHost);
}

extern "C" aclError aclfftFft1DN(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftFft1DNInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftFft1DN: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftFft1DN: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftFft1DN: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
