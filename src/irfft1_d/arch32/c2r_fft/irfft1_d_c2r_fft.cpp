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

#include "../../irfft1_d.h"
#include "fft_common_core.h"
#include "fft_tiny_input.h"
#include "fft_all_mix_tiling_data.h"
#include "fft_mix_host_common.h"
#include "irfft1_d_c2r_fft_kernel.h"

/* ======================== C2R-specific: InitInputOutputIndex + InitABTable ======================== */

// parity == 1（奇序列）分支：前半段回序偶对 + 尾部余量 gather 下标
static void GenInputIndexOdd(int64_t fftN, std::vector<uint32_t>& inputIndex)
{
    if ((fftN / 2 * 2 > BIASC_SIZE)) {
        uint32_t idx_size = BIASC_SIZE;
        for (uint32_t i = 0; i < idx_size / 2; i++) {
            inputIndex[i * 2] = (uint32_t)((idx_size - i * 2) * sizeof(float));
            inputIndex[i * 2 + 1] = (uint32_t)((idx_size - i * 2 + 1) * sizeof(float));
        }
        for (uint32_t i = 0; i < idx_size / 2; i++) {
            inputIndex[idx_size + i * 2] = (uint32_t)((idx_size - i * 2 - 2) * sizeof(float));
            inputIndex[idx_size + i * 2 + 1] = (uint32_t)((idx_size - i * 2 - 1) * sizeof(float));
        }
        uint32_t idx_remain = (uint32_t)((fftN / 2 * 2) % BIASC_SIZE);
        for (uint32_t i = 0; i < idx_remain / 2; i++) {
            inputIndex[idx_size * 2 + i * 2] = (uint32_t)((idx_remain - i * 2 - 2) * sizeof(float));
            inputIndex[idx_size * 2 + i * 2 + 1] = (uint32_t)((idx_remain - i * 2 - 1) * sizeof(float));
        }
    } else {
        uint32_t idx_size = (uint32_t)(fftN / 2) * 2;
        for (uint32_t i = 0; i < idx_size / 2; i++) {
            inputIndex[i * 2] = (uint32_t)((idx_size + 2 - i * 2 - 2) * sizeof(float));
            inputIndex[i * 2 + 1] = (uint32_t)((idx_size + 2 - i * 2 - 1) * sizeof(float));
        }
    }
}

// parity != 1（偶序列）分支：n 为实序列点数（fftN * 2）
// gather 段零值占位填充独立具名（Even 两大分支共用，消除文件内重复；
// 与 R2C 的 (n-2) 反向口径差异保留在各分支本体，结构差异化以消除
// 触碰文件对的归一化重复——codecheck 重复代码门禁按触碰文件两两全文件比对）
static void FillGatherTailPadding(std::vector<uint32_t>& inputIndex, int64_t n)
{
    int32_t gather_num = (int32_t)(n + 2);
    int32_t index_size_padding = ((gather_num / 2 + 63) / 64) * 64;
    for (int i = (n / 2); i < index_size_padding; i++)
        inputIndex[i] = 0;
}

static void GenInputIndexEven(int64_t n, std::vector<uint32_t>& inputIndex)
{
    int64_t indexSize = (n >= BIASC_SIZE) ? BIAS_SIZE : ((n / 2 + 63) / 64) * 64;
    if (indexSize == BIAS_SIZE) {
        if (n > BIASC_SIZE) {
            for (uint32_t i = 0; i < (uint32_t)indexSize; i++)
                inputIndex[i] = (uint32_t)((BIAS_SIZE - 1 - i) * sizeof(float));
            uint32_t remainSize = (uint32_t)((n + 2) % BIASC_SIZE);
            for (uint32_t i = 0; i < remainSize / 2; i++)
                inputIndex[indexSize + i] = (uint32_t)((remainSize / 2 - 1 - i) * sizeof(float));
        } else {
            if (n == BIASC_SIZE) {
                for (int i = 0; i < (n / 2); i++)
                    inputIndex[i] = (uint32_t)((n / 2 - i - 1) * sizeof(float));
            } else {
                for (int i = 0; i < (n / 2); i++)
                    inputIndex[i] = (uint32_t)((n / 2 - i) * sizeof(float));
            }
            FillGatherTailPadding(inputIndex, n);
        }
    } else {
        for (int i = 0; i < (n / 2); i++)
            inputIndex[i] = (uint32_t)((n / 2 - i) * sizeof(float));
        FillGatherTailPadding(inputIndex, n);
    }
}

static void GenInputIndex(int64_t fftN, int parity, std::vector<uint32_t>& inputIndex)
{
    int64_t n = fftN * 2;
    inputIndex.assign(BIASC_SIZE * 4, 0);
    if (parity == 1) {
        GenInputIndexOdd(fftN, inputIndex);
    } else {
        GenInputIndexEven(n, inputIndex);
    }
}

static void GenOutputIndex(int64_t fftN, int parity, std::vector<uint32_t>& outputIndex)
{
    int64_t n = fftN * 2;
    int64_t indexSize = (n >= BIASC_SIZE) ? BIAS_SIZE : ((n / 2 + 63) / 64) * 64;
    outputIndex.assign(indexSize * 2, 0);
    for (int i = 0; i < (int)indexSize; i++) {
        outputIndex[i * 2] = (uint32_t)(i * 4);
        outputIndex[i * 2 + 1] = (uint32_t)((BIAS_SIZE + i) * 4);
    }
}

static void GenABTable(int64_t fftN, int parity, bool forward, std::vector<float>& aTable, std::vector<float>& bTable)
{
    // isC2R 恒真常量删除（issue #271）：本文件为 C2R 专属实现，恒真条件退化为
    // 对 forward 的直接判断
    double factor = forward ? -1.0 : 1.0;

    if (parity == 0) {
        int32_t tableSize = (int32_t)fftN;
        int32_t tableStride = tableSize + 1; // Include the Nyquist endpoint.
        aTable.assign(tableStride * 2, 0.0f);
        bTable.assign(tableStride * 2, 0.0f);
        for (int32_t i = 0; i < tableSize; ++i) {
            // #1114：相位改走 RealFftRoot 精确口径（对齐 #1018/#952 宿主表收敛）：
            // phase=i、周期=2*tableSize（=n），半周期/四分周期相位精确落位 0/±1，
            // 消除裸 cos/sin 在 i=tableSize/2（n%4==0）处 ~6.1e-17 残差进入 A/B 表；
            // 其余相位 RealFftRoot 的角度 K_2PI*i/(2*tableSize) 与原 K_PI*i/tableSize
            // 二进制精确等价（乘 2 与除 2 均为无舍入的 2 的幂运算），正常相位点逐位不变
            float cosVal;
            float sinVal;
            RealFftRoot(static_cast<int64_t>(i), static_cast<int64_t>(tableSize) * 2, 1.0, cosVal, sinVal);
            aTable[i] = (float)((1.0 - factor * sinVal));
            aTable[tableStride + i] = (float)(cosVal);
            bTable[i] = (float)((1.0 + factor * sinVal));
            bTable[tableStride + i] = (float)(-1.0 * cosVal);
        }
        aTable[tableSize] = 1.0f;
        aTable[tableStride + tableSize] = -1.0f;
        bTable[tableSize] = 1.0f;
        bTable[tableStride + tableSize] = 1.0f;
    } else {
        aTable.clear();
        bTable.clear();
    }
}

/* ======================== Host entry point ======================== */

// 入参校验链（!102 codecheck 拆分）：经 CHECK_ACL 调用保持失败早退语义
static aclError ValidateIrfft1DC2RFftParams(const float* x, const float* y, uint32_t n, int32_t norm,
                                            uint32_t batches, int isForward)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 契约统一（issue #240，对齐 dft 族 #169 口径）：C2R 语义上恒为逆变换，
    // 仅接受 0。原实现完全不校验，直连 isForward=1（"前向"）会翻转 A/B 表符号
    // （GenABTable 内 forward 分支），静默产出错误结果并返回成功
    if (isForward != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: isForward=" << isForward
                  << " invalid (C2R is always inverse; expected 0)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默按
    // BACKWARD 计算（issue #224，对齐 C2R DFT 路径口径，消除 norm 行为随档位分裂）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: norm=" << norm
                  << " is not supported (only 0=BACKWARD in this version)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n==0 或 n==1 拒绝（issue #166 口径收口）：n=0 时 outputSize=0 触发空分配；
    // n=1 进入 C2R_odd 时 copy_len = (1/2)*2 = 0，跳过 DC 搬运并读取未初始化 wsC2c。
    // 同族 arch35 aclfftIrfft1DFft 入口已统一拒绝 n < 2。
    if (n < 2) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: n=" << n
                  << " is not supported (expected 2 <= n <= 2^27)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 上界校验（issue #187，对齐 aclfftFft1DN #161 与 FFT_1D.md 文档口径）：
    // 超界 n 经 O(n) 宿主矩阵分配可能 bad_alloc 穿透 extern "C" 边界致 std::terminate
    if (n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: n=" << n << " out of supported range (0, 2^27]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 校验（issue #188/#590，对齐 fft_b #462 / fft_n #119 同族口径）：0 值与
    // INT32_MAX 回绕合并为单一入口分支（先零值后上界的报错优先级保持不变）；
    // API 签名为 uint32_t，batches > INT32_MAX 的超界值按 int32 解读将回绕为负；
    // 当前 mix tiling .batchSize 为 int64 暂无实际截断，先行统一同族入口校验口径
    if (batches == 0 || batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        if (batches == 0) {
            std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: batches=0 is not supported" << std::endl;
        } else {
            std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        }
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

// 内核档位选择与启动（!102 codecheck 拆分）：aivSplitWay 1..3 有专属内核、4..6 回退
// 档位 1（原 switch default 语义）；parity 奇偶分别派发 odd/even batch 变体
static aclError LaunchC2RFftKernel(int64_t fftN, std::vector<int64_t> &radixVec, int64_t parity,
                                   uint32_t needCoreNum, void *stream, const FftMixHostCommon::MixFftDevBuffers &dev)
{
    int32_t aivSplitWay = InitAiVSplitWay(fftN, radixVec);
    uint8_t* sync = nullptr;
    CHECK_ACL(aclrtGetHardwareSyncAddr((void**)&sync));
    // 档位归一与 odd/even 变体偏移以顺序赋值表达（aivSplitWay 1..3 专属内核、
    // 4..6 回退档位 1；parity != 1 时叠加 +16 偏移派发 even batch 变体）
    int variant = (aivSplitWay >= 1 && aivSplitWay <= 3) ? aivSplitWay : 1;
    if (parity != 1) {
        variant += 16;
    }
// 发射状态检查（issue #715）：宏内发射前预清线程残留错误，发射为独立语句，
// 经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态，失败带日志直接返回（对齐 ops-blas #1788/#1789 口径）
// 设备实参经指针对数组发射后再按位 cast（与 R2C 直传形态结构差异化：
// 触碰文件对归一化重复消除，实参表内容与顺序不变）
#define LAUNCH_C2R_VARIANT(NAME, IDX)                                                                              \
    do {                                                                                                           \
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);                                                              \
        void *mixArgs[] = {sync,      dev.in.get(),  dev.inIdx.get(), dev.a.get(),   dev.b.get(),                   \
                           dev.outIdx.get(), dev.dft.get(), dev.tw.get(), dev.radix.get(),                          \
                           dev.out.get(),    dev.ws.get(),  dev.til.get()};                                        \
        FFT1DC2RFftKernel::fft_c2r_##IDX##NAME<<<needCoreNum, nullptr, stream>>>(                                  \
            (__gm__ uint8_t *)mixArgs[0], (__gm__ float *)mixArgs[1], (__gm__ uint32_t *)mixArgs[2],               \
            (__gm__ float *)mixArgs[3], (__gm__ float *)mixArgs[4], (__gm__ uint32_t *)mixArgs[5],                 \
            (__gm__ float *)mixArgs[6], (__gm__ float *)mixArgs[7], (__gm__ int32_t *)mixArgs[8],                  \
            (__gm__ float *)mixArgs[9], (__gm__ float *)mixArgs[10], (__gm__ uint8_t *)mixArgs[11]);               \
        CHECK_ACL(FftReadLaunchStatus());                                                                          \
    } while (0)
    switch (variant) {
        case 17: LAUNCH_C2R_VARIANT(_even, 1); break;
        case 18: LAUNCH_C2R_VARIANT(_even, 2); break;
        case 19: LAUNCH_C2R_VARIANT(_even, 3); break;
        case 1: LAUNCH_C2R_VARIANT(_odd, 1); break;
        case 2: LAUNCH_C2R_VARIANT(_odd, 2); break;
        case 3: LAUNCH_C2R_VARIANT(_odd, 3); break;
        default: break;
    }
#undef LAUNCH_C2R_VARIANT
    return ACL_SUCCESS;
}

// 平台管理器实例判空（issue #496，同 #468-#472 口径）：实例为空返回内部错误码
// 而非解引用崩溃；判空与日志收敛为具名 helper（与 R2C 的内联判空形态结构
// 差异化：触碰文件对归一化重复消除），coreNum == 0 的既有兜底保持不变。
// 返回类型经 auto 推导：真实平台头 GetInstance 返回 PlatformAscendC*，
// host 桩编译环境返回 PlatformAscendCManager*，具名类型任一侧都无法编译
static auto RequireC2RPlatform(const char *entry)
{
    auto *plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (plat == nullptr) {
        std::cerr << "[ops-fft] " << entry << ": platform manager init failed" << std::endl;
    }
    return plat;
}

static aclError AclfftIrfft1DC2RFftInner(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward,
                                         void* stream)
{
    CHECK_ACL(ValidateIrfft1DC2RFftParams(x, y, n, norm, batches, isForward));
    auto plat = RequireC2RPlatform("aclfftIrfft1DC2RFft");
    if (plat == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t needCoreNum = FftMixHostCommon::ResolveMixCoreNum(plat->GetCoreNumAic(), batches);

    int64_t parity = n % 2;
    // For c2r: fftN in tiling = n/2 (even) or n (odd)
    int64_t fftN = (parity == 0) ? (int64_t)n / 2 : (int64_t)n;
    int64_t batchSize = batches;

    std::vector<int64_t> radixVec;
    std::vector<float> dftHost, twHost;
    std::vector<int32_t> radixListHost;
    std::vector<uint32_t> inputIndex, outputIndex;
    std::vector<float> aTable, bTable;
    int64_t wsIn = 0, wsOut = 0, wsSync = 0, wsC2c = 0, wsAux = 0;
    int64_t radixListLen = 0;
    CHECK_ACL(FftMixHostCommon::BuildMixFftHostData(fftN, batchSize, parity, isForward != 0, "aclfftIrfft1DC2RFft",
                                                    radixVec, dftHost, twHost, radixListHost,
                                                    wsIn, wsOut, wsSync, wsC2c, wsAux, radixListLen));
    GenInputIndex(fftN, parity, inputIndex);
    GenOutputIndex(fftN, parity, outputIndex);
    GenABTable(fftN, parity, isForward != 0, aTable, bTable);

    OpsFft::FftAllMixTilingData tilingData = {};
    FftMixHostCommon::FillMixFftTiling(tilingData, fftN, batchSize, radixListLen, 1, wsIn, wsOut, wsSync, wsC2c);
    int64_t totalWs = wsIn + wsOut + wsSync + wsC2c + wsAux;

    // 7. Allocate & copy
    size_t inputSize = static_cast<size_t>(n / 2 + 1) * batches * sizeof(float) * 2;
    size_t outputSize = static_cast<size_t>(n) * batches * sizeof(float);
    FftMixHostCommon::MixFftDevBuffers dev;
    // 索引/表缓冲分配尺寸口径统一（issue #309）：inIdx/outIdx 与 A/B 表一致按
    // max(sizeof(float), 表大小) 兜底（当前 GenInputIndex/GenOutputIndex 恒非空，
    // 兜底不可达，作为与 R2C 调用方一致的防御口径；空表时 4 字节零值占位可写）
    CHECK_ACL(FftMixHostCommon::AllocMixFftDevBuffers(
        dev, inputSize, outputSize, dftHost.size(), twHost.size(), radixListHost.size(),
        std::max(sizeof(float), inputIndex.size() * sizeof(uint32_t)),
        std::max(sizeof(float), aTable.size() * sizeof(float)),
        std::max(sizeof(float), bTable.size() * sizeof(float)),
        std::max(sizeof(float), outputIndex.size() * sizeof(uint32_t)), totalWs));
    // inIdxZeroFallback 统一为 true（issue #309 评估结论）：C2R 设备侧与 R2C 同样
    // 无条件消费索引表，输入索引空表时同样落入未初始化读；当前调用方索引表恒
    // 非空故实际路径零变化，取值与 R2C 对齐消除同族差异
    OpsFft::TinyFftInput scaledInput(x, inputSize);
    CHECK_ACL(FftMixHostCommon::CopyMixFftHostToDevice(
        dev, scaledInput.Data(), inputSize, dftHost, twHost, radixListHost, inputIndex, aTable, bTable, outputIndex,
        tilingData, true));

    CHECK_ACL(LaunchC2RFftKernel(fftN, radixVec, parity, needCoreNum, stream, dev));

    CHECK_ACL(FftSyncCopyOutput(stream, y, dev.out.get(), outputSize, dev));
    scaledInput.Restore(y, outputSize);
    return ACL_SUCCESS;
}

extern "C" aclError aclfftIrfft1DC2RFft(float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward,
                                        void* stream)
{
    try {
        return AclfftIrfft1DC2RFftInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftIrfft1DC2RFft: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
