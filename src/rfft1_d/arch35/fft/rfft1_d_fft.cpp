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

#include "../rfft1_d.h"
#include "fft_common_core.h"
#include "rfft1_d_fft_tilingdata.h"
#include "rfft1_d_fft_kernel.h"
#include "../../rfft1_d_size_utils.h"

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

static std::vector<float> GenerateDftMatrixHost(int32_t radix)
{
    int64_t rows = radix;
    int64_t cols = radix;
    std::vector<float> dft(2 * rows * cols, 0.0f);
    constexpr double K_2PI = 2.0 * K_PI;
    double sign = -1.0;

    for (int64_t u = 0; u < rows; u++) {
        for (int64_t v = 0; v < cols; v++) {
            double angle = sign * K_2PI * u * v / (radix ? radix : 1);
            dft[(2 * u) * radix + v] = static_cast<float>(cos(angle));
            dft[(2 * u + 1) * radix + v] = static_cast<float>(sin(angle));
        }
    }

    return dft;
}

static std::vector<float> GenerateTwiddleFactorsHost(int32_t radix, int64_t M)
{
    if (radix <= 0 || M <= 0) {
        return {};
    }
    int64_t totalElements = 2 * static_cast<int64_t>(radix) * M;
    std::vector<float> tw(totalElements, 0.0f);
    constexpr double K_2PI = 2.0 * K_PI;
    double sign = -1.0;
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

static std::vector<float> GenerateTwPostProcess(int64_t fftN)
{
    // G.EXP.22-CPP：除数不得为 0；n==0 已被入口显式拒绝（issue #432，对齐 !231 fft2_d 口径）
    if (fftN == 0) {
        return {};
    }
    int64_t D = fftN / 2 + 1;
    std::vector<float> twPost(2 * D, 0.0f);
    constexpr double K_2PI = 2.0 * K_PI;
    double sign = -1.0;

    for (int64_t k = 0; k < D; k++) {
        double angle = sign * K_2PI * k / fftN;
        twPost[k * 2] = static_cast<float>(cos(angle));
        twPost[k * 2 + 1] = static_cast<float>(sin(angle));
    }

    return twPost;
}

// n 上界与分解档位上限的耦合显式化（issue #682）：分解对象 tempN（偶 n 取 n/2）
// 不超过 2^27，全 2 因子分解最多 27 阶，MAX_FFT_STAGES_TILING 必须不小于该值，
// 否则分解循环对合法 n 提前截断且无任何报错；static_assert 使两常量被独立调整
// 后关系反转在编译期即失败，而非运行期静默错算
static_assert(MAX_FFT_STAGES_TILING >= 27, "MAX_FFT_STAGES_TILING too small for supported n range (issue #682)");

// coreNum 死形参删除（issue #287，#277 同族整改的兄弟遗漏点）：函数体从不读取；
// 返回类型统一 aclError 口径（原 int 成功返回 0 与 ACL 错误码域混杂，成功值显式 ACL_SUCCESS）
static aclError SetTilingData(
    Rfft1DFftTilingData& tiling, int64_t fftN, int32_t isInverse, uint32_t batches)
{
    tiling.batchSize = batches;
    tiling.fftN = fftN;
    tiling.isInverse = isInverse;
    tiling.isOddN = (fftN % 2 != 0) ? 1 : 0;

    bool isOddN = (fftN % 2 != 0);
    int64_t tempN = isOddN ? fftN : (fftN / 2);
    int64_t dftOffset = 0;
    int64_t twOffset = 0;
    int32_t stageCount = 0;

    while (tempN > 1 && stageCount < MAX_FFT_STAGES_TILING) {
        int32_t radix = FindRadixHost(tempN);
        if (radix == 0) {
            std::cerr << "[ops-fft] aclfftRfft1DFft: cannot factorize N=" << tempN << std::endl;
            // 质因子超出 {2,3,5,7} 支持域，返回参数错误供 exec 层翻译为 NOT_IMPLEMENTED（issue #97）
            return ACL_ERROR_INVALID_PARAM;
        }

        int64_t M = tempN / radix;

        tiling.radix_arr[stageCount] = radix;
        tiling.M_arr[stageCount] = M;
        tiling.dft_offset_arr[stageCount] = dftOffset;
        tiling.tw_offset_arr[stageCount] = twOffset;

        dftOffset += 2 * radix * radix;
        twOffset += 2 * radix * M;

        tempN = M;
        stageCount++;
    }

    tiling.radixListLen = stageCount;
    // 空分解拒绝（issue #337，对齐 aclfftFft1DC2CMix "empty radix list" 口径）：
    // 分解对象 tempN（偶 n 取 n/2）<=1 时 while 零次迭代、radixListLen=0（n=1
    // 与 n=2 均命中），空内核启动后回拷未写入的输出缓冲并按成功返回，调用方
    // 拿到未初始化数据且无任何错误指示
    if (tiling.radixListLen == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: empty radix list for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 分解完整性校验（issue #682，与 #337 空分解校验并列）：while 以 stageCount <
    // MAX_FFT_STAGES_TILING 双条件退出，档位上限触顶提前退出时 radixListLen 只含
    // 前缀阶段，M_arr 链在末级截断，内核按不完整分解静默错算并按成功返回；
    // tempN != 1 将"分解到 1"的不变式显式化，正常路径（分解对象 ≤ 2^27 至多
    // 27 阶 < MAX_FFT_STAGES_TILING，tempN 恒收敛到 1）零行为变化
    if (tempN != 1) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: factorization truncated for N=" << fftN << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }

    int64_t fftPointCount = isOddN ? fftN : (fftN / 2);
    int64_t perBatchComplexBytes = fftPointCount * sizeof(float) * 2;

    tiling.workspaceOffsets[0] = 0;
    tiling.workspaceOffsets[1] = perBatchComplexBytes * batches;
    tiling.workspaceOffsets[2] = 0;
    tiling.workspaceOffsets[3] = 0;
    tiling.workspaceOffsets[4] = 0;

    return ACL_SUCCESS;
}

// 宿主异常边界（issue #522）：入口内的 O(n)/O(n^2) 宿主矩阵分配（twiddle/
// DFT 矩阵 std::vector）失败会抛 std::bad_alloc，穿透 extern "C" 边界导致
// std::terminate，调用方拿不到任何错误码；n 上界（issue #140）只缩小概率
// 不消除路径，实际主体实现移入 Inner 函数，由 C ABI 薄包装统一捕获翻译为
// ACL_ERROR_INTERNAL_ERROR，使 ":171 上界防护注释"的目标真正成立。
// 入口主体按阶段拆分为三个 static 阶段函数（校验/构表/设备阶段），
// 规模收敛到超大函数阈值内，各阶段口径与拆分前逐行一致

// 参数域校验（各校验口径与原入口一致）：null -> norm（issue #89）->
// isForward（issue #240）-> n 域（issue #140）-> batches 域（issue #226）
static aclError ValidateRfft1DFftParams(
    const float* x, const float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前版本仅支持 norm=0（BACKWARD，无缩放）；norm!=0 显式报错而非静默忽略（issue #89）
    if (norm != 0) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: norm=" << norm << " is not supported (only 0=BACKWARD in this version)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 契约统一（issue #240，对齐 plan 层 R2C=FORWARD 语义）：R2C 语义上
    // 恒为正向，仅接受 1；原 0/1 域校验放行了语义非法的 0
    if (isForward != 1) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: isForward=" << isForward
                  << " invalid (R2C is always forward; expected 1)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n 域校验（issue #140）：与 #130 修复的 aclfftFft1DC2C 口径一致，n ∈ (0, 2^27]。
    // 上界用于控制 O(n) 宿主 twiddle 分配规模（内存水位）；分配失败路径的异常
    // 穿透防护由入口 try/catch 统一兜底（issue #522）；下界防止 n=0 直通
    // tiling 推导启动内核。
    if (n == 0 || n > (1u << 27)) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: n=" << n << " out of range (0, " << (1u << 27) << "]" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches==0 拒绝（issue #226，补齐 arch35 对 arch32 #188 同款守卫的遗漏）：
    // batches=0 时输入尺寸为 0，0 字节拷贝与空内核启动返回"成功"但输出缓冲未写入
    if (batches == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: batches=0 is not supported" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // batches 上界拒绝（issue #655，对齐 fft1_d_c2c.cpp #324 同族口径）：超界
    // batches 会走完宿主 DFT/twiddle 构表与超量 aclrtMalloc 失败路径才失败，
    // 先拒绝快返；与同族 batches > INT32_MAX 显式拒绝拓扑对齐，防后续 tiling
    // 字段改动引入真截断
    if (batches > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: batches=" << batches << " exceeds INT32_MAX" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

// 宿主矩阵表构建：逐级 DFT/twiddle 拼表 + 偶 n 的后处理表；radix/M 直接取自
// tilingData（issue #233：原 tempN 中间变量仅写不读，与前一分解作用域的
// 同名实参变量易混淆，已删除）
static void BuildHostTables(const Rfft1DFftTilingData& tilingData, bool isOddN, int64_t fftN,
                            std::vector<float>& allDftMatrices, std::vector<float>& allTwiddleFactors,
                            std::vector<float>& twPostProcess)
{
    for (int32_t s = 0; s < tilingData.radixListLen; s++) {
        int32_t radix = tilingData.radix_arr[s];
        int64_t M = tilingData.M_arr[s];

        auto dftMat = GenerateDftMatrixHost(radix);
        auto twMat = GenerateTwiddleFactorsHost(radix, M);

        allDftMatrices.insert(allDftMatrices.end(), dftMat.begin(), dftMat.end());
        allTwiddleFactors.insert(allTwiddleFactors.end(), twMat.begin(), twMat.end());
    }

    if (!isOddN) {
        twPostProcess = GenerateTwPostProcess(fftN);
    }
}

// 设备阶段聚合：分配/守卫、宿主表 H2D 拷贝、内核启动、同步与 D2H 拷回必须
// 同函数完成——unique_ptr 守卫保证任一步 CHECK_ACL 失败时已分配资源随栈
// 展开释放；H2D 拷贝独立成函数仅为规模收敛，语义与拆分前逐行一致
static aclError CopyTablesToDevice(void* dev_input, void* dev_dft_matrix, void* dev_tw_matrix, void* dev_tw_post,
                                   const float* x, size_t inputSize, size_t dftMatrixSize, size_t twSize,
                                   const std::vector<float>& allDftMatrices, const std::vector<float>& allTwiddleFactors,
                                   const std::vector<float>& twPostProcess, size_t twPostSize)
{
    CHECK_ACL(aclrtMemcpy(dev_input, inputSize, x, inputSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(
        aclrtMemcpy(dev_dft_matrix, dftMatrixSize, allDftMatrices.data(), dftMatrixSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dev_tw_matrix, twSize, allTwiddleFactors.data(), twSize, ACL_MEMCPY_HOST_TO_DEVICE));
    if (twPostSize > 0) {
        CHECK_ACL(aclrtMemcpy(dev_tw_post, twPostSize, twPostProcess.data(), twPostSize, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return ACL_SUCCESS;
}

static aclError RunRfft1DFftDevice(
    float* x, float* y, void* stream, uint32_t coreNum, uint32_t n, uint32_t batches,
    const Rfft1DFftTilingData& tilingData, const std::vector<float>& allDftMatrices,
    const std::vector<float>& allTwiddleFactors, const std::vector<float>& twPostProcess)
{
    const size_t inputSize = rfft1_d::InputSize(n, batches);
    const size_t outputSize = rfft1_d::OutputSize(n, batches);
    const size_t dftMatrixSize = allDftMatrices.size() * sizeof(float);
    const size_t twSize = allTwiddleFactors.size() * sizeof(float);
    const size_t twPostSize = twPostProcess.size() * sizeof(float);

    const size_t workspaceSize = rfft1_d::FftWorkspaceSize(n, batches);
    const size_t tilingSize = sizeof(Rfft1DFftTilingData);

    void* dev_input = nullptr;
    void* dev_output = nullptr;
    void* dev_dft_matrix = nullptr;
    void* dev_tw_matrix = nullptr;
    void* dev_tw_post = nullptr;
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
    CHECK_ACL(aclrtMalloc(&dev_tw_post, twPostSize > 0 ? twPostSize : 32, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tw_post_guard(dev_tw_post);
    CHECK_ACL(aclrtMalloc(&dev_workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_ws_guard(dev_workspace);
    CHECK_ACL(aclrtMalloc(&dev_tiling, tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::unique_ptr<void, AclrtFreeDeleter> d_tiling_guard(dev_tiling);

    CHECK_ACL(CopyTablesToDevice(dev_input, dev_dft_matrix, dev_tw_matrix, dev_tw_post, x, inputSize, dftMatrixSize,
                                 twSize, allDftMatrices, allTwiddleFactors, twPostProcess, twPostSize));

    // radix_list 死代码移除（issue #149）：内核仅从 tiling_buf 读取 radix 信息，
    // radix_list 参数从未被解引用，不再分配/构表/H2D 拷贝，传 nullptr 占位
    CHECK_ACL(aclrtMemcpy(dev_tiling, tilingSize, &tilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    fft_r2c_multi_core<<<coreNum, nullptr, stream>>>(
        (__gm__ float *)dev_input,
        (__gm__ float *)dev_dft_matrix,
        (__gm__ float *)dev_tw_matrix,
        (__gm__ float *)dev_tw_post,
        nullptr,  // radix_list：内核不消费（issue #149），传 nullptr 占位
        (__gm__ float *)dev_output,
        (__gm__ float *)dev_workspace,
        (__gm__ uint8_t *)dev_tiling
    );

    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(y, outputSize, dev_output, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));

    return ACL_SUCCESS;
}

static aclError AclfftRfft1DFftInner(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateRfft1DFftParams(x, y, n, norm, batches, isForward));
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // 平台管理器实例判空（issue #497，同 #468-#472 口径）：实例为空返回内部错误码
    // 而非解引用崩溃；coreNum == 0 的既有兜底保持不变
    if (ascendcPlatform == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
    uint32_t coreNum = ascendcPlatform->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    int32_t isInverse = 1 - isForward;
    int64_t fftN = static_cast<int64_t>(n);

    Rfft1DFftTilingData tilingData = {};
    if (SetTilingData(tilingData, fftN, isInverse, batches) != ACL_SUCCESS) {
        // 质因子不支持：按能力不支持返回参数错误，exec 层翻译为 NOT_IMPLEMENTED（issue #97）
        return ACL_ERROR_INVALID_PARAM;
    }

    std::vector<float> allDftMatrices;
    std::vector<float> allTwiddleFactors;
    std::vector<float> twPostProcess;
    bool isOddN = (fftN % 2 != 0);
    BuildHostTables(tilingData, isOddN, fftN, allDftMatrices, allTwiddleFactors, twPostProcess);

    CHECK_ACL(RunRfft1DFftDevice(x, y, stream, coreNum, n, batches, tilingData, allDftMatrices, allTwiddleFactors,
                                 twPostProcess));

    return ACL_SUCCESS;
}

extern "C" aclError aclfftRfft1DFft(
    float* x, float* y, uint32_t n, int32_t norm, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftRfft1DFftInner(x, y, n, norm, batches, isForward, stream);
    } catch (const std::bad_alloc &e) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception &e) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftRfft1DFft: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
