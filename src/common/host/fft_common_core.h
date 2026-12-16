/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_COMMON_CORE_H
#define FFT_COMMON_CORE_H

#include <cmath>
#include <cstddef>
#include <vector>
#include <iostream>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>

#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "acl/acl.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fft_matmul_headers.h"
// W 矩阵分块参数单一实现（issue #318）：与设备侧 get_tile 共用
#include "fft_tile_common.h"

constexpr uint32_t DFT_SIZE_MULTIPLIER = 2;
// With no system workspace the arch32 DFT kernels do not access this buffer.
// Reserve one 32-byte data block so aclrtMalloc still receives a nonzero size.
constexpr size_t DFT_MIN_WORKSPACE_BYTES = 32;
static const double INIT_VALUE = 0.;
constexpr double K_PI = 3.14159265358979323846;
constexpr double K_2PI = 2 * K_PI;

// ACL 错误检查宏：失败时返回真实 aclError 而非魔数 1，使导出入口的运行期错误
// 可按 acl 错误码体系判读（issue #93）
#define CHECK_ACL(call)                                                                              \
    do {                                                                                             \
        aclError err = (call);                                                                       \
        if (err != ACL_SUCCESS) {                                                                    \
            std::cerr << "ACL error: " << err << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return err;                                                                              \
        }                                                                                            \
    } while (0)

// 直调内核发射状态读取（issue #715）：aicore 编译器限制 <<<>>> 发射表达式不可作
// 右值，发射必须保持独立语句，无法用 CHECK_ACL 直接包裹；统一口径为发射前由调用方
// (void)FftReadLaunchStatus() 预清线程残留错误（避免误吞历史失败），发射后经
// CHECK_ACL(FftReadLaunchStatus()) 消费发射状态，失败带 [ops-fft] 日志并返回真实
// 发射错误码，调用方不再进入同步/回拷阶段（对齐 ops-blas #1788/#1789 整改口径）。
// 以 inline 函数而非函数式宏承载失败分支（宏内 return 属禁用形态）
inline aclError FftReadLaunchStatus()
{
    aclError status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (status != ACL_SUCCESS) {
        std::cerr << "[ops-fft] kernel launch failed: " << status << std::endl;
    }
    return status;
}

// 设备侧收尾公共助手（issue #715 配套收敛）：同步流 + D2H 回拷输出，供直调发射点
// 所在设备阶段函数以单行调用替代尾部 sync/copy 二段式，收敛触碰函数规模
inline aclError FftSyncCopyOutput(void* stream, void* y, const void* devOutput, size_t outputSize)
{
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(y, outputSize, devOutput, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
    return ACL_SUCCESS;
}

// 自定义删除器，安全处理空指针
struct AclrtFreeDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

// 自定义删除器（host 固定内存），安全处理空指针（issue #223，与 AclrtFreeDeleter 同口径）
struct AclrtFreeHostDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFreeHost(ptr);
        }
    }
};

/* ======================== 宿主矩阵缓存（issue #701，模式照抄 fft1_d_dft.cpp #616 实现） ======================== */

// 缓存状态由调用方自持（各入口文件内 static mutex + map，互不共享），本函数
// 只收敛"查找-构建-登记"流程：命中直接返回；未命中锁外构建（O(n^2) 级数秒最坏
// 开销不阻塞并发调用），构建完成后再加锁登记。条目以 shared_ptr 存活，替换/
// 清空时在途持有者（aclrtMemcpy 期间不持缓存锁）仍安全读取；条目数超限时清空
// 重建，交替多 shape 场景退化为逐次构建（与无缓存行为一致）
template <typename Build>
inline std::shared_ptr<const std::vector<float>> GetOrBuildHostMatrixCached(
    std::mutex& cacheMutex, std::map<uint64_t, std::shared_ptr<const std::vector<float>>>& cache,
    size_t maxEntries, uint64_t key, Build build)
{
    {
        std::lock_guard<std::mutex> lock(cacheMutex);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }
    std::shared_ptr<const std::vector<float>> matrix =
        std::make_shared<const std::vector<float>>(build());
    std::lock_guard<std::mutex> lock(cacheMutex);
    if (cache.size() >= maxEntries) {
        cache.clear();
    }
    cache[key] = matrix;
    return matrix;
}

/* ======================== Mix-radix FFT shared constants ======================== */

constexpr int64_t TWO_MUL = 2;
constexpr int64_t RADIX_ADDR_START = 128;
constexpr int64_t RADIX_ADDR_END = 2;
constexpr int32_t RADIX_LEN_EVEN_NUM = 2;
constexpr int32_t RADIX_LEN_THREE_NUM = 3;
constexpr int32_t RADIX_LEN_FIVE_NUM = 5;
constexpr int32_t RADIX_LEN_FOUR_NUM = 4;
constexpr int32_t ROUND_16 = 16;
constexpr int32_t ROUND_32 = 32;
constexpr int32_t AUXILSIZE = 64;
// AIV 分档阈值（issue #269 更名，原 RADIX_LIST_LEN）：InitAiVSplitWay 以
// 末级 radix 尺寸是否不超过该阈值作为 aivSplitWay=1 的判定条件之一，
// 与"radix 表长度"无关
constexpr int32_t AIV_SPLIT_LAST_RADIX_THRESHOLD = 45;
constexpr int32_t AIVSPLITWAY_TWO = 2;
constexpr int32_t AIVSPLITWAY_THREE = 3;
constexpr int64_t L2_CACHE_MAX_FLOAT_21 = (1 << 21);
constexpr int64_t L2_CACHE_MAX_FLOAT_22 = (1 << 22);
constexpr int64_t EVEN_THRESHOLD = 524288 / 2;
constexpr int64_t L0AB_BUF = 128 * 64;
constexpr int64_t N_FFT_C2C_MAX = 2 * 128 * 128;
constexpr int32_t RADIX_LEN_19683 = 19683;
constexpr int32_t RADIX_LEN_243 = 243;
constexpr int32_t RADIX_LEN_729 = 729;
constexpr int32_t RADIX_LEN_59049 = 59049;
constexpr int32_t RADIX_LEN_177147 = 177147;
constexpr int32_t RADIX_LEN_1594323 = 1594323;
constexpr int32_t RADIX_LEN_129140163 = 129140163;
constexpr int32_t RADIX_LEN_625 = 625;
constexpr int32_t RADIX_LEN_3125 = 3125;
constexpr int32_t RADIX_LEN_15625 = 15625;
constexpr int32_t RADIX_LEN_78125 = 78125;
constexpr int32_t RADIX_LEN_390625 = 390625;
constexpr int32_t RADIX_LEN_2401 = 2401;
constexpr int32_t RADIX_LEN_16807 = 16807;
constexpr int32_t RADIX_LEN_117649 = 117649;
constexpr int32_t RADIX_LEN_76800 = 76800;
constexpr int64_t BIAS_SIZE = 2048;
constexpr int64_t BIASC_SIZE = 4096;

/* ======================== Mix-radix FFT shared functions ======================== */

inline int64_t ROUND_UP(int64_t num, int64_t pad)
{
    // pad>=1 前置条件（issue #269 删除 pad==0 死分支）：原 `pad==0 返回 1` 语义错误
    // （ROUND_UP(n,0) 应为 n）；全部调用点的 pad 来自 getTile 的 tM0/tN0/tK0 或
    // ROUND_16/ROUND_32/TILE_CONST，恒 >=16，分支不可达，删除以免未来误用成陷阱
    return (num + pad - 1) / pad * pad;
}
inline int64_t MIN_(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

inline void getTile(
    int64_t N1, int64_t N2, int64_t stepIndex, int64_t stepLen, int32_t& tileM0, int32_t& tileN0, int32_t& tileK0)
{
    // 收敛为单一实现（issue #318）：原 host 版与设备侧 get_tile
    // （kernel/fft/kernel_utils.h）逐行同构但已漂移（防护/常量两侧不对称），
    // 统一走 fft_tile_common.h 的 FftGetTileParams，W 矩阵布局计算与 kernel
    // 消费口径由同一实现保证
    FftGetTileParams(N1, N2, stepIndex, stepLen, tileM0, tileN0, tileK0);
}

inline std::vector<int64_t> FindTwoRadix(std::vector<int64_t>& factors, int64_t n)
{
    if (n == 0)
        n = 1;
    // 空因子向量防护：InitMixRadixShort 精化循环 erase 后可能传入空向量，
    // 直接取 factors[0] 为越界 UB（fftN 为质数场景，issue #100）
    if (factors.empty()) {
        std::vector<int64_t> rl = {1, n};
        std::sort(rl.begin(), rl.end());
        return rl;
    }
    int64_t n1 = factors[0];
    if (n1 == 0)
        n1 = 1;
    float minRatio = std::max((float)(n / (double)(n1 * n1)), (float)((double)(n1 * n1) / n));
    int64_t minN1 = n1;
    int64_t fLen = (int64_t)factors.size();
    // 全子集枚举上界防护（issue #313）：循环上界改 64 位字面量移位（1 << fLen 在
    // fLen>=31 时为有符号移位 UB）；当前调用方 InitMixRadixShort 受
    // fftN < N_FFT_C2C_MAX(=32768) 门限保护（fLen<=14），一旦门限放宽或函数被
    // 复用于大 n，2^fLen*fLen 的枚举量将使主机侧卡死，超过阈值直接走保守分解
    // （首因子单拆，与未找到更优子集时的返回一致）
    constexpr int64_t FIND_TWO_RADIX_MAX_FACTORS = 20;
    if (fLen > FIND_TWO_RADIX_MAX_FACTORS) {
        std::vector<int64_t> rl = {minN1, n / minN1};
        std::sort(rl.begin(), rl.end());
        return rl;
    }
    for (int64_t i = 0; i < (1LL << fLen); i++) {
        n1 = 1;
        for (int64_t j = 0; j < fLen; j++)
            if ((uint64_t)i & (1LL << j))
                n1 *= factors[j];
        float ratio = std::max((float)(n / (double)(n1 * n1)), (float)((double)(n1 * n1) / n));
        if (ratio < minRatio) {
            minN1 = n1;
            minRatio = ratio;
        }
    }
    std::vector<int64_t> rl = {minN1, n / minN1};
    std::sort(rl.begin(), rl.end());
    return rl;
}

// 混合基分解完整性校验（issue #113/#114）：fftN > 0、radixVec 非空、每级因子满足设备 L1 上下界
// （fftN == 1 仅允许 {1}；fftN > 1 每级须在 [2, 128] 之间）且各因子乘积等于 fftN。
// 不满足时说明 n 含 >128 的质因子或分解退化，内核不支持，调用方应返回 ACL_ERROR_INVALID_PARAM——
// 避免 L1 缓冲区越界（N1 > 128）、非末级 N2 == 1 导致的 AIC/AIV 同步死锁与 W 矩阵布局错配
inline bool IsMixRadixValid(const std::vector<int64_t>& radixVec, int64_t fftN)
{
    if (fftN <= 0 || radixVec.empty()) {
        return false;
    }
    if (fftN == 1) {
        return radixVec.size() == 1 && radixVec[0] == 1;
    }
    int64_t product = 1;
    for (int64_t r : radixVec) {
        if (r < RADIX_ADDR_END || r > RADIX_ADDR_START) {
            return false;
        }
        if (product > fftN / r) {
            return false;
        }
        product *= r;
    }
    return product == fftN;
}

inline void InitMixRadixLong(int64_t fftN, std::vector<int64_t>& radixVec)
{
    struct SpecialRadixEntry {
        int64_t len;
        std::initializer_list<int64_t> radices;
    };
    static const SpecialRadixEntry kSpecialRadices[] = {
        {RADIX_LEN_19683, {27, 9, 81}},
        {RADIX_LEN_243, {27, 9}},
        {RADIX_LEN_729, {27, 27}},
        {RADIX_LEN_59049, {27, 27, 81}},
        {RADIX_LEN_177147, {27, 81, 81}},
        {RADIX_LEN_1594323, {27, 27, 27, 81}},
        {RADIX_LEN_129140163, {27, 27, 27, 81, 81}},
        {RADIX_LEN_625, {25, 25}},
        {RADIX_LEN_3125, {25, 125}},
        {RADIX_LEN_15625, {125, 125}},
        {RADIX_LEN_78125, {25, 25, 125}},
        {RADIX_LEN_390625, {25, 125, 125}},
        {RADIX_LEN_2401, {49, 49}},
        {RADIX_LEN_16807, {7, 49, 49}},
        {RADIX_LEN_117649, {49, 49, 49}},
        {RADIX_LEN_76800, {8, 80, 120}},
    };
    for (const auto& entry : kSpecialRadices) {
        if (fftN == entry.len) {
            radixVec.assign(entry.radices);
            return;
        }
    }
    std::vector<int64_t> radixList;
    int64_t inputLen = fftN;
    for (int64_t r = RADIX_ADDR_START; r >= RADIX_ADDR_END; r--) {
        while (inputLen > 1 && inputLen % r == 0) {
            radixList.push_back(r);
            inputLen /= r;
        }
    }
    std::sort(radixList.begin(), radixList.end());
    radixVec = radixList;
}

inline bool RefineThreeRadix(std::vector<int64_t>& factors, int64_t fftN, std::vector<int64_t>& radixList)
{
    for (size_t i = 0; i < factors.size(); ++i) {
        int64_t t = factors[i];
        if (t < RADIX_ADDR_END || t > RADIX_ADDR_START) {
            continue;
        }
        const auto offset = static_cast<std::vector<int64_t>::difference_type>(i);
        factors.erase(factors.begin() + offset);
        std::vector<int64_t> newRadixList = FindTwoRadix(factors, fftN / t);
        factors.insert(factors.begin() + offset, t);
        if (newRadixList[0] >= RADIX_ADDR_END && newRadixList[1] <= RADIX_ADDR_START) {
            newRadixList.insert(newRadixList.begin(), t);
            radixList = std::move(newRadixList);
            return true;
        }
    }
    return false;
}

inline void InitMixRadixShort(int64_t fftN, std::vector<int64_t>& radixVec)
{
    int64_t n = fftN;
    std::vector<int64_t> radixList;
    if (fftN <= RADIX_ADDR_START) {
        radixList.push_back(fftN);
        radixVec = radixList;
        return;
    }
    std::vector<int64_t> primes;
    std::vector<bool> minp(n + 1, true);
    for (int64_t i = 2; i < n + 1; i++) {
        if (minp[i])
            primes.push_back(i);
        for (int64_t j = i * i; j < n + 1; j += i)
            minp[j] = false;
    }
    std::vector<int64_t> factors;
    for (int64_t p : primes) {
        while (n % p == 0) {
            factors.push_back(p);
            n /= p;
        }
        if (n == 1)
            break;
    }
    radixList = FindTwoRadix(factors, fftN);
    if (radixList[1] > RADIX_ADDR_START && !RefineThreeRadix(factors, fftN, radixList)) {
        InitMixRadixLong(fftN, radixVec);
        return;
    }
    radixVec = radixList;
}

inline int64_t GetTwiddleMatrixLen(int64_t fftN, const std::vector<int64_t>& radixVec)
{
    int64_t n = fftN, dftMatrixLen = 0, n0 = 1;
    int64_t stepLen = (int64_t)radixVec.size();
    for (int64_t s = 0; s < stepLen; s++) {
        int64_t n1 = radixVec[s];
        if (n1 == 0)
            continue;
        int64_t n2 = n / n1 / n0;
        int32_t tM0, tN0, tK0;
        getTile(n1, (n2 > 1) ? n2 : n0, s, stepLen, tM0, tN0, tK0);
        dftMatrixLen += ROUND_UP(TWO_MUL * n1, tM0) * ROUND_UP(TWO_MUL * n1, tK0);
        n0 *= n1;
    }
    return dftMatrixLen;
}

// 末级（s == stepLen-1）W 矩阵三种布局分支（issue #269 合并原 Forward/Inverse
// 两份约 60 行逐字重复时按 nbnc 拆出）：batchLen>1 且末级 radix 小走紧凑布局、
// L0 放得下走分块布局、否则走展开布局
inline void GenWMatrixLastStageForMultiLen(
    int64_t n1, int64_t n0, int32_t tM0, int32_t tN0, int32_t tK0, int64_t batchLen, float* host, double sinSign)
{
    if (batchLen > 1 && (n1 <= AUXILSIZE && n0 <= (int64_t)8)) {
        int64_t lda = TWO_MUL * ROUND_UP(n1, ROUND_16);
        for (int64_t k = 0; k < n1 * n1; k++) {
            int64_t i = k / n1, j = k % n1;
            host[i * lda + j] = cos(-K_2PI / n1 * i * j);
            host[i * lda + ROUND_UP(n1, ROUND_16) + j] = sinSign * sin(-K_2PI / n1 * i * j);
            host[n1 * lda + i * lda + j] = -sinSign * sin(-K_2PI / n1 * i * j);
            host[n1 * lda + i * lda + ROUND_UP(n1, ROUND_16) + j] = cos(-K_2PI / n1 * i * j);
        }
    } else if (L0AB_BUF / (tK0 * tN0) >= 1) {
        int64_t n1Loop = (2 * n1 + tM0 - 1) / tM0;
        int64_t lda = TWO_MUL * ROUND_UP(n1, ROUND_16);
        for (int64_t k = 0; k < n1 * n1; k++) {
            int64_t i = k / n1, j = k % n1;
            int64_t n1Idx = i / (tM0 / 2), n1In = i % (tM0 / 2);
            int64_t n1Act = (n1Idx == n1Loop - 1) ? (2 * n1 - n1Idx * tM0) : tM0;
            host[n1Idx * tM0 * lda + n1In * lda + j] = cos(-K_2PI / n1 * i * j);
            host[n1Idx * tM0 * lda + n1In * lda + ROUND_UP(n1, ROUND_16) + j] = sinSign * sin(-K_2PI / n1 * i * j);
            host[n1Idx * tM0 * lda + n1In * lda + (n1Act / 2) * lda + j] = -sinSign * sin(-K_2PI / n1 * i * j);
            host[n1Idx * tM0 * lda + n1In * lda + (n1Act / 2) * lda + ROUND_UP(n1, ROUND_16) + j] =
                cos(-K_2PI / n1 * i * j);
        }
    } else {
        int64_t lda = TWO_MUL * TWO_MUL * ROUND_UP(n1, ROUND_16);
        for (int64_t k = 0; k < n1 * n1; k++) {
            int64_t i = k / n1, j = k % n1;
            host[i * lda + j] = cos(-K_2PI / n1 * i * j);
            host[i * lda + ROUND_UP(n1, ROUND_16) + j] = sinSign * sin(-K_2PI / n1 * i * j);
            host[i * lda + TWO_MUL * ROUND_UP(n1, ROUND_16) + j] = -sinSign * sin(-K_2PI / n1 * i * j);
            host[i * lda + TWO_MUL * ROUND_UP(n1, ROUND_16) + ROUND_UP(n1, ROUND_16) + j] = cos(-K_2PI / n1 * i * j);
        }
    }
}

// 非末级 W 矩阵布局：host 指针按块推进、n0 累乘（与末级分支互斥）
inline void GenWMatrixNonLastStageForMultiLen(
    int64_t n1, int32_t tM0, int32_t tK0, float*& host, double sinSign, int64_t& n0)
{
    int64_t lda = ROUND_UP(TWO_MUL * n1, tM0);
    for (int64_t k = 0; k < n1 * n1; k++) {
        int64_t i = k / n1, j = k % n1;
        host[i * TWO_MUL * lda + j] = cos(-K_2PI / n1 * i * j);
        host[i * TWO_MUL * lda + n1 + j] = sinSign * sin(-K_2PI / n1 * i * j);
        host[i * TWO_MUL * lda + lda + j] = -sinSign * sin(-K_2PI / n1 * i * j);
        host[i * TWO_MUL * lda + lda + n1 + j] = cos(-K_2PI / n1 * i * j);
    }
    host += ROUND_UP(TWO_MUL * n1, tM0) * ROUND_UP(TWO_MUL * n1, tK0);
    n0 *= n1;
}

// W 矩阵生成单实现（issue #269 合并原 Forward/Inverse 两份逐字重复，仅 4 个
// 三角函数符号不同）：forward 时 sin 项取 -sin(-K_2PI/n1*i*j)，inverse 时取
// +sin(-K_2PI/n1*i*j)，虚部交叉项符号相反，以 sinSign 表达
inline void GenWMatrixForMultiLen(int64_t stepLen, int64_t* radixListPtr, int64_t fftN, float* host, bool forward)
{
    const double sinSign = forward ? -1.0 : 1.0;
    int64_t n0 = 1;
    for (int64_t s = 0; s < stepLen; s++) {
        int64_t n1 = radixListPtr[s];
        if (n1 == 0)
            continue;
        int64_t n2 = fftN / n1 / n0;
        int32_t tM0, tN0, tK0;
        getTile(n1, (n2 > 1) ? n2 : n0, s, stepLen, tM0, tN0, tK0);
        int64_t batchLen = L0AB_BUF * 2 / (tK0 * tN0);
        batchLen += (batchLen == 0);
        if (s == stepLen - 1) {
            GenWMatrixLastStageForMultiLen(n1, n0, tM0, tN0, tK0, batchLen, host, sinSign);
        } else {
            GenWMatrixNonLastStageForMultiLen(n1, tM0, tK0, host, sinSign, n0);
        }
    }
}

// 兼容包装（issue #269）：调用点无需感知方向参数化合并，语义与原两函数逐位等价
inline void GenWMatrixForwardForMultiLen(int64_t stepLen, int64_t* radixListPtr, int64_t fftN, float* host)
{
    GenWMatrixForMultiLen(stepLen, radixListPtr, fftN, host, true);
}

inline void GenWMatrixInverseForMultiLen(int64_t stepLen, int64_t* radixListPtr, int64_t fftN, float* host)
{
    GenWMatrixForMultiLen(stepLen, radixListPtr, fftN, host, false);
}

inline int64_t GetTwMatrixLen(int64_t fftN, const std::vector<int64_t>& radixVec)
{
    int64_t n = fftN, twLen = 0;
    int64_t stepLen = (int64_t)radixVec.size();
    if (stepLen == 1)
        return 0;
    int64_t n0 = 1;
    // 循环上界与 GenTwMatrix 填充、内核消费对齐（issue #283）：tw 布局仅含前
    // stepLen-1 级——末级 n2==1 走内核 combination 分支且不读 tw（nullptr），
    // 原含末级的累加使分配比填充/消费多出末级一块，纯浪费设备内存
    for (int64_t s = 0; s < stepLen - 1; s++) {
        int64_t n1 = radixVec[s];
        if (n1 == 0)
            continue;
        int64_t n2 = n / n1 / n0;
        int32_t tM0, tN0, tK0;
        getTile(n1, (n2 > 1) ? n2 : n0, s, stepLen, tM0, tN0, tK0);
        twLen += TWO_MUL * n1 * ROUND_UP(n2, tN0);
        n0 *= n1;
    }
    return twLen;
}

inline void GenTwMatrix(int64_t fftN, const std::vector<int64_t>& radixVec, float* host)
{
    int64_t stepLen = (int64_t)radixVec.size();
    int64_t n0 = 1;
    for (int64_t s = 0; s < stepLen - 1; s++) {
        int64_t n1 = radixVec[s];
        if (n1 == 0)
            continue;
        int64_t n2 = fftN / n1 / n0;
        int32_t tM0, tN0, tK0;
        getTile(n1, (n2 > 1) ? n2 : n0, s, stepLen, tM0, tN0, tK0);
        for (int64_t k = 0; k < n1 * n2; k++) {
            int64_t i = k / n2, j = k % n2;
            host[i * 2 * tN0 + (j / tN0) * 2 * n1 * tN0 + (j % tN0)] = cos(-K_2PI / (n1 * n2) * i * j);
            host[i * 2 * tN0 + tN0 + (j / tN0) * 2 * n1 * tN0 + (j % tN0)] = sin(-K_2PI / (n1 * n2) * i * j);
        }
        host += 2 * n1 * ROUND_UP(n2, tN0);
        n0 *= n1;
    }
}

inline void InitMixRadixParam(
    int64_t parity, int64_t fftN, int64_t batchSize, std::vector<int64_t>& radixVec, int64_t& wsIn, int64_t& wsOut,
    int64_t& wsSync, int64_t& wsC2c, int64_t& wsAux)
{
    if (fftN == 0)
        fftN = 1;
    int64_t n = fftN, stepLen = (int64_t)radixVec.size();
    int64_t maxFloat = (parity == 0 && fftN <= EVEN_THRESHOLD) ? L2_CACHE_MAX_FLOAT_22 : L2_CACHE_MAX_FLOAT_21;
    int64_t batchPartLen = (maxFloat + fftN - 1) / fftN;
    if (batchPartLen == 0)
        batchPartLen = 1;
    int64_t batchLoop = (batchSize + batchPartLen - 1) / batchPartLen;
    int64_t batchRemain = batchSize % batchPartLen;
    if (batchLoop == 1 && batchRemain > 0)
        batchPartLen = batchRemain;
    if (n > maxFloat * RADIX_LEN_FIVE_NUM)
        batchPartLen = batchSize;
    constexpr int64_t kFloatBytes = static_cast<int64_t>(sizeof(float));
    int64_t tmpWsMax = (stepLen == 1) ? 0 : batchPartLen * 2 * fftN * kFloatBytes;
    int64_t n0 = 1, tmpWsSync = 0;
    for (int64_t s = 0; s < stepLen; s++) {
        int64_t n1 = radixVec[s];
        if (n1 == 0)
            continue;
        int64_t n2 = fftN / n1 / n0;
        int32_t tM0, tN0, tK0;
        getTile(n1, (n2 > 1) ? n2 : n0, s, stepLen, tM0, tN0, tK0);
        int64_t N2p = ROUND_UP(n2, tN0);
        int64_t bLen = L0AB_BUF * 2 / (static_cast<int64_t>(tK0) * tN0);
        bLen += (bLen == 0);
        int64_t tmpNow = 32;
        // s != 0 冗余判断删除（issue #269）：|| 短路后右操作数仅在 s != 0 时求值，
        // 其中 s != 0 恒真
        if (s == 0 || (stepLen >= RADIX_LEN_FOUR_NUM && s < stepLen - RADIX_LEN_EVEN_NUM))
            tmpNow = batchPartLen * n0 * TWO_MUL * n1 * N2p * kFloatBytes;
        if (stepLen >= RADIX_LEN_THREE_NUM && s == stepLen - RADIX_LEN_EVEN_NUM)
            tmpNow = batchPartLen * n0 * TWO_MUL * n1 * tN0 * kFloatBytes;
        if (s == stepLen - 1)
            tmpNow = batchPartLen * TWO_MUL * ROUND_UP(n1, ROUND_16) * ROUND_UP(n0, tN0) * kFloatBytes;
        tmpNow = ROUND_UP(tmpNow, RADIX_ADDR_START);
        int64_t tmpNowSync = static_cast<int64_t>(20) * 2 * bLen * tM0 * tN0 * kFloatBytes;
        tmpWsMax = std::max(tmpNow, tmpWsMax);
        tmpWsSync = std::max(tmpNowSync, tmpWsSync);
        n0 *= n1;
    }
    wsIn = ROUND_UP(TWO_MUL * tmpWsMax, ROUND_32);
    wsOut = ROUND_UP(TWO_MUL * tmpWsMax, ROUND_32);
    wsSync = ROUND_UP(tmpWsSync, ROUND_32);
    wsC2c = ROUND_UP(kFloatBytes * 2 * fftN * batchSize, ROUND_32);
    wsAux = AUXILSIZE;
}

inline int32_t InitAiVSplitWay(int64_t fftN, std::vector<int64_t>& radixVec)
{
    int64_t stepLen = (int64_t)radixVec.size();
    if (stepLen <= 0) {
        return 1;
    }
    int64_t n = fftN;
    int64_t n1 = radixVec[stepLen - 1];
    if (n1 == 0)
        n1 = 1;
    int64_t n0 = n / n1;
    int32_t tM0, tN0, tK0;
    getTile(n1, n0, stepLen - 1, stepLen, tM0, tN0, tK0);
    if (tN0 == 0)
        tN0 = 1;
    if (tK0 == 0)
        tK0 = 1;
    int64_t bLen = L0AB_BUF * 2 / (static_cast<int64_t>(tN0) * tK0);
    bLen += (bLen == 0);
    int32_t aivSplitWay =
        (bLen > 1 && (n1 <= AIV_SPLIT_LAST_RADIX_THRESHOLD || (n1 <= AUXILSIZE && n0 <= (int64_t)8))) ?
            1 :
            ((L0AB_BUF / (static_cast<int64_t>(tK0) * tN0) >= 1) ? AIVSPLITWAY_TWO : AIVSPLITWAY_THREE);
    return aivSplitWay;
}

#endif
