/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * PACO FFT — An I/O-Efficient Parallel FFT for Heterogeneous Architectures via a Single Global Exchange and
 * Implementation
 *
 * Copyright (c) 2026 Shina Guo <fs20091003@163.com>, Yuan Tang <yuantang@fudan.edu.cn>
 * All rights reserved.
 *
 * This software is dual-licensed:
 *   1) Community license: use, modify, and redistribute freely under the
 *      GNU General Public License v3 or later (GPL-3.0-or-later);
 *   2) Commercial license: for closed-source or commercial use / redistribution,
 *      contact the copyright holder for a separate license.
 * You may choose either. Default terms are GPL-3.0-or-later.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This program is free software: you may redistribute it and/or modify it under
 * the terms of the GPL. It is distributed "as is", without warranty.
 * See COPYING-PACO (full GPL) and LICENSE-PACO (commercial terms) at the repo root.
 * Commercial licensing contact: yuantang@fudan.edu.cn
 *
 * -------------------------------------------------------------------------
 * 中文版 (Chinese):
 *
 * PACO FFT — An I/O-Efficient Parallel FFT for Heterogeneous Architectures via a Single Global Exchange and
 * Implementation
 *
 * 本软件采用双重许可（dual licensing）：
 *   1) 社区许可：依据 GNU 通用公共许可证第 3 版或（你选择的）更新版本
 *      （GPL-3.0-or-later）自由使用、修改与再分发；
 *   2) 商业许可：闭源商用 / 再分发请与版权人联系获取单独授权。
 * 二者任选其一。默认条款以 GPL-3.0-or-later 为准。
 *
 * 本程序是自由软件，你可依 GPL 条款重新发布或修改；基于“原样”提供，无担保。
 * 详情见仓库根目录 COPYING-PACO（GPL 全文）与 LICENSE-PACO（商业条款）。
 * 商业授权联系：yuantang@fudan.edu.cn
 */

#include "../rfft1_d.h"
#include "fft_common_core.h"
#include "rfft1_d_r2c_fft5_tilingdata.h"
#include "rfft1_d_r2c_fft5_kernel.h"
#include "../rfft1_d_r2c_host_common.h"
#include <complex>
#include <cmath>
#include <exception>
#include <new>

namespace RfftHost = Rfft1DR2CCommonHost;
constexpr int TILE_LENGTH = RfftHost::TILE_LENGTH;

static bool GetFft5Factors(uint32_t n, int& halfN, int& n1, int& n2, int& n3, int& n4, int& n5)
{
    if (n < 4)
        return false;
    halfN = static_cast<int>(n / 2);
    n1 = RfftHost::RootCeil(halfN, 5);
    // nX <= 0 已覆盖 0（issue #614）：恒假子条件 nX == 0 化简，写法对齐 r2c_fft2
    if (n1 <= 0) return false;
    n2 = RfftHost::RootCeil(halfN / n1, 4);
    if (n2 <= 0) return false;
    n3 = RfftHost::RootCeil(halfN / n1 / n2, 3);
    if (n3 <= 0) return false;
    n4 = RfftHost::RootCeil(halfN / n1 / n2 / n3, 2);
    if (n4 <= 0) return false;
    n5 = halfN / n1 / n2 / n3 / n4;
    // 因子乘积回等校验（issue #292）：非 2 幂 n 的分解乘积不等于 halfN，显式拒绝
    if (static_cast<int64_t>(n1) * n2 * n3 * n4 * n5 != halfN)
        return false;
    return n5 > 0;
}

static void GenerateVectorTwiddle(
    uint32_t n, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4, uint32_t n5, int blockNum, uint8_t* twiddleBuf)
{
    int row = n1 * n2;
    int col = n3 * n4 * n5;
    int stepN = 128;
    int l2Step = 1;
    int l2Blocks = row / stepN / l2Step;
    RfftHost::GenerateBlockedTwiddle(n, row, col, blockNum, stepN, l2Step, twiddleBuf);

    static constexpr uint32_t vectorTileLength = 4096;
    int calcN = std::max<uint32_t>(1, std::min(n / 2, vectorTileLength));
    int vecNum = blockNum * 2;
    const uint64_t prefixBytes = (static_cast<uint64_t>(blockNum) * static_cast<uint64_t>(l2Blocks) + 1ULL) *
                                 static_cast<uint64_t>(col) * sizeof(float) * 2ULL;
    const uint64_t imagBaseBytes = static_cast<uint64_t>(vecNum) * vectorTileLength * sizeof(float);
    for (int blockIdx = 0; blockIdx < vecNum; ++blockIdx) {
        const uint64_t blockOffset = static_cast<uint64_t>(blockIdx) * vectorTileLength * sizeof(float);
        auto twiddleReal = reinterpret_cast<float*>(twiddleBuf + prefixBytes + blockOffset);
        auto twiddleImag = reinterpret_cast<float*>(twiddleBuf + prefixBytes + blockOffset + imagBaseBytes);
        int totalNum = n / 2 / calcN;
        int averageNum = totalNum / vecNum;
        int remainderNum = totalNum % vecNum;
        int64_t startIdx = (static_cast<int64_t>(averageNum) * blockIdx + std::min(blockIdx, remainderNum)) * calcN;
        int64_t calcNum = static_cast<int64_t>(averageNum + (blockIdx < remainderNum)) * calcN;
        (void)calcNum;
        for (int i = 0; i < calcN; ++i) {
            int64_t k = startIdx + i;
            double angle = -2 * acos(-1) * static_cast<double>(k) / (static_cast<double>(n) * 2.0);
            twiddleReal[i] = static_cast<float>(cos(angle) / 2);
            twiddleImag[i] = static_cast<float>(sin(angle) / 2);
        }
    }
}

static void GenerateDftTables(
    uint8_t* twiddleBuf, uint32_t n, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4, uint32_t n5, int blockNum)
{
    int row = n1 * n2;
    int col = n3 * n4 * n5;
    int l2Blocks = row / 128;
    static constexpr uint32_t vectorTileLength = 4096;
    const uint64_t dftOffset = (static_cast<uint64_t>(blockNum) * static_cast<uint64_t>(l2Blocks) + 1ULL) *
                                   static_cast<uint64_t>(col) * sizeof(float) * 2ULL +
                               static_cast<uint64_t>(blockNum) * 2ULL * vectorTileLength * sizeof(float) * 2ULL;
    auto buf = reinterpret_cast<float*>(twiddleBuf + dftOffset);
    RfftHost::GenerateDft<>(buf, n1);
    buf += static_cast<size_t>(n1) * n1 * 3U;
    RfftHost::GenerateDftWithTwiddle(buf, n2, n1);
    buf += static_cast<size_t>(n2) * n2 * n1 * 3U;
    RfftHost::GenerateDft<>(buf, n3);
    buf += static_cast<size_t>(n3) * n3 * 3U;
    RfftHost::GenerateDftWithTwiddle(buf, n4, n3);

    auto genDftWithTwiddle2 = [](float* matrixBuf, int dftN, int m1, int m2, int ifTranspose) {
        if (dftN <= 0 || m1 <= 0 || m2 <= 0)
            return;
        auto curBuf = matrixBuf;
        int64_t m = static_cast<int64_t>(m1) * m2;
        if (ifTranspose)
            std::swap(m1, m2);
        for (int k1 = 0; k1 < m1; ++k1) {
            for (int k2 = 0; k2 < m2; ++k2) {
                int k = ifTranspose ? k2 * m1 + k1 : k1 * m2 + k2;
                RfftHost::GenerateDftTwiddleMatrix(curBuf, dftN, m, k);
                curBuf += dftN * dftN * 3;
            }
        }
    };
    buf += n4 * n4 * n3 * 3;
    genDftWithTwiddle2(buf, n5, n4, n3, 1);
}

static void GenerateTileRotations(
    uint8_t* twiddleBuf, uint32_t n, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4, uint32_t n5, int blockNum)
{
    typedef std::complex<float> C;
    static constexpr uint32_t vectorTileLength = 4096;
    int row = n1 * n2;
    int col = n3 * n4 * n5;
    int l2Blocks = row / 128;
    int calcN = std::max<uint32_t>(1, std::min(n / 2, vectorTileLength));
    int totalNum = n / 2 / calcN;
    uint64_t matFloats =
        (static_cast<uint64_t>(n1) * n1 + static_cast<uint64_t>(n2) * n2 * n1 + static_cast<uint64_t>(n3) * n3 +
         static_cast<uint64_t>(n4) * n4 * n3 + static_cast<uint64_t>(n5) * n5 * n4 * n3) *
        3ULL;
    const uint64_t rotOffset =
        static_cast<uint64_t>(col) * (static_cast<uint64_t>(blockNum) * static_cast<uint64_t>(l2Blocks) + 1ULL) *
            sizeof(float) * 2ULL +
        static_cast<uint64_t>(blockNum) * 2ULL * vectorTileLength * sizeof(float) * 2ULL + matFloats * sizeof(float);
    auto sbuf = reinterpret_cast<float*>(twiddleBuf + rotOffset);
    static const double pi = acos(-1);
    const double denom = static_cast<double>(n) * 2.0;
    for (int j = 0; j < totalNum; ++j) {
        const double angle = pi * static_cast<double>(j) * static_cast<double>(calcN) * 2.0 / denom;
        C wk(cos(angle), -sin(angle));
        sbuf[j] = wk.real();
        sbuf[totalNum + j] = wk.imag();
    }
}

static void GenerateTiling(
    uint32_t n, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4, uint32_t n5, int blockNum, uint8_t* twiddleBuf,
    uint8_t* gatherBuf)
{
    if (n == 0 || n1 == 0 || n2 == 0 || n3 == 0 || n4 == 0 || n5 == 0 || blockNum <= 0 || twiddleBuf == nullptr ||
        gatherBuf == nullptr) {
        return;
    }
    if (static_cast<uint64_t>(n1) * n2 / 128 == 0) {
        return;
    }
    GenerateVectorTwiddle(n, n1, n2, n3, n4, n5, blockNum, twiddleBuf);
    GenerateDftTables(twiddleBuf, n, n1, n2, n3, n4, n5, blockNum);
    GenerateTileRotations(twiddleBuf, n, n1, n2, n3, n4, n5, blockNum);
    RfftHost::GenerateGather(gatherBuf, TILE_LENGTH);
}

static aclError RunRfft1DR2CFft5Device(
    float* x, float* y, uint32_t coreNum, uint32_t n, uint32_t batches, int halfN, int n1, int n2, int n3, int n4,
    int n5, int l2Blocks, void* stream)
{
    const int64_t fftN = static_cast<int64_t>(n);
    const int col = n3 * n4 * n5;
    const size_t inputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN) * sizeof(float);
    const size_t outputSize = static_cast<size_t>(batches) * (static_cast<size_t>(halfN) + 1) * sizeof(float) * 2;
    const size_t twiddleSize =
        static_cast<size_t>(col) * (1 + static_cast<size_t>(coreNum) * static_cast<size_t>(l2Blocks)) * sizeof(float) *
            2 +
        (static_cast<size_t>(coreNum) * 2) * TILE_LENGTH * sizeof(float) * 2 +
        (static_cast<size_t>(n1) * n1 + static_cast<size_t>(n2) * n2 * n1 + static_cast<size_t>(n3) * n3 +
         static_cast<size_t>(n4) * n4 * n3 + static_cast<size_t>(n5) * n5 * n4 * n3) *
            sizeof(float) * 3 +
        static_cast<size_t>(halfN / 2 / std::min<int64_t>(halfN / 2, TILE_LENGTH)) * 2 * sizeof(float);
    const size_t workSize = static_cast<size_t>(halfN) * 4 * sizeof(float);
    const size_t gatherSize = TILE_LENGTH * 2 * sizeof(uint32_t);
    const uint32_t tilingSize = sizeof(Rfft1DR2CFftTilingData);

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Rfft1DR2CFftTilingData tilingData{};
    RfftHost::InitializeTiling<5>(tilingData, fftN, batches, n1, n2, n3, n4, n5);

    // host pinned 缓冲纳入 RAII（issue #223）：任一 CHECK_ACL 早退路径自动释放
    RfftHost::HostBuffers host;
    CHECK_ACL(host.Allocate(twiddleSize, gatherSize));
    GenerateTiling(
        halfN, n1, n2, n3, n4, n5, coreNum, static_cast<uint8_t*>(host.twiddle.get()),
        static_cast<uint8_t*>(host.gather.get()));

    RfftHost::DeviceBuffers dev;
    RfftHost::BufferSizes sizes{inputSize, outputSize, workSize, twiddleSize, gatherSize, tilingSize, 0};
    CHECK_ACL(dev.Prepare(sizes, x, host.twiddle.get(), host.gather.get(), &tilingData));

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Rfft1DR2CFft5Kernel::fft5_r2c<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t*)dev.input.get(), (__gm__ uint8_t*)dev.output.get(), (__gm__ uint8_t*)dev.workspace.get(),
        (__gm__ uint8_t*)dev.twiddle.get(), (__gm__ uint8_t*)dev.gather.get(), (__gm__ uint8_t*)dev.tiling.get());
    CHECK_ACL(FftReadLaunchStatus());

    return RfftHost::CompleteFft(dev, y, outputSize, stream);
}

static aclError AclfftRfft1DR2CFft5Inner(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n==0/batches==0 与 batch*(n+2) 上界门禁（issue #239，防直连绕过 exec 层）
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft5", n, batches, isForward));
    // FFT_5 档位域收口（issue #652，对齐 Fft31/Fft32/Fft4 区间门禁口径）：exec 分发层
    // DispatchPowerOfTwoR2C 仅将 (2^25, 2^29] 路由至本档（n > 2^25 兜底走 Fft5，
    // 2^29 为文档承诺域上界），跨档 n 直连时内核布局脱离 dispatch 域推导绑定，
    // 显式拒绝
    constexpr uint32_t kMinFft5N = 33554432u;  // FFT_4，档位域下界（不含）
    constexpr uint32_t kMaxFft5N = 536870912u; // 2^29，文档承诺域上界（含）
    if (n <= kMinFft5N || n > kMaxFft5N) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: n=" << n
                  << " is not supported (33554432 < n <= 536870912)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    int halfN = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0;
    if (!GetFft5Factors(n, halfN, n1, n2, n3, n4, n5))
        return ACL_ERROR_INVALID_PARAM;
    // 平台管理器实例判空（issue #470）：实例为空时 GetCoreNum 返回 0，统一判 0
    // 返回内部错误码，避免核数哨兵值继续下发 tiling 与核启动
    uint32_t coreNum = RfftHost::GetCoreNum();
    if (coreNum == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }

    const int row = n1 * n2;
    const int stepN = 128;
    if (row / stepN == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int l2Step = 1;
    const int l2Blocks = row / stepN / l2Step;

    return RunRfft1DR2CFft5Device(x, y, coreNum, n, batches, halfN, n1, n2, n3, n4, n5, l2Blocks, stream);
}

extern "C" aclError aclfftRfft1DR2CFft5(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftRfft1DR2CFft5Inner(x, y, n, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft5: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
