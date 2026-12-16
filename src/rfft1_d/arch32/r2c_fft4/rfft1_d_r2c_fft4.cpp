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
 * PACO FFT — An I/O-Efficient Parallel FFT for Heterogeneous Architectures via a Single Global Exchange and Implementation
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
 * PACO FFT — An I/O-Efficient Parallel FFT for Heterogeneous Architectures via a Single Global Exchange and Implementation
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
#include "rfft1_d_r2c_fft4_tilingdata.h"
#include "rfft1_d_r2c_fft4_kernel.h"
#include "../rfft1_d_r2c_host_common.h"
#include <complex>
#include <cmath>
#include <exception>
#include <limits>
#include <new>

namespace RfftHost = Rfft1DR2CCommonHost;
constexpr int TILE_LENGTH = RfftHost::TILE_LENGTH;

static bool GetFft4Factors(uint32_t n, int &n1, int &n2, int &n3, int &n4)
{
    if (n == 0) return false;
    int64_t fftN = static_cast<int64_t>(n);
    n1 = RfftHost::RootCeil(fftN, 4);
    // nX <= 0 已覆盖 0（issue #614）：恒假子条件 nX == 0 化简，写法对齐 r2c_fft2
    if (n1 <= 0) return false;
    n2 = RfftHost::RootCeil(fftN / n1, 3);
    if (n2 <= 0) return false;
    n3 = RfftHost::RootCeil(fftN / n1 / n2, 2);
    if (n3 <= 0) return false;
    n4 = fftN / n1 / n2 / n3;
    // 因子乘积回等校验（issue #292）：非 2 幂 n 的分解乘积不等于 n，显式拒绝
    if (static_cast<int64_t>(n1) * n2 * n3 * n4 != fftN) return false;
    return n4 > 0;
}

static void GenerateTiling(
    int n, int n1, int n2, int n3, int n4, int blockNum, uint8_t *twiddleBuf, uint8_t *gatherBuf, uint8_t *eyeBuf)
{
    if (n <= 0 || n1 <= 0 || n2 <= 0 || n3 <= 0 || n4 <= 0 || blockNum <= 0 || twiddleBuf == nullptr ||
        gatherBuf == nullptr || eyeBuf == nullptr) {
        return;
    }
    static const double pi = acos(-1);
    int row = n1 * n2;
    int64_t colProduct = static_cast<int64_t>(n3) * n4;
    if (colProduct > std::numeric_limits<int>::max()) {
        return;
    }
    int col = static_cast<int>(colProduct);
    if (col <= 0) {
        return;
    }
    {
        int stepN = 128;
        // l2Blocks==0 守卫（issue #341，入口同款）：row < stepN 时分块表为空，
        // 直接返回不再生成越界布局；原 l2Step==0 检查位于钳 1 之后永不可达
        if (row / stepN == 0) {
            return;
        }
        int l2Step = std::min(row / stepN, 4194304 / 2 / col / stepN);
        if (l2Step <= 0) {
            l2Step = 1;
        }
        int l2Blocks = row / stepN / l2Step;
        RfftHost::GenerateBlockedTwiddle(n, row, col, blockNum, stepN, l2Step, twiddleBuf);
        {

            auto buf = reinterpret_cast<float *>(twiddleBuf +
                static_cast<uint64_t>(blockNum * l2Blocks + 1) * col * sizeof(float) * 2);
            RfftHost::GenerateDft<>(buf, n1);

            buf += n1 * n1 * 3;
            RfftHost::GenerateDftWithTwiddle(buf, n2, n1);

            buf += n2 * n2 * n1 * 3;
            RfftHost::GenerateDft<>(buf, n3);

            buf += n3 * n3 * 3;
            RfftHost::GenerateDftWithTwiddle(buf, n4, n3);
        }
        {
            auto buf = reinterpret_cast<float *>(eyeBuf);
            for (int i = 0; i < 32; ++i) {
                for (int j = 0; j < 32; ++j) {
                    if (i == j) buf[i * 32 + j] = 1;
                    else buf[i * 32 + j] = 0;
                }
            }
        }
    }
    RfftHost::GenerateGather(gatherBuf, TILE_LENGTH);
}

static aclError ExecuteFft4(RfftHost::DeviceBuffers &dev, uint32_t coreNum, void *stream,
                            float *y, size_t outputSize)
{
    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Rfft1DR2CFft4Kernel::fft4_r2c<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t *)dev.input.get(), (__gm__ uint8_t *)dev.output.get(), (__gm__ uint8_t *)dev.workspace.get(),
        (__gm__ uint8_t *)dev.twiddle.get(), (__gm__ uint8_t *)dev.gather.get(), (__gm__ uint8_t *)dev.eye.get(),
        (__gm__ uint8_t *)dev.tiling.get());
    CHECK_ACL(FftReadLaunchStatus());
    return dev.CopyOutput(y, outputSize, stream);
}

static aclError ValidateFft4Entry(uint32_t n, uint32_t batches, int isForward)
{
    // n==0/batches==0 与 batch*(n+2) 上界门禁（issue #239，防直连绕过 exec 层）
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft4", n, batches, isForward));
    constexpr uint32_t kMinFft4N = 2097152u;
    constexpr uint32_t kMaxFft4N = 33554432u;
    if (n <= kMinFft4N || n > kMaxFft4N) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: n=" << n
                  << " is not supported (2097152 < n <= 33554432)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static aclError RunFft4Device(float *x, float *y, uint32_t n, uint32_t batches,
                              int n1, int n2, int n3, int n4, uint32_t coreNum, int l2Blocks, void *stream)
{
    int64_t fftN = static_cast<int64_t>(n);
    int col = n3 * n4;
    int64_t halfN = fftN / 2;
    size_t inputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN) * sizeof(float);
    size_t outputSize = static_cast<size_t>(batches) * static_cast<size_t>(halfN + 1) * sizeof(float) * 2;
    size_t twiddleSize =
        static_cast<size_t>(col) * (1 + static_cast<size_t>(coreNum) * static_cast<size_t>(l2Blocks)) *
            sizeof(float) * 2 +
        (static_cast<size_t>(n1) * n1 + static_cast<size_t>(n3) * n3) * sizeof(float) * 3 +
        (static_cast<size_t>(n2) * n2 * n1 + static_cast<size_t>(n4) * n4 * n3) * sizeof(float) * 3;
    size_t workSize = static_cast<size_t>(fftN) * (static_cast<size_t>(batches) + 2) * sizeof(float);
    size_t gatherSize = TILE_LENGTH * 2 * sizeof(uint32_t);
    size_t eyeSize = 32 * 32 * sizeof(float);
    uint32_t tilingSize = sizeof(Rfft1DR2CFftTilingData);

    Rfft1DR2CFftTilingData tilingData{};
    RfftHost::InitializeTiling<4>(tilingData, fftN, batches, n1, n2, n3, n4);
    RfftHost::HostBuffers host;
    CHECK_ACL(host.Allocate(twiddleSize, gatherSize, eyeSize));
    GenerateTiling(fftN, n1, n2, n3, n4, coreNum, static_cast<uint8_t *>(host.twiddle.get()),
                   static_cast<uint8_t *>(host.gather.get()), static_cast<uint8_t *>(host.eye.get()));

    RfftHost::DeviceBuffers dev;
    RfftHost::BufferSizes sizes{inputSize, outputSize, workSize, twiddleSize, gatherSize, tilingSize, eyeSize};
    CHECK_ACL(dev.Prepare(sizes, x, host.twiddle.get(), host.gather.get(), &tilingData, host.eye.get()));
    CHECK_ACL(aclrtMemset(dev.output.get(), outputSize, 0, outputSize));
    CHECK_ACL(ExecuteFft4(dev, coreNum, stream, y, outputSize));
    return ACL_SUCCESS;
}

static aclError AclfftRfft1DR2CFft4Inner(float *x, float *y, uint32_t n,
                                         uint32_t batches, int isForward, void *stream)
{
    // 输入输出指针校验（对齐 r2c_fft3_1 入口口径）：六个幂次直连入口中
    // fft/fft5/fft3_1/fft3_2 均已自带该防护，fft2/fft4 为遗漏面
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    CHECK_ACL(ValidateFft4Entry(n, batches, isForward));
    int n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    if (!GetFft4Factors(n, n1, n2, n3, n4)) return ACL_ERROR_INVALID_PARAM;
    uint32_t coreNum = RfftHost::GetCoreNum();
    if (coreNum == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }

    int row = n1 * n2;
    int col = n3 * n4;
    int stepN = 128;
    if (row / stepN == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int l2Step = std::min(row / stepN, 4194304 / 2 / col / stepN);
    if (l2Step == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int l2Blocks = row / stepN / l2Step;
    return RunFft4Device(x, y, n, batches, n1, n2, n3, n4, coreNum, l2Blocks, stream);
}

extern "C" aclError aclfftRfft1DR2CFft4(float *x, float *y, uint32_t n,
                                     uint32_t batches, int isForward, void *stream)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    try {
        return AclfftRfft1DR2CFft4Inner(x, y, n, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
