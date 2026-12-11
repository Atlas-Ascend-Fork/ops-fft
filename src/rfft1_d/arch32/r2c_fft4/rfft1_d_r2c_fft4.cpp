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
#include <limits>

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

            auto buf = reinterpret_cast<float *>(twiddleBuf + static_cast<uint64_t>(blockNum * l2Blocks + 1) * col * sizeof(float) * 2);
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
    Rfft1DR2CFft4Kernel::fft4_r2c<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t *)dev.input.get(),
        (__gm__ uint8_t *)dev.output.get(),
        (__gm__ uint8_t *)dev.workspace.get(),
        (__gm__ uint8_t *)dev.twiddle.get(),
        (__gm__ uint8_t *)dev.gather.get(),
        (__gm__ uint8_t *)dev.eye.get(),
        (__gm__ uint8_t *)dev.tiling.get()
    );
    return dev.CopyOutput(y, outputSize, stream);
}

extern "C" aclError aclfftRfft1DR2CFft4(float *x, float *y, uint32_t n,
                                     uint32_t batches, int isForward, void *stream)
{
    // n==0/batches==0 与 batch*(n+2) 上界门禁（issue #239，防直连绕过 exec 层）
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft4", n, batches, isForward));
    // FFT_4 档位域收口（issue #652，对齐 Fft31/Fft32 区间门禁口径）：exec 分发层
    // DispatchPowerOfTwoR2C 仅将 (2^21, 2^25] 路由至本档（n ≤ 2^21 走 Fft32、
    // n ≤ 2^25 走 Fft4），跨档 n 直连时 row/col 排布脱离 dispatch 域推导绑定，
    // 显式拒绝
    constexpr uint32_t kMinFft4N = 2097152u;   // FFT_3_2，档位域下界（不含）
    constexpr uint32_t kMaxFft4N = 33554432u;  // FFT_4，档位域上界（含）
    if (n <= kMinFft4N || n > kMaxFft4N) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: n=" << n
                  << " is not supported (2097152 < n <= 33554432)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    int n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    if (!GetFft4Factors(n, n1, n2, n3, n4)) return ACL_ERROR_INVALID_PARAM;
    // 平台管理器实例判空（issue #470）：实例为空时 GetCoreNum 返回 0，统一判 0
    // 返回内部错误码，避免核数哨兵值继续下发 tiling 与核启动
    uint32_t coreNum = RfftHost::GetCoreNum();
    if (coreNum == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft4: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }

    int64_t fftN = static_cast<int64_t>(n);

    int row = n1 * n2;
    int col = n3 * n4;

    int stepN = 128;
    // l2Blocks==0 拒绝（issue #341）：row < stepN 时 twiddle 分块表为空、内核按
    // l2Blocks 寻址越界，显式拒绝而非钳 1 静默放行；原 l2Step==0 检查位于钳 1
    // 之后永不可达（防御意图落空）。当前 fft4 域分解后 row = n1*n2 >= 2^12，
    // 该守卫仅防未来域放宽
    if (row / stepN == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int l2Step = std::min(row / stepN, 4194304 / 2 / col / stepN);
    if (l2Step <= 0) {
        l2Step = 1;
    }
    int l2Blocks = row / stepN / l2Step;

    int64_t halfN = fftN / 2;
    size_t inputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN) * sizeof(float);
    size_t outputSize = static_cast<size_t>(batches) * static_cast<size_t>(halfN + 1) * sizeof(float) * 2;
    size_t twiddleSize =
        static_cast<size_t>(col) * (1 + static_cast<size_t>(coreNum) * static_cast<size_t>(l2Blocks)) * sizeof(float) * 2 +
        (static_cast<size_t>(n1) * n1 + static_cast<size_t>(n3) * n3) * sizeof(float) * 3 +
        (static_cast<size_t>(n2) * n2 * n1 + static_cast<size_t>(n4) * n4 * n3) * sizeof(float) * 3;
    size_t workSize = static_cast<size_t>(fftN) * (static_cast<size_t>(batches) + 2) * sizeof(float);
    size_t gatherSize = TILE_LENGTH * 2 * sizeof(uint32_t);
    size_t eyeSize = 32 * 32 * sizeof(float);
    uint32_t tilingSize = sizeof(Rfft1DR2CFftTilingData);

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Rfft1DR2CFftTilingData tilingData{};
    RfftHost::InitializeTiling<4>(tilingData, fftN, batches, n1, n2, n3, n4);

    // host pinned 缓冲纳入 RAII（issue #223）：twiddle/gather/eye 三块缓冲任一
    // CHECK_ACL 早退路径自动释放
    RfftHost::HostBuffers host;
    CHECK_ACL(host.Allocate(twiddleSize, gatherSize, eyeSize));
    GenerateTiling(fftN, n1, n2, n3, n4, coreNum, static_cast<uint8_t *>(host.twiddle.get()),
                   static_cast<uint8_t *>(host.gather.get()), static_cast<uint8_t *>(host.eye.get()));

    RfftHost::DeviceBuffers dev;
    RfftHost::BufferSizes sizes{inputSize, outputSize, workSize, twiddleSize, gatherSize, tilingSize, eyeSize};
    CHECK_ACL(dev.Prepare(sizes, x, host.twiddle.get(), host.gather.get(), &tilingData, host.eye.get()));

    // 输出缓冲清零（issue #293）：UnPack2 每行只覆盖前 N 个 float，Nyquist 实部由
    // SetValueBatch 补写 +N 槽位，+N+1 槽位（Nyquist 虚部，实输入恒 0）无人写入，
    // 输出含未初始化内存；对齐 fft1 路径 issue #215 的清零口径
    CHECK_ACL(aclrtMemset(dev.output.get(), outputSize, 0, outputSize));

    CHECK_ACL(ExecuteFft4(dev, coreNum, stream, y, outputSize));

    return ACL_SUCCESS;
}
