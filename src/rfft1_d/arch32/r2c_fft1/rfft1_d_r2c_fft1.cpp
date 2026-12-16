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
#include "rfft1_d_r2c_fft1_tilingdata.h"
#include "rfft1_d_r2c_fft1_kernel.h"
#include "../rfft1_d_r2c_host_common.h"
#include <complex>
#include <cmath>
#include <exception>
#include <new>

namespace RfftHost = Rfft1DR2CCommonHost;
constexpr int TILE_LENGTH = RfftHost::TILE_LENGTH;

static void GenerateTiling(int n, uint8_t* twiddleBuf, uint8_t* gatherBuf)
{
    if (n <= 0 || twiddleBuf == nullptr || gatherBuf == nullptr) {
        return;
    }
    {
        auto buf = reinterpret_cast<float*>(twiddleBuf);
        RfftHost::GenerateDft<true>(buf, n);
    }
    {
        // 局部 TILE_LENGTH 遮蔽删除（issue #273）：直接使用文件级
        // TILE_LENGTH（RfftHost::TILE_LENGTH），两处当前同值 4096，双定义在
        // 单侧调参时会静默不同步
        auto buf = reinterpret_cast<uint32_t*>(gatherBuf);
        int m = TILE_LENGTH / n;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                buf[j * m + i] = (i * n + j) * sizeof(float);
            }
        }
        buf += TILE_LENGTH * 2;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n + 2; ++j) {
                if (j % 2 == 0) {
                    buf[i * (n + 2) + j] = ((j / 2) * m + i) * sizeof(float);
                } else {
                    buf[i * (n + 2) + j] = ((j / 2 + n / 2 + 1) * m + i) * sizeof(float);
                }
            }
        }
    }
}

static aclError ValidateR2CFft1Entry(const float* x, const float* y, uint32_t n, uint32_t batches, int isForward)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n<2 拒绝（issue #237，n=1 时 GenerateTiling 第二张 gather 表按固定步长写穿
    // host pinned 缓冲约 16KB；exec 分发层已将 n=1 改道 DFT，此处防直连绕过）；
    // 同时覆盖 n==0 与 batches==0 门禁（issue #239，与 exec 层口径一致）
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft1", n, batches, isForward));
    if (n < 2 || n > 128) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: n=" << n << " is not supported (2 <= n <= 128)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

static aclError RunRfft1DR2CFft1Device(
    float* x, float* y, uint32_t coreNum, int64_t fftN, uint32_t batches, void* stream)
{
    int64_t halfN = fftN / 2;
    size_t inputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN) * sizeof(float);
    size_t outputSize = static_cast<size_t>(batches) * static_cast<size_t>(halfN + 1) * sizeof(float) * 2;
    size_t twiddleSize = (fftN * fftN) * 2 * sizeof(float);
    size_t gatherSize = TILE_LENGTH * 4 * sizeof(uint32_t);
    uint32_t tilingSize = sizeof(Rfft1DR2CFftTilingData);

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Rfft1DR2CFftTilingData tilingData{};
    tilingData.N = fftN;
    tilingData.batch = batches;

    // host pinned 缓冲纳入 RAII（issue #223）：任一 CHECK_ACL 早退路径自动释放，
    // 不再依赖函数末尾的显式 aclrtFreeHost（原早退路径会跳过释放造成泄漏）
    RfftHost::HostBuffers host;
    CHECK_ACL(host.Allocate(twiddleSize, gatherSize));
    GenerateTiling(fftN, static_cast<uint8_t*>(host.twiddle.get()), static_cast<uint8_t*>(host.gather.get()));

    RfftHost::DeviceBuffers dev;
    RfftHost::BufferSizes sizes{inputSize, outputSize, 0, twiddleSize, gatherSize, tilingSize, 0};
    CHECK_ACL(dev.Prepare(sizes, x, host.twiddle.get(), host.gather.get(), &tilingData));
    // cube 路径 Fixpipe 每行只写前 N+1 个 float，输出行宽 N+2 中下标 N+1 的 Nyquist
    // 虚部槽位（Im(X[N/2])，实输入恒为 0）无人写入，来自未初始化内存（issue #215，
    // 旧 DFT 路径曾显式写 0）。启动前将输出缓冲清零，保证该槽位确定性为 0。
    CHECK_ACL(aclrtMemset(dev.output.get(), outputSize, 0, outputSize));

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Rfft1DR2CFft1Kernel::fft1_r2c<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t*)dev.input.get(), (__gm__ uint8_t*)dev.output.get(), (__gm__ uint8_t*)dev.twiddle.get(),
        (__gm__ uint8_t*)dev.gather.get(), (__gm__ uint8_t*)dev.tiling.get());
    CHECK_ACL(FftReadLaunchStatus());

    CHECK_ACL(dev.CopyOutput(y, outputSize, stream));

    return ACL_SUCCESS;
}

static aclError AclfftRfft1DR2CFft1Inner(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    CHECK_ACL(ValidateR2CFft1Entry(x, y, n, batches, isForward));
    // 平台管理器实例判空（issue #470）：实例为空时 GetCoreNum 返回 0，统一判 0
    // 返回内部错误码，避免核数哨兵值继续下发 tiling 与核启动
    uint32_t coreNum = RfftHost::GetCoreNum();
    if (coreNum == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }

    return RunRfft1DR2CFft1Device(x, y, coreNum, static_cast<int64_t>(n), batches, stream);
}

extern "C" aclError aclfftRfft1DR2CFft1(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftRfft1DR2CFft1Inner(x, y, n, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft1: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
