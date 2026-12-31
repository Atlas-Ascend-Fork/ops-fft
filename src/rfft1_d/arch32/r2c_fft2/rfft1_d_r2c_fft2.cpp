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
#include "fft_tiny_input.h"
#include "rfft1_d_r2c_fft2_tilingdata.h"
#include "rfft1_d_r2c_fft2_kernel.h"
#include "../rfft1_d_r2c_host_common.h"
#include <complex>
#include <cmath>
#include <exception>
#include <new>

namespace RfftHost = Rfft1DR2CCommonHost;
constexpr int TILE_LENGTH = RfftHost::TILE_LENGTH;

static void GenerateTiling(int n, int n1, int n2, int blockNum, uint8_t *twiddleBuf, uint8_t *gatherBuf) {
    if (n <= 0 || n1 <= 0 || n2 <= 0 || blockNum <= 0 || twiddleBuf == nullptr || gatherBuf == nullptr) {
        return;
    }
    static const double pi = acos(-1);
    RfftHost::GenerateTwiddle(reinterpret_cast<float *>(twiddleBuf), n, n1, n2);
    {

        auto buf = reinterpret_cast<float *>(twiddleBuf + static_cast<size_t>(n) * sizeof(float) * 2);
        RfftHost::GenerateDft<>(buf, n1);

        buf += static_cast<size_t>(n1) * static_cast<size_t>(n1) * 3;
        RfftHost::GenerateDft<>(buf, n2);

    }
    int calcN = std::min(n / 2, TILE_LENGTH);
    RfftHost::GenerateGather(gatherBuf, calcN);
}

// 因子分解与乘积回等校验（超大函数拆分，对齐 r2c_fft4 GetFft4Factors 先例）：
// RootCeil 初因子、n2 推导与因子乘积回等（issue #292：非 2 幂 n 的分解乘积
// 不等于 n，如 n=6 得 4*1=4 != 6，按失真结构静默算错，显式拒绝）
static bool GetFft2Factors(uint32_t n, int &n1, int &n2)
{
    int64_t fftN = static_cast<int64_t>(n);
    n1 = RfftHost::RootCeil(fftN, 2);
    if (n1 <= 0) {
        return false;
    }
    n2 = fftN / n1;
    if (n2 <= 0) {
        return false;
    }
    if (static_cast<int64_t>(n1) * n2 != fftN) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: n=" << n << " factors " << n1 << "*" << n2
                  << " do not reproduce n" << std::endl;
        return false;
    }
    return true;
}

static aclError AclfftRfft1DR2CFft2Inner(float *x, float *y, uint32_t n,
                                     uint32_t batches, int isForward, void *stream)
{
    // 输入输出指针校验（对齐 r2c_fft3_1 入口口径）：六个幂次直连入口中
    // fft/fft5/fft3_1/fft3_2 均已自带该防护，fft2/fft4 为遗漏面
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n==0/batches==0 与 batch*(n+2) 上界门禁（issue #239，防直连绕过 exec 层）
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft2", n, batches, isForward));
    // fft2 档位域校验（issue #294）：与 exec 分发层一致（DispatchPowerOfTwoR2C 将
    // (128, 16384] 路由到 fft2，n<=128 走 fft1）。n 超上界时内核 blockN = 2621440/N
    // 截断为 0，i/blockN 除零且 vec/cube 跨核互等死锁；n<=128 直连实测内核挂死
    // （master 即存在，blockN 大于 batch/2 的 warmup 组合）。入口按分发域整体
    // 门禁提前拒绝，内核侧另有 blockN==0 防护双保险
    if (n <= 128 || n > 16384) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: n=" << n
                  << " is not supported (fft2 path supports 128 < n <= 16384)" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // 平台管理器实例判空（issue #470）：实例为空时 GetCoreNum 返回 0，统一判 0
    // 返回内部错误码，避免核数哨兵值继续下发 tiling 与核启动
    uint32_t coreNum = RfftHost::GetCoreNum();
    if (coreNum == 0) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: platform manager init failed" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }

    int64_t fftN = static_cast<int64_t>(n);
    int n1 = 0;
    int n2 = 0;
    if (!GetFft2Factors(n, n1, n2)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // 值初始化（issue #342，对齐 #338/#117 声明点值初始化口径）：整结构 memcpy
    // 下发设备前清零，结构体日后新增无 NSDMI 字段时不携带未初始化栈内存
    Rfft1DR2CFftTilingData tilingData{};
    RfftHost::InitializeTiling<2>(tilingData, fftN, batches, n1, n2);

    size_t inputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN) * sizeof(float);
    size_t outputSize = static_cast<size_t>(batches) * static_cast<size_t>(fftN / 2 + 1) * sizeof(float) * 2;
    size_t twiddleSize =
        static_cast<size_t>(fftN) * 2 * sizeof(float) +
        (static_cast<size_t>(n1) * n1 + static_cast<size_t>(n2) * n2) * 3 * sizeof(float);
    size_t workSize = static_cast<size_t>(fftN) * sizeof(float);
    size_t gatherSize = TILE_LENGTH * 2 * sizeof(uint32_t);

    // host pinned 缓冲纳入 RAII（issue #223）：任一 CHECK_ACL 早退路径自动释放
    RfftHost::HostBuffers host;
    CHECK_ACL(host.Allocate(twiddleSize, gatherSize));
    GenerateTiling(fftN, n1, n2, coreNum, static_cast<uint8_t *>(host.twiddle.get()),
                   static_cast<uint8_t *>(host.gather.get()));

    RfftHost::DeviceBuffers dev;
    RfftHost::BufferSizes sizes{inputSize, outputSize, workSize, twiddleSize, gatherSize, sizeof(tilingData), 0};
    OpsFft::TinyFftInput scaledInput(x, inputSize);
    CHECK_ACL(dev.Prepare(sizes, scaledInput.Data(), host.twiddle.get(), host.gather.get(), &tilingData));

    // 输出缓冲清零（issue #293）：UnPack2 每行只覆盖前 N 个 float，Nyquist 实部由
    // SetValueBatch 补写 +N 槽位，+N+1 槽位（Nyquist 虚部，实输入恒 0）无人写入，
    // 输出含未初始化内存；对齐 fft1 路径 issue #215 的清零口径
    CHECK_ACL(aclrtMemset(dev.output.get(), outputSize, 0, outputSize));

    // 发射状态检查（issue #715）：预清线程残留错误，发射后经 CHECK_ACL(FftReadLaunchStatus()) 消费发射状态
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Rfft1DR2CFft2Kernel::fft2_r2c<<<coreNum, nullptr, stream>>>(
        (__gm__ uint8_t *)dev.input.get(), (__gm__ uint8_t *)dev.output.get(), (__gm__ uint8_t *)dev.workspace.get(),
        (__gm__ uint8_t *)dev.twiddle.get(), (__gm__ uint8_t *)dev.gather.get(), (__gm__ uint8_t *)dev.tiling.get());
    CHECK_ACL(FftReadLaunchStatus());

    CHECK_ACL(RfftHost::CompleteFft(dev, y, outputSize, stream));
    scaledInput.Restore(y, outputSize);
    return ACL_SUCCESS;
}

extern "C" aclError aclfftRfft1DR2CFft2(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftRfft1DR2CFft2Inner(x, y, n, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        // 非 std 派生异常兜底（issue #791，对齐 1de632d r2c_fft4 三段结构）：
        // 非 std 派生异常逃逸时穿透 extern "C" 边界触发 std::terminate 进程崩溃，
        // 统一记录日志并返回 ACL_ERROR_INTERNAL_ERROR
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft2: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
