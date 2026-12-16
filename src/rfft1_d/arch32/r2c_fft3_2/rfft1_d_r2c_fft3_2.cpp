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
#include "rfft1_d_r2c_fft3_2_tilingdata.h"
#include "rfft1_d_r2c_fft3_2_kernel.h"
#include "../rfft1_d_r2c_host_common.h"
#include <complex>
#include <cmath>
#include <exception>
#include <new>

namespace RfftHost = Rfft1DR2CCommonHost;
constexpr int TILE_LENGTH = RfftHost::TILE_LENGTH;

static aclError AclfftRfft1DR2CFft32Inner(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    if (x == nullptr || y == nullptr) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft32: input/output pointer is null" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // n==0/batches==0 与 batch*(n+2) 上界门禁（issue #239，防直连绕过 exec 层）；
    // isForward 契约校验（issue #284）同入口下沉
    CHECK_ACL(RfftHost::ValidateR2CPowerOfTwoEntry("aclfftRfft1DR2CFft32", n, batches, isForward));
    // _n2 = n1*n2/128 (n < 1024 时为 0 触发 startIdx/_n2 除零) 且 blockN=2621440/n
    // (n > 2097152 超 FFT_3_2 档位并在 2^22 起截断为 0 静默返回)，直连入口收口至 [1024, 2097152]
    constexpr uint32_t kMinFft3N = 1024u;
    constexpr uint32_t kMaxFft32N = 2097152u;
    if (n < kMinFft3N || n > kMaxFft32N) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft32: n=" << n << " is not supported (1024 <= n <= 2097152)"
                  << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    // isForward 死形参删除（issue #284）：校验已在 ValidateR2CPowerOfTwoEntry 统一完成
    // 发射状态消费（issue #715）：launch 回调透传内核发射错误码，失败不再退化为同步期笼统失败码
    return RfftHost::RunFft3<Rfft1DR2CFftTilingData>(
        x, y, n, batches, stream, [](uint32_t coreNum, void* stream, RfftHost::DeviceBuffers& dev) -> aclError {
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            Rfft1DR2CFft32Kernel::fft3_2_r2c<<<coreNum, nullptr, stream>>>(
                (__gm__ uint8_t*)dev.input.get(), (__gm__ uint8_t*)dev.output.get(),
                (__gm__ uint8_t*)dev.workspace.get(), (__gm__ uint8_t*)dev.twiddle.get(),
                (__gm__ uint8_t*)dev.gather.get(), (__gm__ uint8_t*)dev.tiling.get());
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        });
}

extern "C" aclError aclfftRfft1DR2CFft32(float* x, float* y, uint32_t n, uint32_t batches, int isForward, void* stream)
{
    try {
        return AclfftRfft1DR2CFft32Inner(x, y, n, batches, isForward, stream);
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft32: host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft32: unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] aclfftRfft1DR2CFft32: unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}
