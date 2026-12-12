/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_FFT_MATMUL_HEADERS_H
#define OPS_FFT_MATMUL_HEADERS_H

#if __has_include("lib/matrix/matmul/matmul.h") && __has_include("lib/matmul_intf.h")
#include "lib/matrix/matmul/matmul.h"
#include "lib/matmul_intf.h"
#else
#include "adv_api/matmul/matmul.h"
#include "adv_api/matmul_intf.h"
#endif

#endif // OPS_FFT_MATMUL_HEADERS_H
