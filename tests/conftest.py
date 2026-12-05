# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""pytest 公共配置：在任何测试模块导入 torch 之前固定 torch_npu 的后端加载行为。"""

import os

# 装有 torch_npu 但后端扩展不可加载的环境里，import torch 会在收集期直接抛
# "Failed to load the backend extension: torch_npu"；仓内其余调用点（build.sh、test_common.h、
# 各 CLI 用例）都已设置该变量，这里在测试进程入口统一兜底，子进程通过继承环境变量一并生效
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
