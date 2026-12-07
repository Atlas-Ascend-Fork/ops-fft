# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the C2R_1D API example runnable on every SoC the page claims to support."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "zh" / "API_Reference" / "FFT_1D.md"
# 950 的 C2R 只有 FFT 路径（nx > 1024 且 radix==mix、质因子 ⊆ {2,3,5,7}），没有 DFT 兜底；
# 见 src/irfft1_d/arch35/irfft1_d_exec_api.cpp 的分发条件与文档「950 C2R 选核」
C2R_FFT_MIN_NX_950 = 1024


def c2r_example_nfft(text):
    """Return the Nfft declared in the C2R_1D example block of the API page."""
    start = text.index("### C2R_1D")
    # The example fence drifted from ```Cpp to ```cpp (commit d2f31d9 normalized
    # doc fences); match either casing so the check follows the doc content.
    fence = re.search(r"```[Cc]pp", text[start:])
    assert fence, "C2R_1D section has no C++ example block"
    opening = start + fence.start()
    end = text.index("```", opening + len(fence.group(0)))
    block = text[start:end]
    match = re.search(r"int\s+batch\s*=\s*\d+\s*,\s*Nfft\s*=\s*(\d+)", block)
    assert match, "C2R_1D example does not declare Nfft"
    return int(match.group(1))


def test_c2r_example_is_supported_on_ascend950():
    text = DOC.read_text(encoding="utf-8")
    assert "Ascend 950" in text[:600], "API page no longer declares Ascend 950 support"
    nfft = c2r_example_nfft(text)
    assert nfft > C2R_FFT_MIN_NX_950, (
        "C2R_1D example uses Nfft=%d, but Ascend 950 C2R requires nx > %d "
        "and the example would exit with ACLFFT_NOT_IMPLEMENTED"
        % (nfft, C2R_FFT_MIN_NX_950)
    )
