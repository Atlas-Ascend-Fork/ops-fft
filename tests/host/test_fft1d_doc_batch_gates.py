# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify FFT_1D.md 910B and 950 batch constraints match the real C++ kernel gates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "zh" / "API_Reference" / "FFT_1D.md"

INT32_KERNELS = (
    "src/fft1_d/arch32/fft_mix/fft1_d_mix.cpp",
    "src/rfft1_d/arch32/dft/rfft1_d_dft.cpp",
    "src/rfft1_d/arch32/r2c_fft/rfft1_d_r2c_fft.cpp",
    "src/irfft1_d/arch32/dft/irfft1_d_dft.cpp",
    "src/irfft1_d/arch32/c2r_fft/irfft1_d_c2r_fft.cpp",
    "src/fft1_d/arch35/fft/fft1_d_c2c.cpp",
    "src/fft1_d/arch35/mix/fft1_d_c2c_mix.cpp",
    "src/rfft1_d/arch35/fft/rfft1_d_fft.cpp",
    "src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp",
    "src/irfft1_d/arch35/fft/irfft1_d_fft.cpp",
)


def _kernel_rows(text):
    rows = []
    in_910b_or_950 = False
    for line in text.splitlines():
        if line.startswith("### Ascend 910B") or line.startswith("### Ascend 950"):
            in_910b_or_950 = True
            continue
        if in_910b_or_950 and line.startswith("### 补充说明"):
            break
        if in_910b_or_950 and line.startswith("| ") and not line.startswith(("| 算子 |", "| :---")):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 8:
                rows.append(cells)
    return rows


def test_fft1d_doc_tables_match_cpp_batch_gates():
    text = DOC.read_text(encoding="utf-8")
    assert "batchSize在存储允许范围内应无额外约束" not in text
    assert "C2C FFTB/FFTN/DFT 行的 batch 上限为执行期门禁" not in text

    rows = _kernel_rows(text)
    assert len(rows) == 15, f"Expected 15 kernel rows (10 in 910B + 5 in 950), got {len(rows)}"
    for cells in rows:
        batch_cell = cells[4]
        layout_cell = cells[5]
        assert batch_cell not in ("任意", "多batch"), f"Stale batch cell in row: {cells}"
        assert layout_cell in ("横向", "**纵向**"), f"Invalid layout cell in row: {cells}"

    for rel in INT32_KERNELS:
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "batches == 0" in src and "int32_t>::max()" in src, f"Missing batch gate in {rel}"

    r2c_pow2 = (ROOT / "src/rfft1_d/arch32/rfft1_d_r2c_host_common.h").read_text(encoding="utf-8")
    assert "batches == 0" in r2c_pow2 and "(1ULL << 31)" in r2c_pow2
