# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Repeated --cases names should be compared once in first-seen order."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType

SOURCE = Path(__file__).resolve().parents[2] / "src/common/host/test_helper.py"


def load_case_helper(monkeypatch):
    spec = importlib.util.spec_from_file_location("fft_case_helper", SOURCE)
    helper = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "numpy", ModuleType("numpy"))
        imports.setitem(sys.modules, "torch", ModuleType("torch"))
        spec.loader.exec_module(helper)
    return helper


def test_compare_deduplicates_case_filter(tmp_path, monkeypatch, caplog):
    helper = load_case_helper(monkeypatch)
    caplog.set_level(logging.INFO, logger=helper.logger.name)
    compared = []

    def compare(_directory, name, _atol, _rtol):
        compared.append(name)
        return True

    monkeypatch.setattr(helper, "compare_one", compare)
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "--cases", "batch_c,batch_a,batch_c,unknown,unknown"],
    )
    configs = {name: {"atol": 0, "rtol": 0} for name in ("batch_a", "batch_c")}
    assert helper.compare_main(str(tmp_path), configs) == 1
    assert compared == ["batch_c", "batch_a"]
    assert caplog.text.count("[FAIL] unknown:") == 1
    assert "总测试数=3, 通过=2, 失败=1" in caplog.text
