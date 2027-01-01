# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[2] / 'src/common/host/test_helper.py'
SPEC = importlib.util.spec_from_file_location('fft_helper_under_test', SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_explicit_case_requires_its_golden_file(tmp_path, monkeypatch):
    np.array([42.0], dtype=np.float32).tofile(tmp_path / 'selected_output.bin')
    monkeypatch.setattr(sys, 'argv', ['compare', '--case', 'selected'])
    assert MODULE.compare_main(str(tmp_path), {'selected': {'atol': 0.01, 'rtol': 0.001}}) == 1


def test_explicit_case_with_valid_golden_passes(tmp_path, monkeypatch):
    for side in ('golden', 'output'):
        np.array([42.0], dtype=np.float32).tofile(tmp_path / f'selected_{side}.bin')
    monkeypatch.setattr(sys, 'argv', ['compare', '--case', 'selected'])
    assert MODULE.compare_main(str(tmp_path), {'selected': {'atol': 0.01, 'rtol': 0.001}}) == 0


def test_registry_rejects_nonpositive_element_count(tmp_path):
    bash = shutil.which("bash") or pytest.skip("Bash is required")

    root = Path(__file__).resolve().parents[2]
    scripts = tmp_path / "tests/scripts"
    scripts.mkdir(parents=True)
    source = root / "tests/scripts/test_golden_registry_consistency.sh"
    runner = scripts / source.name
    shutil.copyfile(source, runner)
    case = tmp_path / "src/demo/tests/demo_data"
    case.mkdir(parents=True)
    (case / "gen_data.py").write_text(
        'configs = [{"name": "demo"}]\n', encoding="utf-8"
    )
    (case / "compare_data.py").write_text(
        'configs = {"demo": {"atol": 0, "rtol": 0, "expected_count": 0}}\n',
        encoding="utf-8",
    )
    (case.parent / "demo.cpp").write_text(
        'const char* name = "demo";\n', encoding="utf-8"
    )
    result = subprocess.run(
        [bash, str(runner)], env=dict(os.environ, PYTHON=sys.executable),
        capture_output=True, text=True,
        timeout=20,
    )
    skip_message = "test_golden_registry_consistency: SKIP"
    if result.returncode == 0 and skip_message in result.stdout:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 1, result.stdout + result.stderr
    assert "expected_count must be a positive integer" in result.stdout
