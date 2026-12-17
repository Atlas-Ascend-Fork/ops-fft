# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise package binary info merging through its CLI."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/package/common/py/merge_binary_info_config.py"


def _merge(base, update, output):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--base-file", str(base), "--update-file", str(update),
         "--output-file", str(output)],
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("which", ["base", "update"])
@pytest.mark.parametrize("content", [
    '{"FFT": {}, "FFT": {}}',
    '{"FFT": {"binaryList": [1], "binaryList": [2]}}',
])
def test_duplicate_keeps_old_output(tmp_path, which, content):
    base, update, output = tmp_path / "base", tmp_path / "update", tmp_path / "merged"
    base.write_text("{}", encoding="utf-8")
    update.write_text("{}", encoding="utf-8")
    (tmp_path / which).write_text(content, encoding="utf-8")
    output.write_text("previous", encoding="utf-8")
    result = _merge(base, update, output)
    assert result.returncode != 0
    assert "duplicate JSON key" in result.stderr and str(tmp_path / which) in result.stderr
    assert output.read_text(encoding="utf-8") == "previous"


def test_same_key_across_files_is_valid(tmp_path):
    base, update, output = tmp_path / "base", tmp_path / "update", tmp_path / "merged"
    base.write_text('{"FFT": {"binaryList": [1], "version": 1}}', encoding="utf-8")
    update.write_text('{"FFT": {"binaryList": [2], "version": 2}}', encoding="utf-8")
    result = _merge(base, update, output)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8")) == {"FFT": {"binaryList": [1, 2], "version": 2}}
