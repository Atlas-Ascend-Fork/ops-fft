# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for manager_refs helpers in manager_func.sh."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/package/latest_manager/scripts/manager_func.sh"


def _run_sh(tmp_path: Path, body: str) -> subprocess.CompletedProcess:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    cmd = f'set -euo pipefail; VAR_PATH="{tmp_path}"; . "{SCRIPT}"; {body}'
    return subprocess.run(
        [bash, "-c", cmd], capture_output=True, text=True, check=False
    )


def test_inc_and_dec_manager_refs_without_pipeline_truncation(tmp_path):
    res = _run_sh(
        tmp_path,
        f'inc_manager_refs "{tmp_path}"; '
        f'inc_manager_refs "{tmp_path}"; '
        f'inc_manager_refs "{tmp_path}"; '
        f'dec_manager_refs "{tmp_path}"; '
        f'cat "{tmp_path}/manager_refs"',
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "2"


def test_inc_recovers_from_empty_file_and_dec_removes_at_zero(tmp_path):
    refs = tmp_path / "manager_refs"
    refs.write_text("", encoding="utf-8")
    res = _run_sh(
        tmp_path,
        f'inc_manager_refs "{tmp_path}"; '
        f'cat "{tmp_path}/manager_refs"; '
        f'dec_manager_refs "{tmp_path}"',
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "1"
    assert not refs.exists()
