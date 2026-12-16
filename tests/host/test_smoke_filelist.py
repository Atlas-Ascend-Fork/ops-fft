# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("content", [b"", b"\n", b"  \t\r\n\n", b"\nREADME.md\n"])
def test_smoke_requires_at_least_one_changed_path(tmp_path, content):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    paths = tmp_path / "changed files.txt"
    paths.write_bytes(content)
    result = subprocess.run(
        [bash, "scripts/ci/run_smoke.sh", str(paths)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if content.strip():
        assert result.returncode == 0, result.stderr
        assert "reason=none" in result.stdout
    else:
        assert result.returncode == 2, result.stdout + result.stderr
        assert "PR changed-file list is empty" in result.stderr
