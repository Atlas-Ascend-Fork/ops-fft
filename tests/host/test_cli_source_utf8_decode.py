# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Parse a comparison CLI with a non-ASCII comment under an ASCII locale."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "src/fft2_d/tests/fft2_d_data/compare_data.py"
COMMENT = "# 非 ASCII 注释：验证按 UTF-8 解码 CLI 源码\n"
CHILD_SCRIPT = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import test_fft_nan_tolerance_cli as module\n"
    "print(module.first_config_name(Path(sys.argv[2])))\n"
)


def expected_first_config(script):
    """Return the first configs key of a CLI source decoded explicitly as UTF-8."""
    text = script.read_text(encoding="utf-8")
    match = re.search(r'^configs = \{\n\s*"([^"]+)":', text, re.MULTILINE)
    assert match, "compare_data.py declares no config"
    return match.group(1)


def test_first_config_name_decodes_utf8_source_in_c_locale(tmp_path):
    """Parse a CLI copy with a non-ASCII comment under an ASCII preferred encoding."""
    if os.name != "posix":
        pytest.skip("LC_ALL=C only pins a non-UTF-8 locale on POSIX platforms")
    copy = tmp_path / SCRIPT.name
    copy.write_bytes(SCRIPT.read_bytes() + COMMENT.encode("utf-8"))
    env = dict(os.environ, LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    run = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT, str(Path(__file__).parent), str(copy)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip() == expected_first_config(SCRIPT)
