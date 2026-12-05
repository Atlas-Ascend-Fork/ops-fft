# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the real gen_data.py CLIs from a foreign cwd and check where data files land."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = ["fft1_d", "fft2_d", "rfft1_d", "irfft1_d"]


def first_case_name(script):
    """Return the first case name declared in the generator's configs table."""
    match = re.search(r'"name":\s*"([^"]+)"', script.read_text(encoding="utf-8"))
    assert match, "gen_data.py declares no case"
    return match.group(1)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_generator_writes_data_next_to_the_script(operation, tmp_path):
    # Mirror the real generator and the shared helper into a temporary source layout
    relative = Path("src") / operation / "tests" / (operation + "_data") / "gen_data.py"
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / relative, script)
    helper = Path("src") / "common" / "host" / "test_helper.py"
    (tmp_path / helper).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / helper, tmp_path / helper)
    case = first_case_name(script)
    caller_dir = tmp_path / "elsewhere"
    caller_dir.mkdir()
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    run = subprocess.run(
        [sys.executable, str(script), "--case", case],
        cwd=caller_dir,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    leftovers = []
    for entry in caller_dir.iterdir():
        leftovers.append(entry.name)
    assert leftovers == [], (
        "gen_data.py wrote data into the caller's cwd: %s" % leftovers
    )
    assert (script.parent / (case + "_golden.bin")).is_file()
