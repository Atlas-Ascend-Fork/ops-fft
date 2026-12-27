# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_final_pytest_probe_uses_host_environment_and_propagates_failure(tmp_path):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is required")
    script = Path("scripts/ci/run_host_ut.sh")
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / script, tmp_path / script)
    probe = tmp_path / "python-probe"
    probe.write_text(
        "#!/bin/bash\n"
        '[[ "$*" == "-c import pytest" ]] || exit 11\n'
        '[[ -z "${LD_LIBRARY_PATH+x}" ]] || exit 12\n'
        '[[ "$TORCH_DEVICE_BACKEND_AUTOLOAD" == 0 ]] || exit 13\n'
        "exit 19\n",
        encoding="utf-8",
    )
    probe.chmod(0o755)
    result = subprocess.run(
        [bash, script.as_posix(), "--skip-install"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            CDPATH=".",
            PYTHON="./python-probe",
            LD_LIBRARY_PATH="sdk/lib",
            TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        ),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 19, result.stdout + result.stderr
