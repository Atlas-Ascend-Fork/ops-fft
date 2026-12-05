# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Wire the bash regression scripts into pre-commit so the scripts they guard stay covered."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".pre-commit-config.yaml"
BASH_HOOK, HOST_HOOK = "fft-bash-regression-tests", "fft-comparison-host-tests"
MISSING = " is missing from .pre-commit-config.yaml"
# tests/scripts 各回归脚本所守护的文件：改动它们必须触发 bash 回归
GUARDED = ("build.sh", "install_deps.sh", "cmake/makeself_built_in.cmake", "cmake/package.cmake",
           "scripts/package/latest_manager/scripts/manager_func.sh",
           "scripts/package/ops_fft/scripts/install.sh")
# 宿主测试直接读取的文档与合规文件：改动它们必须触发宿主测试
HOST_INPUTS = ("docs/zh/develop/operator_development_guide.md",
               "docs/zh/API_Reference/FFT_Common_Interface.md",
               "Third_Party_Open_Source_Software_Notice",
               "Third_Party_Open_Source_Software_List.yaml")


def hook_field(hook_id, field):
    """Return the raw value of one field of a local hook, or None when the hook is absent."""
    inside = False
    for line in CONFIG.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:") or stripped.startswith("- repo:"):
            inside = stripped == "- id: " + hook_id
        elif inside and stripped.startswith(field + ":"):
            return stripped.split(field + ":", 1)[1].strip()
    return None


def files_not_matching(pattern, paths):
    """Return the paths that do not trigger a hook with the given files regex."""
    unanchored = []
    for path in paths:
        if re.search(pattern, path) is None:
            unanchored.append(path)
    return unanchored


def run_entry(entry, cwd):
    """Run a hook entry from the given directory, taking its script from the repository."""
    command = entry.split()
    resolved = shutil.which(command[0])
    if resolved is None:
        pytest.skip("%s is required to run the hook entry" % command[0])
    command[0] = resolved
    command[-1] = str(ROOT / command[-1])
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)


def test_bash_hook_matches_the_scripts_and_the_files_they_guard():
    pattern = hook_field(BASH_HOOK, "files")

    assert pattern is not None, BASH_HOOK + MISSING
    assert hook_field(BASH_HOOK, "language") == "system"
    assert hook_field(BASH_HOOK, "pass_filenames") == "false"
    scripts = sorted((ROOT / "tests" / "scripts").glob("test_*.sh"))
    assert scripts, "tests/scripts/test_*.sh not found"
    paths = list(GUARDED)
    for path in scripts:
        paths.append(str(path.relative_to(ROOT)))
    unanchored = files_not_matching(pattern, paths)
    assert unanchored == [], "changes to these files do not trigger %s: %s" % (BASH_HOOK, unanchored)


def test_bash_hook_entry_fails_when_a_script_fails(tmp_path):
    entry = hook_field(BASH_HOOK, "entry")

    assert entry is not None, BASH_HOOK + MISSING
    scripts = tmp_path / "tests" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "test_ok.sh").write_text("exit 0\n", encoding="utf-8")
    passing = run_entry(entry, tmp_path)
    (scripts / "test_bad.sh").write_text("echo broken\nexit 1\n", encoding="utf-8")
    failing = run_entry(entry, tmp_path)

    assert (passing.returncode, failing.returncode) == (0, 1), failing.stdout + failing.stderr


def test_bash_hook_entry_passes_on_the_repository():
    entry = hook_field(BASH_HOOK, "entry")

    assert entry is not None, BASH_HOOK + MISSING
    result = run_entry(entry, ROOT)

    assert result.returncode == 0, result.stdout + result.stderr


def test_host_hook_covers_documentation_and_compliance_inputs():
    pattern = hook_field(HOST_HOOK, "files")

    assert pattern is not None, HOST_HOOK + MISSING
    unanchored = files_not_matching(pattern, HOST_INPUTS)
    assert unanchored == [], "changes to these files do not trigger %s: %s" % (HOST_HOOK, unanchored)
