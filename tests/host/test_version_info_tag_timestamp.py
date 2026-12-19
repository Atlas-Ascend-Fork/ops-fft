# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check that version.info receives a timestamp rather than arbitrary tag text."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("tag", "stamp"),
    [
        ("nightly_20261210_123456_release", "20261210_123456"),
        ("nightly_20261210_123456789_release", "20261210_123456789"),
        ("nightly_invalid_timestamp_release", None),
        ("nightly_20261210__release", None),
    ],
)
def test_version_info_tag_timestamp(tmp_path, monkeypatch, tag, stamp):
    monkeypatch.setenv("tagInfo", tag)
    output = tmp_path / "version.info"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/generate_version_info.py"),
            "--output",
            str(output),
            "9.0.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    metadata = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if stamp is None:
        assert re.fullmatch(r"[0-9]{8}_[0-9]{9}", metadata["timestamp"])
    else:
        assert metadata["timestamp"] == stamp


@pytest.mark.parametrize(
    "fields",
    [
        [""],
        ["  "],
        ["9.0.0\nVersion=8.0"],
        ["9.0.0", "runtime", ""],
        ["9.0.0", "runtime", ">=8.0\rversion_dir=other"],
    ],
)
def test_invalid_version_fields_preserve_existing_metadata(tmp_path, fields):
    output = tmp_path / "version.info"
    output.write_bytes(b"Version=8.5.0\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_version_info.py"), "--output", str(output), *fields],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert "single-line" in result.stderr
    assert output.read_bytes() == b"Version=8.5.0\n"
