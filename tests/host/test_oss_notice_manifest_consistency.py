# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the OSS notice and the third-party manifest describing the same software set."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTICE = ROOT / "Third_Party_Open_Source_Software_Notice"
MANIFEST = ROOT / "Third_Party_Open_Source_Software_List.yaml"


def normalize(name):
    """Fold a component name so that spacing and hyphen spelling do not matter."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def notice_components(text):
    """Return the normalized component titles declared by the notice."""
    titles = []
    for line in text.splitlines():
        match = re.match(r"Software:\s*(.+)", line)
        if match:
            titles.append(normalize(match.group(1)))
    return titles


def manifest_components(text):
    """Return the normalized top-level component keys of the manifest."""
    keys = []
    for line in text.splitlines():
        match = re.match(r"([A-Za-z0-9][A-Za-z0-9_.-]*):\s*$", line)
        if match:
            keys.append(normalize(match.group(1)))
    return keys


def test_notice_declares_only_components_listed_in_the_manifest():
    keys = manifest_components(MANIFEST.read_text(encoding="utf-8"))

    unknown = []
    for title in notice_components(NOTICE.read_text(encoding="utf-8")):
        if not any(title.startswith(key) for key in keys):
            unknown.append(title)
    assert unknown == [], "notice declares software missing from the manifest: %s" % unknown


def test_manifest_components_carry_notice_text():
    titles = notice_components(NOTICE.read_text(encoding="utf-8"))

    silent = []
    for key in manifest_components(MANIFEST.read_text(encoding="utf-8")):
        if not any(title.startswith(key) for title in titles):
            silent.append(key)
    assert silent == [], "manifest components without notice text: %s" % silent
