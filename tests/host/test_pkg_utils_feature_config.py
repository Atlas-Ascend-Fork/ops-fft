# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/package/common/py/utils/pkg_utils.py."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/package/common/py/utils/pkg_utils.py"
SPEC = importlib.util.spec_from_file_location("ops_fft_pkg_utils", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


@pytest.mark.parametrize("bad", ["", "   ", "a;;b", "a;", ";b", {""}, {"a", "  "}])
def test_config_feature_to_set_rejects_empty_or_blank_tokens(bad):
    with pytest.raises(MOD.PackageConfigError, match="empty"):
        MOD.config_feature_to_set(bad)


@pytest.mark.parametrize("bad", ["all", "a;all", "a; all ", {"all"}, {"a", "all"}])
def test_config_feature_to_set_rejects_all_in_string_or_set(bad):
    with pytest.raises(MOD.PackageConfigError, match="all"):
        MOD.config_feature_to_set(bad)


def test_config_feature_to_set_accepts_valid_inputs():
    assert MOD.config_feature_to_set(None) == set()
    assert MOD.config_feature_to_set(set()) == set()
    assert MOD.config_feature_to_set("feat_a; feat_b") == {"feat_a", "feat_b"}
    assert MOD.config_feature_to_set({"feat_a", "feat_b"}) == {"feat_a", "feat_b"}
