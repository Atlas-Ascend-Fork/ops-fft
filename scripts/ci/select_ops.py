#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Select a small, relevant set of device smoke tests from changed paths."""

import argparse
import logging
import sys
from pathlib import Path, PurePosixPath
from typing import List, Set, Tuple

CI_SELFTEST_OP = "fft1_d"
COMMON_SRC_PREFIXES = ("src/common/",)
# Operator test suites call sibling operators' public APIs, so building one
# suite needs its dependencies linked as well (all_ops_test links every
# enabled operator library). Transitive; e.g. fft1_d -> rfft1_d -> fft1_d.
TEST_DEPS = {
    "fft1_d": ("rfft1_d", "irfft1_d"),
    "fft2_d": ("fft1_d",),
    "irfft1_d": (),
    "rfft1_d": ("fft1_d",),
}
BUILD_TEST_FILES = {
    "tests/CMakeLists.txt",
    "tests/all_tests.cpp.in",
    "tests/test_common.h",
    "tests/test_common.cpp",
}
BUILD_SYSTEM_FILES = {"build.sh", "CMakeLists.txt", "version.cmake"}
BUILD_SYSTEM_PREFIXES = ("cmake/", "include/", "third_party/")
HARMLESS_PREFIXES = ("docs/", "tests/host/", "tests/python/", "tests/scripts/")
HARMLESS_FILES = {"tests/conftest.py"}
HARMLESS_SUFFIXES = (".md", ".yaml", ".txt", ".in")


def discover_ops(root: Path) -> Set[str]:
    src_root = root / "src"
    return {
        path.parent.parent.name
        for path in src_root.glob("*/tests/*_test.h")
        if path.parent.parent.name != "common"
    }


def expand_deps(selected: Set[str], available: Set[str]) -> Set[str]:
    """Add transitively required sibling operators so the test binary links."""
    result = set(selected)
    frontier = list(selected)
    while frontier:
        op = frontier.pop()
        for dep in TEST_DEPS.get(op, ()):
            if dep in available and dep not in result:
                result.add(dep)
                frontier.append(dep)
    return result


def _mapping_ops(paths: List[str]) -> Set[str]:
    result = set()
    for path in paths:
        parts = PurePosixPath(path).parts
        if len(parts) > 2 and parts[0] == "src":
            result.add(parts[1])
    return result


def _normalize_path(path: str) -> str:
    path = path.strip()
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_harmless(path: str) -> bool:
    """Recognized host-only or documentation paths that cannot affect device tests."""
    if path.endswith("CMakeLists.txt"):
        return False
    return (
        path.startswith(HARMLESS_PREFIXES)
        or path in HARMLESS_FILES
        or path.endswith(HARMLESS_SUFFIXES)
    )


def select_ops(paths: List[str], available: Set[str]) -> Tuple[List[str], str]:
    """Return sorted tests and a stable reason: selected, all or none."""
    paths = sorted({_normalize_path(path) for path in paths if _normalize_path(path)})
    if not paths:
        return [], "none"

    if any(path.startswith(COMMON_SRC_PREFIXES) for path in paths):
        return sorted(available), "all"
    selected = _mapping_ops(paths) & available
    ignored = {"common"}
    unknown = sorted(_mapping_ops(paths) - available - ignored)
    if unknown:
        raise ValueError(
            f"no test header for changed operators: {', '.join(unknown)}"
        )

    if any(
        path in BUILD_SYSTEM_FILES or path in BUILD_TEST_FILES
        or path.startswith(BUILD_SYSTEM_PREFIXES)
        for path in paths
    ):
        # Build-system changes affect every operator; keep the full smoke set
        # bounded by its deadlines.
        return sorted(available), "all"
    for path in paths:
        if path.startswith((".gitcode/", "scripts/ci/")):
            if CI_SELFTEST_OP not in available:
                raise ValueError(
                    f"CI self-test operator is unavailable: {CI_SELFTEST_OP}"
                )
            selected.add(CI_SELFTEST_OP)
        elif not _mapping_ops([path]) and not _is_harmless(path):
            return sorted(available), "all"
    if selected:
        return sorted(selected & available), "selected"
    # Fail closed: only recognized host-only/documentation changes may skip the
    # device smoke; every unmatched path keeps the full operator set.
    if all(_is_harmless(path) for path in paths):
        return [], "none"
    return sorted(available), "all"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "filelist", type=Path, help="one repository-relative path per line"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    try:
        paths = args.filelist.read_text(encoding="utf-8").splitlines()
        selected, reason = select_ops(paths, discover_ops(args.root))
    except (OSError, ValueError) as error:
        parser.exit(1, f"[ERROR] {error}\n")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.info("reason=%s", reason)
    logging.info("ops=%s", ",".join(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
