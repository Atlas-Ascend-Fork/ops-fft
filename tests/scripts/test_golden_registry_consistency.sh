# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 算子 golden 数据注册一致性回归：批量比对链路的三个注册点——gen_data.py 的 configs（生成端）、
# compare_data.py 的 configs（比对端）、C++ 用例源码（执行端，tests/CMakeLists.txt 按架构收编进
# all_ops_test）——用例名集合必须两两对齐。错位当前只在设备侧运行期才暴露（#345 的 --cases 机制
# 使 C++ 侧引用缺配置的用例时 loud 失败，但需 NPU + 全量构建才走到）；gen 独有而 compare 缺失的
# 条目则完全无信号（该 golden 永不比对）。本测试把注册漂移检测前移到宿主回归，并钉住
# test_common.h BuildCasesArg 假设的用例名字符集契约（字母/数字/下划线：--cases 逗号拼接、
# {name}_*.bin 文件名拼接均以此为前提）与比对容数的取值合法性（有限非负数）。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

python_bin=${PYTHON:-python3}
if ! command -v "${python_bin}" >/dev/null 2>&1; then
    echo "test_golden_registry_consistency: SKIP (python3 not found)"
    exit 0
fi
if ! TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${python_bin}" -c "import numpy, torch" >/dev/null 2>&1; then
    echo "test_golden_registry_consistency: SKIP (numpy/torch not importable)"
    exit 0
fi

REPO_ROOT="${repo_root}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${python_bin}" - <<'PY_CHECK'
import importlib.util
import math
import os
import re
import sys

NAME_RE = re.compile(r"[A-Za-z0-9_]+")
failures = []


def fail(msg):
    failures.append(msg)


def load_module(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def strip_cpp_comments(text):
    # 注释中的引用不算数：被注释掉/停用的用例行是典型的死注册形态，必须判红
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def cpp_corpus(test_dir):
    chunks = []
    for dir_path, _, file_names in os.walk(test_dir):
        for file_name in file_names:
            if file_name.endswith((".cpp", ".h")):
                with open(os.path.join(dir_path, file_name), encoding="utf-8") as stream:
                    chunks.append(strip_cpp_comments(stream.read()))
    return "\n".join(chunks)


def check_tolerance(case_name, cfg):
    for key in ("atol", "rtol"):
        value = cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            fail(f"{case_name}: tolerance {key} missing or not numeric ({value!r})")
        elif not math.isfinite(value) or value < 0:
            fail(f"{case_name}: tolerance {key} must be finite and >= 0 ({value!r})")


src_root = os.path.join(os.environ["REPO_ROOT"], "src")
ops = sorted(op for op in os.listdir(src_root)
             if os.path.isfile(os.path.join(src_root, op, "tests", op + "_data", "gen_data.py")))
if not ops:
    fail("no operator golden-data registries found under src/*/tests/<op>_data")

for op in ops:
    data_dir = os.path.join(src_root, op, "tests", op + "_data")
    compare_path = os.path.join(data_dir, "compare_data.py")
    if not os.path.isfile(compare_path):
        fail(f"{op}: gen_data.py exists but compare_data.py is missing")
        continue
    gen_configs = load_module(os.path.join(data_dir, "gen_data.py"), "gen_" + op).configs
    compare_configs = load_module(compare_path, "cmp_" + op).configs
    if not isinstance(gen_configs, list) or not all(isinstance(c, dict) for c in gen_configs):
        fail(f"{op}: gen_data.py configs must be a list of dicts")
        continue
    if not isinstance(compare_configs, dict):
        fail(f"{op}: compare_data.py configs must be a dict")
        continue
    gen_names = [cfg.get("name") for cfg in gen_configs]
    if any(name is None for name in gen_names):
        fail(f"{op}: some gen_data.py configs lack a 'name' key")
        gen_names = [name for name in gen_names if isinstance(name, str)]
    if not all(isinstance(name, str) for name in gen_names):
        fail(f"{op}: gen_data.py case names must be strings")
        continue
    if len(set(gen_names)) != len(gen_names):
        dup = sorted({n for n in gen_names if gen_names.count(n) > 1})
        fail(f"{op}: duplicate case names in gen_data.py: {dup}")
    gen_set, cmp_set = set(gen_names), set(compare_configs)
    if gen_set != cmp_set:
        fail(f"{op}: gen/compare registries diverge: "
             f"gen-only={sorted(gen_set - cmp_set)} compare-only={sorted(cmp_set - gen_set)}")
    corpus = cpp_corpus(os.path.join(src_root, op, "tests"))
    for name in sorted(gen_set | cmp_set):
        if not NAME_RE.fullmatch(name):
            fail(f"{op}: case name breaks the [A-Za-z0-9_] contract: {name!r}")
        if f'"{name}"' not in corpus:
            fail(f"{op}: registered case {name!r} is referenced by no C++ test source")
    for name, cfg in compare_configs.items():
        if not isinstance(cfg, dict):
            fail(f"{op}: compare config {name!r} must be a dict")
            continue
        check_tolerance(name, cfg)
        if "expected_count" in cfg:
            count = cfg["expected_count"]
            if type(count) is not int or count <= 0:
                fail(f"{op}/{name}: expected_count must be a positive integer")

if failures:
    print("GOLDEN REGISTRY CONSISTENCY FAIL:")
    for msg in failures:
        print("  -", msg)
    sys.exit(1)
print(f"GOLDEN REGISTRY CONSISTENCY PASS ({len(ops)} operators)")
PY_CHECK
