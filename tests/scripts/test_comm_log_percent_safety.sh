# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

# CommLog 诊断输出回归：cilog_* 把参数元组整体交给 cilog_logmsg 做 % 格式化，
# 无参消息含字面 %（被记录的路径、limit.csv 行内容可含 %）或参数与占位符数量
# 不匹配时，格式化抛 TypeError/ValueError，让日志调用本身覆盖正在记录的真实
# 诊断（与 issue #176 同一原则：日志失败不得掩盖真实错误）。本回归驱动
# CommLog 与真实调用点 filelist.print_missing_dir_set，断言始终产出且内容完整。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

if ! command -v python3 >/dev/null 2>&1; then
    echo "SKIP: python3 is required for the CommLog diagnostics regression"
    exit 0
fi

python3 - "${repo_root}" <<'PYEOF'
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

root = Path(sys.argv[1])
py_dir = root / "scripts" / "package" / "common" / "py"


def load_module(name, path, search_locations=None):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=search_locations)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def capture(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


comm_log = load_module("fft_comm_log_under_test", py_dir / "utils" / "comm_log.py")
CommLog = comm_log.CommLog

out = capture(CommLog.cilog_error, 'missing dir info path "100%"')
assert "100%" in out, out

out = capture(CommLog.cilog_warning, "disk usage 50%, keep as is")
assert "50%" in out, out

out = capture(CommLog.cilog_info, "package cmd:%s", "cd /tmp && pack")
assert "package cmd:cd /tmp && pack" in out, out

out = capture(CommLog.cilog_error, "compress package(%s) failed! %s.",
              "pkg.run", "boom output")
assert "compress package(pkg.run) failed! boom output." in out, out

out = capture(CommLog.cilog_error, "only %s", "a", "b")
assert "only %s" in out, out

pkg_name = "fft_packaging_py_under_test"
package = load_module(pkg_name, py_dir / "__init__.py",
                      search_locations=[str(py_dir)])
filelist = load_module(pkg_name + ".filelist", py_dir / "filelist.py")
paths = {"share/info/100%/ops_fft"}
out = capture(filelist.print_missing_dir_set, paths)
assert "100%" in out, out

print("comm_log percent safety: all assertions passed")
PYEOF

echo "test_comm_log_percent_safety: PASS"
