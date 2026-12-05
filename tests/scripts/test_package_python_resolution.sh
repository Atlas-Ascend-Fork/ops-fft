#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail

# cpack runs cmake/makeself_built_in.cmake in a separate process that only receives
# CPACK_* variables, so package.py must run through the interpreter resolved at
# configure time (issue #524) instead of a hard-coded "python3", which is absent on
# hosts that only provide "python".

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
package_cmake="${repo_root}/cmake/package.cmake"
packaging_script="${repo_root}/cmake/makeself_built_in.cmake"

grep -qF 'set(CPACK_PROJECT_PYTHON "${OPS_FFT_PYTHON_EXECUTABLE}")' "${package_cmake}" \
    || { echo "package.cmake does not forward the configure-time interpreter:"; grep -n 'CPACK_PROJECT_PYTHON' "${package_cmake}"; exit 1; }
grep -qF 'COMMAND "${CPACK_PROJECT_PYTHON}" "${CPACK_CMAKE_SOURCE_DIR}/scripts/package/package.py"' "${packaging_script}" \
    || { echo "makeself_built_in.cmake does not run package.py with the forwarded interpreter:"; grep -n 'package.py' "${packaging_script}"; exit 1; }

echo "test_package_python_resolution: PASS"
