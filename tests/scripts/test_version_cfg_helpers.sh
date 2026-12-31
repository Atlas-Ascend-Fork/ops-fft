#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../scripts/package/common/sh/version_cfg.inc
source "${repo_root}/scripts/package/common/sh/version_cfg.inc"
# shellcheck source=../../scripts/package/common/sh/common_func_v2.inc
source "${repo_root}/scripts/package/common/sh/common_func_v2.inc"

# issue #823: odd remaining arguments must return instead of spinning on shift 2.
out1=""
__index_list_by_cut "a b c" 0 out1 1
[[ "${out1}" == "a" ]]
out2=""
__index_list "a b c" 0 out2 1
[[ "${out2}" == "a" ]]
out3=""
__index_list_by_cut "a b c" 0 out3 2 out4
[[ "${out3}" == "a" && "${out4}" == "c" ]]

# issue #823: directory paths containing spaces must survive indirect assignment.
dir="/tmp/version cfg dir"
get_version_cfg_path out_path "${dir}"
[[ "${out_path}" == "${dir}/version.cfg" ]]
get_version_cfg_new_path out_new_path "${dir}"
[[ "${out_new_path}" == "${dir}/version.cfg.new" ]]

# multi-token values must survive indirect assignment without eval word-splitting.
cfg_line=""
parse_cfg_line cfg_line "ops_fft_running_version=[1.0:1.0]"
[[ ${cfg_line} == 'ops_fft running [1.0:1.0]' ]]

vers=""
unpack_versions vers "[1.79:CANN-1.79][1.80:CANN-1.80]"
[[ ${vers} == '1.79:CANN-1.79 1.80:CANN-1.80' ]]

tmp_dir=$(mktemp -d)
cleanup_tmp_dir() {
    rm -rf -- "${tmp_dir}"
}
trap cleanup_tmp_dir EXIT
cat > "${tmp_dir}/version.cfg" <<'EOF'
# version: 1.0
runtime_running_version=[1.80:CANN-1.80]
compiler_running_version=[1.80:CANN-1.80]
runtime_installed_version=[1.79:CANN-1.79][1.80:CANN-1.80]
compiler_installed_version=[1.79:CANN-1.79][1.80:CANN-1.80]
EOF

inst_vers=""
get_installed_package_versions inst_vers "${tmp_dir}" "runtime"
[[ ${inst_vers} == '1.80:CANN-1.80 1.79:CANN-1.79' ]]

run_pkgs=""
get_running_packages run_pkgs "${tmp_dir}"
[[ ${run_pkgs} == 'runtime compiler' ]]

ver_pkgs=""
get_installed_packages_by_version_version_dir ver_pkgs "${tmp_dir}" "1.80" "CANN-1.80"
[[ ${ver_pkgs} == 'runtime compiler' ]]

inst_pkgs=""
get_installed_packages inst_pkgs "${tmp_dir}"
[[ ${inst_pkgs} == 'runtime compiler' ]]

echo "test_version_cfg_helpers: PASS"
