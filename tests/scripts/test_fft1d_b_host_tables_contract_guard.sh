#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# Verify that the static symbol guard in test_fft1d_b_host_tables_contract.sh
# fails (instead of falling through to SKIP with exit 0) when the source file
# is missing or lacks InitRadixB / SCRATCH_SIZES_B without g++/python3 in PATH.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
target_script="${repo_root}/tests/scripts/test_fft1d_b_host_tables_contract.sh"

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

mkdir -p "$tmp_dir/bin" "$tmp_dir/tests/scripts" "$tmp_dir/src/fft1_d/arch32/fft_b"
cp "$target_script" "$tmp_dir/tests/scripts/test_fft1d_b_host_tables_contract.sh"

bash_bin=$(command -v bash)
for tool in dirname grep; do
    tool_bin=$(command -v "$tool")
    tool_quoted=$(printf '%q' "$tool_bin")
    cat > "$tmp_dir/bin/$tool" <<EOF
#!${bash_bin}
exec ${tool_quoted} "\$@"
EOF
    chmod +x "$tmp_dir/bin/$tool"
done

fake_src="$tmp_dir/src/fft1_d/arch32/fft_b/fft1_d_b.cpp"
copied_script="$tmp_dir/tests/scripts/test_fft1d_b_host_tables_contract.sh"

run_case() {
    local case_name="$1"
    local expect_rc="$2"
    local expect_text="$3"
    local out rc=0
    out=$(PATH="$tmp_dir/bin" "$bash_bin" "$copied_script" 2>&1) || rc=$?
    if [[ "$rc" -ne "$expect_rc" ]]; then
        echo "FAIL (${case_name}): expected rc=${expect_rc}, got rc=${rc}; output=${out}" >&2
        exit 1
    fi
    if [[ "$out" != *"$expect_text"* ]]; then
        echo "FAIL (${case_name}): expected '${expect_text}' in output, got: ${out}" >&2
        exit 1
    fi
}

# 1. Empty source file (missing both InitRadixB and SCRATCH_SIZES_B) must fail.
: > "$fake_src"
run_case "empty_source" 1 "FAIL: InitRadixB missing"

# 2. Missing source file must fail instead of skipping.
rm -f "$fake_src"
run_case "missing_source" 1 "FAIL: InitRadixB missing"

# 3. Only SCRATCH_SIZES_B present (missing InitRadixB) must fail.
printf 'SCRATCH_SIZES_B\n' > "$fake_src"
run_case "missing_init_radix_b" 1 "FAIL: InitRadixB missing"

# 4. Only InitRadixB present (missing SCRATCH_SIZES_B) must fail.
printf 'InitRadixB\n' > "$fake_src"
run_case "missing_scratch_sizes_b" 1 "FAIL: SCRATCH_SIZES_B missing"

# 5. Both symbols present without g++/python3 must still SKIP cleanly with exit 0.
printf 'InitRadixB\nSCRATCH_SIZES_B\n' > "$fake_src"
run_case "both_present_skip" 0 "SKIP (g++/python3 required)"

echo "test_fft1d_b_host_tables_contract_guard: PASS"
