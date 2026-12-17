# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftIrfft1DFft（Ascend950 arch35 C2R 入口）的参数守卫链：
# 空指针、norm!=0（#91）、isForward!=0（#240）、n 域（#140）、batches==0（#226，
# 补齐 arch35 对 arch32 #188 同款守卫的遗漏）、batches>INT32_MAX（#655）。
# 这些守卫此前无任何宿主回归：全仓 tests/ 对该源文件零编译覆盖（test_exec_1d_*
# 仅把它当桩符号），设备侧 irfft1_d_test_arch35.cpp 只有数值用例；守卫丢失时
# batches=0 会走「0 字节拷贝 + 空内核启动返回成功但输出未写入」的 #226 原形态。
# 这里编译真实源文件（仅桩掉设备发射函数与 acl/平台依赖），注入各非法参数形态，
# 断言入口一律返回 ACL_ERROR_INVALID_PARAM(100000)。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/irfft1_d/arch35/fft/irfft1_d_fft.cpp"

grep -q 'if (batches == 0)' "$source_file"
grep -q 'numeric_limits<int32_t>::max()' "$source_file"

for tool in g++ python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'test_irfft1d_arch35_fft_guard: SKIP (%s required)\n' "$tool"
        exit 0
    fi
done

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform" "$tmp_dir/stubs/platform" \
    "$tmp_dir/stubs/log" "$tmp_dir/stubs/kernel_tiling" "$tmp_dir/stubs/lib/matrix/matmul"

cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline int g_malloc_calls = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) {
    ++g_malloc_calls;
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void** addr) {
    *addr = reinterpret_cast<void*>(0x1);
    return ACL_SUCCESS;
}
EOF

cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    uint32_t GetCoreNumAic() { return 2; }
    uint32_t GetCoreNumAiv() { return 4; }
};
}
EOF

for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h irfft1_d_fft_kernel.h; do
    printf '#pragma once\n' > "$tmp_dir/stubs/$h"
done

# 真实源文件 → 宿主 TU：仅做两处去设备化（include 路径归一 + 设备发射函数体替换），
# 守卫链、构表、tiling、异常边界全部保持真实实现。
python3 - "$source_file" "$tmp_dir/host_tu.cpp" <<'PY'
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
text = text.replace('#include "../irfft1_d.h"', '#include "irfft1_d.h"')
pattern = re.compile(r"static aclError RunIrfft1DFftDevice\(.*?\n\}\n", re.DOTALL)
stub_fn = (
    "static aclError RunIrfft1DFftDevice(const float*, float*, void*, uint32_t, uint32_t,"
    " uint32_t, const Irfft1DfftTilingData&, const std::vector<float>&,"
    " const std::vector<float>&) {\n    return ACL_SUCCESS;\n}\n"
)
patched, count = pattern.subn(stub_fn, text, count=1)
assert count == 1, "RunIrfft1DFftDevice pattern did not match"
open(dst, "w", encoding="utf-8").write(patched)
PY

cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include "acl/acl.h"

extern "C" aclError aclfftIrfft1DFft(float* x, float* y, uint32_t n, int32_t norm,
                                     uint32_t batches, int isForward, void* stream);

static float xin[64] = {};
static float yout[64] = {};

int main() {
    if (aclfftIrfft1DFft(nullptr, yout, 8, 0, 1, 0, nullptr) != 100000) return 1;
    if (aclfftIrfft1DFft(xin, nullptr, 8, 0, 1, 0, nullptr) != 100000) return 2;
    if (aclfftIrfft1DFft(xin, yout, 8, 1, 1, 0, nullptr) != 100000) return 3;
    if (aclfftIrfft1DFft(xin, yout, 8, 0, 1, 1, nullptr) != 100000) return 4;
    if (aclfftIrfft1DFft(xin, yout, 0, 0, 1, 0, nullptr) != 100000) return 5;
    if (aclfftIrfft1DFft(xin, yout, (1u << 27) + 1u, 0, 1, 0, nullptr) != 100000) return 6;
    if (aclfftIrfft1DFft(xin, yout, 8, 0, 0, 0, nullptr) != 100000) return 7;
    if (aclfftIrfft1DFft(xin, yout, 8, 0, 0xFFFFFFFFu, 0, nullptr) != 100000) return 8;
    return 0;
}
EOF

g++ -std=c++17 -O2 \
    -I"$tmp_dir/stubs" \
    -I"$repo_root/src/irfft1_d" \
    -I"$repo_root/src/irfft1_d/arch35/fft" \
    -I"$repo_root/src/common/host" \
    -I"$repo_root/src/common/tiling" \
    "$tmp_dir/host_tu.cpp" "$tmp_dir/driver.cpp" \
    -o "$tmp_dir/irfft1d_arch35_guard"

rc=0
"$tmp_dir/irfft1d_arch35_guard" || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: null input pointer not rejected" >&2; exit 1 ;;
    2) echo "FAIL: null output pointer not rejected" >&2; exit 1 ;;
    3) echo "FAIL: norm!=0 not rejected (issue #91)" >&2; exit 1 ;;
    4) echo "FAIL: isForward!=0 not rejected (issue #240)" >&2; exit 1 ;;
    5) echo "FAIL: n=0 not rejected (issue #140)" >&2; exit 1 ;;
    6) echo "FAIL: n>2^27 not rejected (issue #140)" >&2; exit 1 ;;
    7) echo "FAIL: batches=0 not rejected (issue #226)" >&2; exit 1 ;;
    8) echo "FAIL: batches>INT32_MAX not rejected (issue #655)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac

echo "test_irfft1d_arch35_fft_guard: PASS"