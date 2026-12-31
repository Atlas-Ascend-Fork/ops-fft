# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftFft2DDd（Ascend910B arch32 2D C2C 直调入口，fft2_d_dd.cpp）的宿主段契约：
# CalcBatchNumsPerLoop 形状表、InitPQMatrix P/Q 布局（独立 cos/sin oracle，Q=P^T 对称）、
# 校验链（#53 空指针/#193 isForward 值域与 batches==0/#324 batches 上界/#422 fftX、fftY 零值）、
# Inner 编排（#469 平台判空、coreNum==0 兜底、非法形状拒绝、P/Q 布局与尺寸按 fftX/fftY 构建）。
# 此前 tests/ 对该源文件零编译覆盖（test_fft2d_c2c_entry_guard 仅覆盖 exec 分发层）。
# 编译真实源文件（仅替换设备发射函数体 + 桩化 acl/平台依赖），driver 同 TU 直调 static。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft2_d/arch32/dd/fft2_d_dd.cpp"
grep -q 'CalcBatchNumsPerLoop' "$source_file" && grep -q 'numeric_limits<int32_t>::max()' "$source_file"

if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    printf 'test_fft2d_dd_host_contract: SKIP (g++/python3 required)\n'
    exit 0
fi
tmp_dir=$(mktemp -d); trap 'rm -rf -- "$tmp_dir"' EXIT

mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform" "$tmp_dir/stubs/platform" \
    "$tmp_dir/stubs/log" "$tmp_dir/stubs/kernel_tiling" "$tmp_dir/stubs/lib/matrix/matmul"

cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_RT_THREAD_LEVEL = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) { *p = std::malloc(n ? n : 1); return *p ? 0 : 500000; }
inline aclError aclrtFree(void* p) { std::free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return 0; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtGetHardwareSyncAddr(void** a) { *a = reinterpret_cast<void*>(0x1); return 0; }
EOF

cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
inline bool g_platform_null = false; inline uint32_t g_core_num_aic = 2;
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_platform_null) return nullptr;
        static PlatformAscendCManager inst; return &inst;
    }
    uint32_t GetCoreNumAic() { return g_core_num_aic; }
};
}
EOF

cat > "$tmp_dir/stubs/fft2_d_dd_kernel.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
inline int g_dd_launches = 0, g_dd_isForward = -12345;
inline int32_t g_dd_batchNumsPerLoop = -12345;
inline uint32_t g_dd_coreNum = 0, g_dd_fftX = 0, g_dd_fftY = 0, g_dd_batches = 0;
inline size_t g_dd_pSize = 0, g_dd_qSize = 0;
inline float g_dd_pFp = 0, g_dd_qFp = 0;
inline bool g_probe_range = false;
inline int g_status = 0;
EOF

for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h; do printf '#pragma once\n' > "$tmp_dir/stubs/$h"; done

# 真实源文件 → 宿主 TU：include 归一 + RunFft2DDdDevice 定义体替换为捕获桩（前向声明保留）。
python3 - "$source_file" "$tmp_dir/host_tu.cpp" <<'PY'
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
text = text.replace('#include "../../fft2_d.h"', '#include "fft2_d.h"')
pattern = re.compile(r"static aclError RunFft2DDdDevice\(float \*x.*?\n\}\n", re.DOTALL)
matches = list(pattern.finditer(text))
assert len(matches) == 2, f"expected forward declaration + definition, got {len(matches)}"
stub_fn = (
    "static aclError RunFft2DDdDevice(float *x, float *y, void *stream, uint32_t coreNum, uint32_t fftX,\n"
    "    uint32_t fftY, uint32_t batches, int isForward, int32_t batchNumsPerLoop,\n"
    "    const std::vector<float> &pMatrixHost, const std::vector<float> &qMatrixHost) {\n"
    "    (void)x; (void)y; (void)stream; ++g_dd_launches; g_dd_coreNum = coreNum; g_dd_fftX = fftX;\n"
    "    g_dd_fftY = fftY; g_dd_batches = batches; g_dd_isForward = isForward;\n"
    "    g_dd_batchNumsPerLoop = batchNumsPerLoop; g_dd_pSize = pMatrixHost.size(); g_dd_qSize = qMatrixHost.size();\n"
    "    g_dd_pFp = pMatrixHost[2 * (2 * fftX) + 1]; g_dd_qFp = qMatrixHost[2 * (2 * fftY) + 1];\n"
    "    if (g_status != ACL_SUCCESS) return g_status;\n"
    "    if (g_probe_range) {\n"
    "        const size_t size = 2 * fftX * fftY;\n"
    "        for (size_t offset = 0; offset < batches * size; offset += size) {\n"
    "            const float left = x[offset] - x[offset + 2 * fftY];\n"
    "            const float right = x[offset + 2] - x[offset + 2 * fftY + 2];\n"
    "            y[offset + size / 2] = left + right;\n"
    "            y[offset + size / 2 + fftY] = left - right;\n"
    "        }\n"
    "    }\n"
    "    return ACL_SUCCESS;\n}\n"
)
start, end = matches[-1].span()
open(dst, "w", encoding="utf-8").write(text[:start] + stub_fn + text[end:])
PY

cat > "$tmp_dir/driver_main.cpp" <<'EOF'
static float xin[2 * 128 * 128] = {}, yout[2 * 128 * 128] = {};

// For the four-point pattern the two real bins (nx/2, 0) and (nx/2, ny/2)
// reduce to a sum and difference of the same two column transforms.
static bool CheckRange(int nx, int ny, int direction, int exponent)
{
    const size_t size = 2 * nx * ny;
    const float s = std::ldexp(1.0f, exponent);
    std::vector<float> x(2 * size), y(2 * size);
    x[0] = x[2] = s;
    x[2 * ny] = x[2 * ny + 2] = -s;
    x[size] = 1.0f;
    const auto original = x;
    g_probe_range = true;
    if (aclfftFft2DDd(x.data(), y.data(), nx, ny, 2, direction, nullptr) != 0 || x != original) return false;
    // A truly overflowing bin may be infinite but must not contaminate the zero bin.
    if (y[size / 2 + ny] != 0.0f || y[size / 2] != 4.0f * s || y[size + size / 2] != 1.0f) return false;
    g_status = ACL_ERROR_INTERNAL_ERROR;
    y[0] = 1.0f;
    if (aclfftFft2DDd(x.data(), y.data(), nx, ny, 2, direction, nullptr) != g_status || y[0] != 1.0f) return false;
    g_status = ACL_SUCCESS;
    if (aclfftFft2DDd(x.data(), x.data(), nx, ny, 2, direction, nullptr) != 0) return false;
    return x[size / 2 + ny] == 0.0f && x[size / 2] == y[size / 2] && x[size + size / 2] == 1.0f;
}

static bool Near(float a, double b) { return std::fabs(static_cast<double>(a) - b) <= 1e-5; }

static bool CheckMatrix(const std::vector<float> &m, int64_t n, bool forward, bool isP)
{
    if (static_cast<int64_t>(m.size()) != 4 * n * n) {
        return false;
    }
    const double two_pi = 6.283185307179586;
    const double sgn = forward ? -1.0 : 1.0;
    const int64_t W = 2 * n;
    const auto At = [&](int64_t r, int64_t c) { return isP ? m[r * W + c] : m[c * W + r]; };
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double angle = two_pi * static_cast<double>((i * j) % n) / static_cast<double>(n);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            if (!Near(At(2 * i, j), c) || !Near(At(2 * i + 1, j), sgn * s)
                || !Near(At(2 * i, j + n), -sgn * s) || !Near(At(2 * i + 1, j + n), c)) {
                return false;
            }
        }
    }
    return true;
}

int main()
{
    const int32_t xs[] = {128, 128, 128, 64, 64, 64, 32, 32, 32};
    const int32_t ys[] = {128, 64, 32, 128, 64, 32, 128, 64, 32};
    const int32_t exp[] = {1, 1, 2, 1, 2, 4, 2, 4, 8};
    for (int k = 0; k < 9; k++) {
        if (CalcBatchNumsPerLoop(xs[k], ys[k]) != exp[k]) return 1 + k;
    }
    if (CalcBatchNumsPerLoop(16, 128) != -1) return 10;
    if (CalcBatchNumsPerLoop(0, 128) != -1) return 11;
    if (CalcBatchNumsPerLoop(-1, -1) != -1) return 12;
    for (int64_t n : {32, 64, 128}) {
        for (bool fwd : {false, true}) {
            if (!CheckMatrix(InitPQMatrix(n, fwd, true), n, fwd, true)) return 13;
            if (!CheckMatrix(InitPQMatrix(n, fwd, false), n, fwd, false)) return 14;
        }
    }
    if (!InitPQMatrix(0, true, true).empty()) return 15;
    if (ValidateFft2DDdParams(nullptr, yout, 128, 128, 1, 0) != 100000) return 16;
    if (ValidateFft2DDdParams(xin, nullptr, 128, 128, 1, 0) != 100000) return 17;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 1, 2) != 100000) return 18;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 1, -1) != 100000) return 19;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 0, 0) != 100000) return 20;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 0x80000000u, 0) != 100000) return 21;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 0xFFFFFFFFu, 0) != 100000) return 22;
    if (ValidateFft2DDdParams(xin, yout, 0, 128, 1, 0) != 100000) return 23;
    if (ValidateFft2DDdParams(xin, yout, 128, 0, 1, 0) != 100000) return 24;
    if (ValidateFft2DDdParams(xin, yout, 128, 128, 1, 0) != 0) return 25;
    platform_ascendc::g_platform_null = true;
    if (aclfftFft2DDd(xin, yout, 128, 128, 1, 0, nullptr) != 500000) return 26;
    platform_ascendc::g_platform_null = false;
    platform_ascendc::g_core_num_aic = 0;
    if (aclfftFft2DDd(xin, yout, 128, 128, 1, 0, nullptr) != 0 || g_dd_coreNum != 1) return 27;
    platform_ascendc::g_core_num_aic = 2;
    if (aclfftFft2DDd(xin, yout, 16, 128, 1, 0, nullptr) != 100000 || g_dd_launches != 1) return 28;
    if (aclfftFft2DDd(xin, yout, 64, 32, 3, 0, nullptr) != 0) return 29;
    if (g_dd_batchNumsPerLoop != 4 || g_dd_fftX != 64 || g_dd_fftY != 32 || g_dd_batches != 3) return 30;
    if (g_dd_pSize != 4 * 64 * 64 || g_dd_qSize != 4 * 32 * 32) return 31;
    if (!Near(g_dd_pFp, std::cos(6.283185307179586 / 64.0)) || g_dd_qFp != 0.0f) return 31;
    if (aclfftFft2DDd(xin, yout, 128, 128, 1, 1, nullptr) != 0) return 32;
    if (g_dd_batchNumsPerLoop != 1 || g_dd_isForward != 1 || g_dd_launches != 3) return 33;
    if (aclfftFft2DDd(xin, yout, 128, 128, 0, 0, nullptr) != 100000) return 34;
    if (aclfftFft2DDd(xin, yout, 128, 128, 0x80000000u, 0, nullptr) != 100000) return 35;
    for (float v : {0x1p-109f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const float mixed[] = {0x1p127f, v};
        if (NeedsDdScaling(mixed, 2)) return 37;
    }
    for (int i = 0; i < 9; ++i)
        for (int direction : {0, 1})
            for (int exponent : {124, 125, 126, 127})
                if (!CheckRange(xs[i], ys[i], direction, exponent)) return 36;
    return 0;
}
EOF

cat "$tmp_dir/host_tu.cpp" "$tmp_dir/driver_main.cpp" > "$tmp_dir/tu_all.cpp"
g++ -std=c++17 -O1 -I"$tmp_dir/stubs" -I"$repo_root/src/fft2_d" -I"$repo_root/src/fft2_d/arch32/dd" \
    -I"$repo_root/src/common/host" -I"$repo_root/src/common/tiling" "$tmp_dir/tu_all.cpp" -o "$tmp_dir/ddc"

rc=0; "$tmp_dir/ddc" || rc=$?
case "$rc" in
    0) ;;
    1|2|3|4|5|6|7|8|9) echo "FAIL: CalcBatchNumsPerLoop shape table wrong (rc=$rc)" >&2; exit 1 ;;
    10|11|12) echo "FAIL: CalcBatchNumsPerLoop unknown shape not rejected (rc=$rc)" >&2; exit 1 ;;
    13|14|15) echo "FAIL: InitPQMatrix layout/forward-sign/zero-guard violated (rc=$rc)" >&2; exit 1 ;;
    16|17) echo "FAIL: null input/output pointer not rejected (issue #53)" >&2; exit 1 ;;
    18|19) echo "FAIL: isForward domain not rejected (issue #193)" >&2; exit 1 ;;
    20) echo "FAIL: batches=0 not rejected (issue #193)" >&2; exit 1 ;;
    21|22) echo "FAIL: batches>INT32_MAX not rejected (issue #324)" >&2; exit 1 ;;
    23|24) echo "FAIL: fftX/fftY=0 not rejected (issue #422)" >&2; exit 1 ;;
    25) echo "FAIL: valid params rejected" >&2; exit 1 ;;
    26|27) echo "FAIL: platform null / coreNum==0 fallback broken (issue #469)" >&2; exit 1 ;;
    28) echo "FAIL: unsupported shape accepted or stub launched" >&2; exit 1 ;;
    29|30|31) echo "FAIL: P/Q dims or batchNumsPerLoop wrong" >&2; exit 1 ;;
    32|33|34|35) echo "FAIL: entry orchestration or batches bound wrong (rc=$rc)" >&2; exit 1 ;;
    36) echo "FAIL: four-point DD overflow guard, batch isolation or failed transfer (issue #1133)" >&2; exit 1 ;;
    37) echo "FAIL: mixed-range or nonfinite inputs should keep their original scale" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed or unexpected rc=$rc" >&2; exit 1 ;;
esac

echo "test_fft2d_dd_host_contract: PASS"
