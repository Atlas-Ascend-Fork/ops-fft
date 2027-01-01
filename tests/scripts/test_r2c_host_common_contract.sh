# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# rfft1_d arch32 R2C 共享宿主库契约回归（rfft1_d_r2c_host_common.h 被 fft1/fft3_1/fft3_2/fft4/fft5 等入口共同消费：
# ValidateR2CPowerOfTwoEntry 五支门禁与 2^29/乘积 2^31 边界 / RootCeil 手算字面量表 / GenerateGather 双表 /
# GenerateDft 三平面与交织双模式 / GenerateTwiddle / GenerateBlockedTwiddle 分块分布；纯头文件直接宿主编译，无 TU 变换）。
if ! command -v g++ >/dev/null 2>&1; then
    echo "test_r2c_host_common_contract: SKIP (g++ not found)"; exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d); trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs" "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h; do
    mkdir -p "${sandbox}/stubs/$(dirname "${h}")"; printf '#pragma once\n' > "${sandbox}/stubs/${h}"; done
cat > "${sandbox}/stubs/tiling/platform/platform_ascendc.h" <<'STUB_PLAT'
#pragma once
#include <cstdint>
namespace platform_ascendc {
enum class SocVersion { ASCEND910B = 0 };
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager i; return &i;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
    uint32_t GetCoreNumAic() { return 2; }
    uint32_t GetLibApiWorkSpaceSize() { return 0; }
};
}
STUB_PLAT
cat > "${sandbox}/stubs/acl/acl.h" <<'STUB_ACL'
#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) { *p = nullptr; return 0; }
inline aclError aclrtMallocHost(void** p, size_t n) { *p = nullptr; return 0; }
inline aclError aclrtMemset(void* p, size_t n, int v, size_t c) { return 0; }
inline aclError aclrtFree(void*) { return 0; }
inline aclError aclrtFreeHost(void*) { return 0; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
STUB_ACL
cat > "${sandbox}/drv.cpp" <<'DRV'
#include "rfft1_d_r2c_host_common.h"
#include <cmath>
#include <cstdio>
#include <vector>
namespace H = Rfft1DR2CCommonHost;
constexpr double kPi = 3.14159265358979323846;
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline bool Near(float a, float b) { return std::fabs(a - b) <= 1e-4f; }
void CheckGate() {
#define BAD(tag, ...) do { if (H::ValidateR2CPowerOfTwoEntry("t", __VA_ARGS__) != ACL_ERROR_INVALID_PARAM) \
        { Fail(__LINE__, tag); } } while (0)
    BAD("if0", 64, 1, 0); BAD("if2", 64, 1, 2);
    BAD("n0", 0, 1, 1); BAD("b0", 64, 0, 1);
    BAD("npow", 6, 1, 1); BAD("nbig", 1073741824, 1, 1);
    BAD("prod", 2, 536870913u, 1);
    if (H::ValidateR2CPowerOfTwoEntry("t", 2, 536870912u, 1) != ACL_SUCCESS) { Fail(__LINE__, "edge-ok"); }
    if (H::ValidateR2CPowerOfTwoEntry("t", 536870912, 1, 1) != ACL_SUCCESS) { Fail(__LINE__, "ok29"); }
    if (H::ValidateR2CPowerOfTwoEntry("t", 128, 3, 1) != ACL_SUCCESS) { Fail(__LINE__, "gate-ok"); }
}
void CheckRootCeil() {
    struct RC { int x, k, want; };
    const RC cs[] = {{1, 5, 1}, {5, 1, 8}, {100, 2, 16}, {27, 3, 4}, {64, 2, 8},
                     {16, 4, 2}, {2, 1, 2}, {0, 3, 1}, {9, 0, 1}, {-4, 2, 1}};
    for (const auto& c : cs) {
        if (H::RootCeil(c.x, c.k) != c.want) { Fail(__LINE__, "rootceil"); return; }
    }
}
void CheckGather(int calcN) {
    std::vector<uint32_t> buf(8192, 0);
    H::GenerateGather(reinterpret_cast<uint8_t*>(buf.data()), calcN);
    for (int i = 0; i < calcN; ++i)
        if (buf[i] != uint32_t((calcN - i - 1) * 4)) { Fail(__LINE__, "gather-desc"); return; }
    for (int i = 0; i < 2048; ++i)
        if (buf[4096 + i * 2] != uint32_t(i * 4) || buf[4096 + i * 2 + 1] != uint32_t((i + 4096) * 4)) {
            Fail(__LINE__, "gather-inter");
            return;
        }
}
void CheckDft(int n) {
    std::vector<float> p3(3ull * n * n, 0), il(2ull * n * n, 0);
    H::GenerateDft<false>(p3.data(), n);
    H::GenerateDft<true>(il.data(), n);
    int plane = n * n;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double th = kPi * i * j * 2 / n;
            float re = float(std::cos(th)), im = -float(std::sin(th));
            int off = i * n + j;
            if (!Near(p3[off], re) || !Near(p3[off + plane], im) || !Near(p3[off + 2 * plane], -im) ||
                !Near(il[off * 2], re) || !Near(il[off * 2 + 1], im)) {
                Fail(__LINE__, "dft");
                return;
            }
        }
}
void CheckTwiddle(int n, int row, int col) {
    std::vector<float> buf(size_t(n) + size_t(row) * col, 0);
    H::GenerateTwiddle(buf.data(), n, row, col);
    for (int i = 0; i < row; ++i)
        for (int j = 0; j < col; ++j) {
            double th = kPi * i * j * 2 / n;
            if (!Near(buf[i * col + j], float(std::cos(th))) ||
                !Near(buf[i * col + j + n], -float(std::sin(th)))) {
                Fail(__LINE__, "twiddle");
                return;
            }
        }
}
void CheckBlocked() {
    int n = 8, row = 4, col = 3, blockNum = 3, stepN = 2, l2Step = 2;
    std::vector<float> buf(64, 0);
    H::GenerateBlockedTwiddle(n, row, col, blockNum, stepN, l2Step, reinterpret_cast<uint8_t*>(buf.data()));
    int l2Blocks = row / stepN / l2Step;
    int stride = col * (blockNum * l2Blocks + 1);
    for (int i = 0, l2Idx = 0; l2Idx < row / stepN; ++i, l2Idx += l2Step) {
        for (int b = 0; b < blockNum; ++b) {
            int averageM = l2Step * stepN / blockNum, rem = l2Step * stepN % blockNum;
            int start = b * averageM + (b < rem ? b : rem);
            float* blk = buf.data() + col * (b + i * blockNum);
            for (int j = 0; j < col; ++j) {
                double th = kPi * (start + l2Idx * stepN) * j * 2 / n;
                if (!Near(blk[j], float(std::cos(th))) || !Near(blk[j + stride], -float(std::sin(th)))) {
                    Fail(__LINE__, "blocked");
                    return;
                }
            }
        }
    }
    float* last = buf.data() + col * blockNum * l2Blocks;
    for (int j = 0; j < col; ++j) {
        double th = kPi * j * 2 / n;
        if (!Near(last[j], float(std::cos(th))) || !Near(last[j + stride], -float(std::sin(th)))) {
            Fail(__LINE__, "blocked-last");
            return;
        }
    }
    std::vector<float> z(16, 7.0f);
    H::GenerateBlockedTwiddle(n, row, col, blockNum, 0, l2Step, reinterpret_cast<uint8_t*>(z.data()));
    if (z[0] != 7.0f) { Fail(__LINE__, "blocked-guard"); }
}
int main() {
    CheckGate();
    CheckRootCeil();
    for (int c : {1, 64, 4096}) { CheckGather(c); }
    for (int n : {1, 2, 3, 5, 8}) { CheckDft(n); }
    std::vector<float> z(4, 9.0f);
    H::GenerateDft<false>(z.data(), 0);
    H::GenerateDft<true>(z.data(), 0);
    if (z[0] != 9.0f) { Fail(__LINE__, "dft-n0"); }
    CheckTwiddle(16, 4, 4);
    CheckTwiddle(8, 2, 3);
    std::vector<float> zt(8, 9.0f);
    H::GenerateTwiddle(zt.data(), 0, 3, 5);
    if (zt[0] != 9.0f) { Fail(__LINE__, "tw-n0"); }
    CheckBlocked();
    if (g_fail) { std::printf("R2C HOST COMMON CONTRACT FAILED\n"); return 1; }
    std::printf("R2C HOST COMMON CONTRACT PASS\n"); return 0;
}
DRV
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" \
    -I "${repo_root}/src/rfft1_d/arch32" "${sandbox}/drv.cpp" -o "${sandbox}/drv"
"${sandbox}/drv" || { echo "test_r2c_host_common_contract: FAIL"; exit 1; }
echo "test_r2c_host_common_contract: PASS"
