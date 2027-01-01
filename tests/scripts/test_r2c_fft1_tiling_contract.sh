# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# rfft1_d arch32 R2C fft1 入口宿主契约回归（GenerateTiling 两级 gather 表独立 oracle / 入口门禁全分支 /
# 编排：尺寸序列 + #215 输出清零 + #223 pinned/设备缓冲全释放 + tiling 快照 + coreNum0 与平台判空守卫；
# 桩编译真实 TU，driver 同 TU 直调 static）。twiddle 内容由共享 helper 负责，本测试只钉尺寸与 plumbing。
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_r2c_fft1_tiling_contract: SKIP (g++/python3 not found)"; exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d); trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs" "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h rfft1_d_r2c_fft1_kernel.h; do
    mkdir -p "${sandbox}/stubs/$(dirname "${h}")"; printf '#pragma once\n' > "${sandbox}/stubs/${h}"; done
cat > "${sandbox}/stubs/tiling/platform/platform_ascendc.h" <<'STUB_PLAT'
#pragma once
#include <cstdint>
inline bool g_null_platform = false;
inline uint32_t g_core_num = 2, g_sys_ws = 0;
namespace platform_ascendc {
enum class SocVersion { ASCEND910B = 0 };
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_null_platform) { return nullptr; } static PlatformAscendCManager i; return &i;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
    uint32_t GetCoreNumAic() { return g_core_num; } uint32_t GetLibApiWorkSpaceSize() { return g_sys_ws; }
};
}
STUB_PLAT
cat > "${sandbox}/stubs/acl/acl.h" <<'STUB_ACL'
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline std::vector<size_t> g_allocs, g_d2h, g_hallocs;
inline std::vector<std::vector<char>> g_h2d;
inline std::vector<std::pair<size_t, int>> g_memsets;
inline int g_launches = 0, g_frees = 0, g_hfrees = 0;
inline uint32_t g_cores = 0;
inline void* RawAlloc(size_t n, std::vector<size_t>& log) { log.push_back(n); return malloc(n ? n : 1); }
inline aclError aclrtMalloc(void** p, size_t n, int) { *p = RawAlloc(n, g_allocs); return *p ? 0 : 500000; }
inline aclError aclrtMallocHost(void** p, size_t n) { *p = RawAlloc(n, g_hallocs); return *p ? 0 : 500000; }
inline aclError aclrtFree(void* p) { ++g_frees; free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { ++g_hfrees; free(p); return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; } inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtGetHardwareSyncAddr(void** a) { *a = reinterpret_cast<void*>(0x1); return 0; }
inline aclError aclrtMemset(void* p, size_t n, int v, size_t c) {
    g_memsets.push_back({n, v}); memset(p, v, c); return 0;
}
inline void FftObserveLaunch(uint32_t cores) { ++g_launches; g_cores = cores; }
inline aclError aclrtMemcpy(void*, size_t c, const void* s, size_t, int k) {
    if (k == 0) { g_h2d.push_back(std::vector<char>((const char*)s, (const char*)s + c)); } else { g_d2h.push_back(c); }
    return 0;
}
STUB_ACL
python3 - "${repo_root}" "${sandbox}" <<'PY_PREP'
import pathlib, re, sys
root, sb = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
launch = re.compile(r"Rfft1DR2CFft1Kernel::fft1_r2c\s*<<<.*?>>>\s*\([^;]*\)\s*;", re.DOTALL)
t = (root / "src/rfft1_d/arch32/r2c_fft1/rfft1_d_r2c_fft1.cpp").read_text(encoding="utf-8")
t = t.replace('#include "../rfft1_d.h"', '#include "rfft1_d.h"')
t = t.replace('#include "../rfft1_d_r2c_host_common.h"', '#include "rfft1_d_r2c_host_common.h"')
t, c = launch.subn("FftObserveLaunch(coreNum);", t, count=1)
assert c == 1, "launch pattern did not match"
(sb / "fft1_tu.cpp").write_text("#define __gm__\n" + t, encoding="utf-8")
PY_PREP
cat > "${sandbox}/drv.cpp" <<'DRV'
#include "fft1_tu.cpp"
#include <cstdio>
#include <cstring>
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline void ResetRec() {
    g_allocs.clear(); g_h2d.clear(); g_d2h.clear(); g_hallocs.clear(); g_memsets.clear();
    g_launches = 0; g_cores = 0; g_frees = 0; g_hfrees = 0;
}
void CheckTiling(int n) {
    int m = 4096 / n;
    std::vector<uint8_t> tw(uint64_t(n) * n * 8, 0), ga(65536, 0);
    GenerateTiling(n, tw.data(), ga.data());
    uint32_t* g = reinterpret_cast<uint32_t*>(ga.data());
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            if (g[j * m + i] != uint32_t((i * n + j) * 4)) { Fail(__LINE__, "gather1"); return; }
    uint32_t* g2 = g + 8192;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n + 2; ++j) {
            uint32_t want = (j % 2 == 0 ? (j / 2) * m + i : (j / 2 + n / 2 + 1) * m + i) * 4u;
            if (g2[i * (n + 2) + j] != want) { Fail(__LINE__, "gather2"); return; }
        }
}
void CheckGate() {
    float xb[8] = {0}, yb[8] = {0};
#define BAD(tag, ...) do { if (ValidateR2CFft1Entry(__VA_ARGS__) != ACL_ERROR_INVALID_PARAM) \
        { Fail(__LINE__, tag); } } while (0)
    BAD("nullx", nullptr, yb, 64, 1, 1); BAD("nully", xb, nullptr, 64, 1, 1);
    BAD("if0", xb, yb, 64, 1, 0); BAD("if2", xb, yb, 64, 1, 2);
    BAD("n0", xb, yb, 0, 1, 1); BAD("b0", xb, yb, 64, 0, 1);
    BAD("npow", xb, yb, 6, 1, 1); BAD("n2p29", xb, yb, 1073741824u, 1, 1);
    BAD("prod", xb, yb, 128, 16777216u, 1);
    BAD("n1", xb, yb, 1, 1, 1); BAD("n256", xb, yb, 256, 1, 1);
    if (ValidateR2CFft1Entry(xb, yb, 2, 1, 1) != ACL_SUCCESS) { Fail(__LINE__, "gate-ok2"); }
    if (ValidateR2CFft1Entry(xb, yb, 128, 1, 1) != ACL_SUCCESS) { Fail(__LINE__, "gate-ok128"); }
}
struct FWant { std::vector<size_t> hallocs, allocs, d2h; uint32_t N, batch; };
void Happy(uint32_t n, uint32_t b, int fwd, const FWant& w, int line) {
    ResetRec();
    static float xb[2048] = {0}, yb[2048] = {0};
    if (aclfftRfft1DR2CFft1(xb, yb, n, b, fwd, nullptr) != ACL_SUCCESS) { Fail(line, "o-rc"); return; }
    if (g_hallocs != w.hallocs || g_allocs != w.allocs || g_d2h != w.d2h) { Fail(line, "o-rec"); }
    if (g_launches != 1 || g_cores != 2 || g_frees != 5 || g_hfrees != 2) { Fail(line, "o-launch"); }
    if (g_h2d.size() != 4) { Fail(line, "o-h2dCount"); return; }
    if (g_memsets.size() != 1 || g_memsets[0].first != w.d2h[0] || g_memsets[0].second != 0) {
        Fail(line, "o-memset");
    }
    uint32_t tw[2];
    std::memcpy(tw, g_h2d[3].data(), sizeof(tw));
    if (tw[0] != w.N || tw[1] != w.batch) { Fail(line, "o-til"); }
}
void Guards(int line) {
    static float xb[2048] = {0}, yb[2048] = {0};
    g_core_num = 0; ResetRec();
    aclfftRfft1DR2CFft1(xb, yb, 64, 1, 1, nullptr);
    if (g_cores != 1) { Fail(line, "o-core0"); }
    g_core_num = 2; ResetRec();
    aclError rc = aclfftRfft1DR2CFft1(xb, yb, 1, 1, 1, nullptr);
    if (rc != ACL_ERROR_INVALID_PARAM || !g_allocs.empty() || !g_hallocs.empty()) { Fail(line, "o-rej"); }
    g_null_platform = true; ResetRec();
    rc = aclfftRfft1DR2CFft1(xb, yb, 64, 1, 1, nullptr);
    g_null_platform = false;
    if (rc != ACL_ERROR_INTERNAL_ERROR || !g_allocs.empty()) { Fail(line, "o-nullplat"); }
}
int main() {
    for (int n : {2, 4, 8, 16, 32, 64, 128}) { CheckTiling(n); }
    std::vector<uint8_t> z(64, 0xAB);
    GenerateTiling(0, z.data(), z.data());
    if (z[0] != 0xAB) { Fail(__LINE__, "til0"); }
    CheckGate();
    Happy(64, 2, 1, {{32768, 65536}, {512, 528, 32768, 65536, 8}, {528}, 64, 2}, __LINE__);
    Happy(2, 1, 1, {{32, 65536}, {8, 16, 32, 65536, 8}, {16}, 2, 1}, __LINE__);
    Happy(128, 1, 1, {{131072, 65536}, {512, 520, 131072, 65536, 8}, {520}, 128, 1}, __LINE__);
    Guards(__LINE__);
    if (g_fail) { std::printf("R2C-FFT1 TILING CONTRACT FAILED\n"); return 1; }
    std::printf("R2C-FFT1 TILING CONTRACT PASS\n"); return 0;
}
DRV
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" \
    -I "${repo_root}/src/rfft1_d" -I "${repo_root}/src/rfft1_d/arch32" -I "${repo_root}/src/rfft1_d/arch32/r2c_fft1" \
    "${sandbox}/drv.cpp" -o "${sandbox}/drv"
"${sandbox}/drv" || { echo "test_r2c_fft1_tiling_contract: FAIL"; exit 1; }
echo "test_r2c_fft1_tiling_contract: PASS"
