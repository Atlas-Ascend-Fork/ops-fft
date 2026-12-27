# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# 钉住 aclfftFft1DB（Ascend910B arch32 radix-2 batched 直调入口，fft1_d/arch32/fft_b/fft1_d_b.cpp）
# 的宿主段契约：InitRadixB 档位表与 #296 越域拒绝、InitIndexB 两种索引布局（8192/16384 简单布局 +
# 通用 M/col/fftN 布局独立复算）、ValidateFft1BParams 五段校验链（#76/#224/#229/#188/#462）、入口编排
# （#468 平台判空、coreNum==0 兜底、needCoreNum 工作区、W/T/索引尺寸与 #338 值初始化、W 内容锚点）。
# 此前 tests/ 对该源文件零编译覆盖。仅替换内核发射语句 + 桩化 acl/平台，driver 同 TU 直调 static。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft1_d/arch32/fft_b/fft1_d_b.cpp"
grep -q 'InitRadixB' "$source_file" || { echo "FAIL: InitRadixB missing" >&2; exit 1; }
grep -q 'SCRATCH_SIZES_B' "$source_file" || { echo "FAIL: SCRATCH_SIZES_B missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    printf 'test_fft1d_b_host_tables_contract: SKIP (g++/python3 required)\n'; exit 0
fi
tmp_dir=$(mktemp -d); trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs"/{acl,tiling/platform,platform,log,kernel_tiling,lib/matrix/matmul}

cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline std::vector<std::pair<size_t, std::vector<char>>> g_b_h2d;
inline std::vector<size_t> g_b_mallocs;
inline aclError aclrtMalloc(void** p, size_t n, int) { g_b_mallocs.push_back(n);
    *p = std::malloc(n + 1); return *p ? 0 : 500000; }
inline aclError aclrtFree(void* p) { std::free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return 0; }
inline aclError aclrtMemcpy(void*, size_t, const void* s, size_t n, int dir) {
    if (dir == ACL_MEMCPY_HOST_TO_DEVICE) {
        g_b_h2d.emplace_back(n, std::vector<char>(static_cast<const char*>(s), static_cast<const char*>(s) + n));
    }
    return 0;
}
inline aclError aclrtSynchronizeStream(void*) { return 0; } inline aclError aclrtGetLastError(int) { return 0; }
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

cat > "$tmp_dir/stubs/fft1_d_b_kernel.h" <<'EOF'
#pragma once
#include <cstdint>
inline int g_b_launches = 0; inline uint32_t g_b_coreNumArg = 0;
EOF

for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h; do printf '#pragma once\n' > "$tmp_dir/stubs/$h"; done

# 真实源文件 → 宿主 TU：include 归一 + 仅替换内核发射语句为捕获记录（其余逻辑全部真实）。
python3 - "$source_file" "$tmp_dir/host_tu.cpp" <<'PY'
import re
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
text = text.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
pattern = re.compile(r"FFT1DBKernel::fft_b<<<.*?>>\(.*?\);", re.DOTALL)
patched, count = pattern.subn("g_b_launches++; g_b_coreNumArg = needCoreNum;", text, count=1)
assert count == 1, "fft_b launch statement did not match"
open(dst, "w", encoding="utf-8").write(patched)
PY

cat > "$tmp_dir/driver_main.cpp" <<'EOF'
#include <cstring>
static float xin[200000] = {}, yout[200000] = {};

static bool RadixOk(uint32_t n, uint32_t r0, uint32_t r1)
{
    std::vector<uint32_t> v;
    if (!InitRadixB(n, v)) return false;
    return v.size() == 2 && v[0] == r0 && v[1] == r1;
}

static std::vector<int32_t> RefIndex(uint32_t r0, uint32_t r1)
{
    std::vector<int32_t> idx(128 * 128, 0);
    const int64_t M = static_cast<int64_t>(r1) * 2;
    int64_t col = 128 * 128 / M;
    const int64_t fftN = static_cast<int64_t>(r0) * M / 2;
    if (r0 == r1 && r1 == 16) col /= 2;
    for (int64_t b = 0; b < col / r0; b++)
        for (int64_t i = 0; i < M / 2 / 2; i++)
            for (int64_t j = 0; j < r0; j++) {
                idx[b * fftN + (i * r0 + j) * 2] = static_cast<int32_t>((b * r0 + i * col + j) * 4);
                idx[b * fftN + (i * r0 + j) * 2 + 1] = static_cast<int32_t>((M / 4 * col + b * r0 + i * col + j) * 4);
            }
    return idx;
}
static const std::vector<char>* FindH2d(size_t n) {
    for (const auto& kv : g_b_h2d) if (kv.first == n) return &kv.second;
    return nullptr;
}
static bool Near(float a, double b) { return std::fabs(static_cast<double>(a) - b) <= 1e-5; }
static bool TilingOf(Fft1DBTilingData& t, uint32_t n, uint32_t batch, int dir, uint32_t r0, uint32_t r1)
{
    const std::vector<char>* p = FindH2d(sizeof(Fft1DBTilingData));
    if (!p) return false;
    std::memcpy(&t, p->data(), sizeof(t));
    return t.nFFT == n && t.batchSize == batch && t.fftDirection == dir && t.iterCount == 2
        && t.radixVec[0] == r0 && t.radixVec[1] == r1 && t.radixVec[2] == 0 && t.radixVec[9] == 0;
}

int main()
{
    if (!RadixOk(256, 16, 16) || !RadixOk(512, 16, 32) || !RadixOk(1024, 16, 64)) return 1;
    if (!RadixOk(2048, 32, 64) || !RadixOk(4096, 64, 64) || !RadixOk(8192, 64, 64)) return 2;
    if (!RadixOk(16384, 64, 64)) return 3;
    std::vector<uint32_t> v;
    for (uint32_t bad : {0u, 128u, 255u, 768u, 32768u, 65536u, 0xFFFFFFFFu}) if (InitRadixB(bad, v)) return 4;
    if (ValidateFft1BParams(nullptr, yout, 0, 0, 1) != 100000) return 5;
    if (ValidateFft1BParams(xin, nullptr, 0, 0, 1) != 100000) return 6;
    if (ValidateFft1BParams(xin, yout, 1, 0, 1) != 100000) return 7;
    if (ValidateFft1BParams(xin, yout, 0, 2, 1) != 100000) return 8;
    if (ValidateFft1BParams(xin, yout, 0, -1, 1) != 100000) return 9;
    if (ValidateFft1BParams(xin, yout, 0, 0, 0) != 100000) return 10;
    if (ValidateFft1BParams(xin, yout, 0, 0, 0x80000000u) != 100000) return 11;
    if (ValidateFft1BParams(xin, yout, 0, 0, 1) != 0) return 12;
    const auto idx8192 = InitIndexB(8192, {64, 64});
    if (idx8192.size() != 128 * 128) return 15;
    for (int64_t i = 0; i < 8192; i++) if (idx8192[2 * i] != 4 * i || idx8192[2 * i + 1] != (4096 + i) * 4) return 16;
    if (InitIndexB(16384, {64, 64}) != idx8192) return 17;
    if (InitIndexB(1024, {16, 64}) != RefIndex(16, 64)) return 18;
    if (InitIndexB(256, {16, 16}) != RefIndex(16, 16)) return 19;
    platform_ascendc::g_platform_null = true;
    if (aclfftFft1DB(xin, yout, 256, 0, 1, 0, nullptr) != 500000 || !g_b_mallocs.empty()) return 21;
    platform_ascendc::g_platform_null = false; platform_ascendc::g_core_num_aic = 0;
    if (aclfftFft1DB(xin, yout, 256, 0, 1, 0, nullptr) != 0) return 22;
    if (g_b_mallocs != (std::vector<size_t>{2048, 2048, 8192, 2048, 65536, 2621440, 56})) return 23;
    if (g_b_h2d.size() != 5 || g_b_launches != 1 || g_b_coreNumArg != 1) return 24;
    Fft1DBTilingData cap{}; if (!TilingOf(cap, 256, 1, 1, 16, 16)) return 25;
    const std::vector<char>* wcap = FindH2d(8192);
    const float* wf = wcap ? reinterpret_cast<const float*>(wcap->data()) : nullptr;
    if (!wf || !Near(wf[0], 1.0) || !Near(wf[1024], 1.0) || !Near(wf[65], std::cos(-6.283185307179586 / 16.0))
        || !Near(wf[81], -std::sin(6.283185307179586 / 16.0))) return 26;
    platform_ascendc::g_core_num_aic = 2; g_b_mallocs.clear(); g_b_h2d.clear();
    if (aclfftFft1DB(xin, yout, 256, 0, 5, 0, nullptr) != 0) return 28;
    if (g_b_mallocs[5] != 2621440 * 2 || g_b_launches != 2 || g_b_coreNumArg != 2) return 29;
    g_b_mallocs.clear(); g_b_h2d.clear();
    if (aclfftFft1DB(xin, yout, 8192, 0, 1, 1, nullptr) != 0) return 30;
    if (g_b_mallocs[2] != 131072 || g_b_mallocs[3] != 98304) return 31;
    if (!TilingOf(cap, 8192, 1, -1, 64, 64)) return 32;
    const std::vector<char>* wfcap = FindH2d(131072);
    const float* wff = wfcap ? reinterpret_cast<const float*>(wfcap->data()) : nullptr;
    if (!wff || !Near(wff[321], std::sin(6.283185307179586 / 64.0))) return 33;
    if (aclfftFft1DB(xin, yout, 256, 1, 1, 0, nullptr) != 100000) return 35;
    if (aclfftFft1DB(xin, yout, 256, 0, 0, 0, nullptr) != 100000) return 37;
    if (aclfftFft1DB(xin, yout, 32768, 0, 1, 0, nullptr) != 100000) return 39;
    return 0;
}
EOF

cat "$tmp_dir/host_tu.cpp" "$tmp_dir/driver_main.cpp" > "$tmp_dir/tu_all.cpp"
g++ -std=c++17 -O1 -I"$tmp_dir/stubs" -I"$repo_root/src/fft1_d" -I"$repo_root/src/fft1_d/arch32/fft_b" \
    -I"$repo_root/src/common/host" -I"$repo_root/src/common/tiling" "$tmp_dir/tu_all.cpp" -o "$tmp_dir/bc"
rc=0; "$tmp_dir/bc" || rc=$?
case "$rc" in
    0) ;;
    1|2|3) echo "FAIL: InitRadixB stage table wrong (rc=$rc)" >&2; exit 1 ;;
    4) echo "FAIL: out-of-domain n accepted (issue #296)" >&2; exit 1 ;;
    5|6|7) echo "FAIL: null/norm param guard broken (issue #76/#224, rc=$rc)" >&2; exit 1 ;;
    8|9|10|11) echo "FAIL: param chain guard broken (#229/#188/#462, rc=$rc)" >&2; exit 1 ;;
    12) echo "FAIL: valid params rejected" >&2; exit 1 ;;
    15|16|17) echo "FAIL: InitIndexB 8192/16384 layout wrong" >&2; exit 1 ;;
    18|19) echo "FAIL: InitIndexB general layout wrong (reference mismatch)" >&2; exit 1 ;;
    21) echo "FAIL: platform manager null not handled (issue #468)" >&2; exit 1 ;;
    22|23|24) echo "FAIL: coreNum fallback / buffer sizes / H2D wiring wrong" >&2; exit 1 ;;
    25|32) echo "FAIL: tiling capture wrong (direction/iterCount/radix/zero-init #338)" >&2; exit 1 ;;
    26|33) echo "FAIL: W matrix content anchor wrong (layout/sign/forward)" >&2; exit 1 ;;
    28|29|31) echo "FAIL: needCoreNum workspace or 8192 table sizes wrong" >&2; exit 1 ;;
    30) echo "FAIL: 8192 forward entry failed" >&2; exit 1 ;;
    35|37|39) echo "FAIL: entry-level rejection broken (rc=$rc)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed or unexpected rc=$rc" >&2; exit 1 ;;
esac
echo "test_fft1d_b_host_tables_contract: PASS"
