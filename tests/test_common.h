/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_common.h
 * @brief 公共测试框架 - 提供测试统计、断言宏和 ACL 初始化功能
 */

#ifndef CANN_OPS_FFT_TEST_COMMON_H
#define CANN_OPS_FFT_TEST_COMMON_H

#include <iostream>
#include <cmath>
#include <string>
#include <unistd.h>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <array>
#include <map>
#include <sstream>
#include <algorithm>
// pclose 退出码判定（issue #316）：WIFEXITED/WEXITSTATUS
#include <sys/wait.h>
#include "acl/acl.h"

namespace OpsFftTest {

// 测试结果统计
struct TestStats {
    int total = 0;
    int passed = 0;
    int failed = 0;

    void print(const std::string& name = "") const {
        if (!name.empty()) {
            std::cout << name << ": ";
        }
        std::cout << "总测试数=" << total << ", 通过=" << passed << ", 失败=" << failed << std::endl;
    }
};

// 全局测试统计（所有算子累计）
extern TestStats g_global_stats;
extern std::vector<std::string> g_failed_cases;

// 测试用例开始标记
#define TEST_CASE_BEGIN(test_name) \
    do { \
        std::cout << "[RUN] " << (test_name) << "..." << std::endl; \
    } while(0)

// 测试用例通过标记（自动更新统计）
#define TEST_CASE_PASS(local_stats, test_name) \
    do { \
        (local_stats).total++; \
        (local_stats).passed++; \
        OpsFftTest::g_global_stats.total++; \
        OpsFftTest::g_global_stats.passed++; \
        std::cout << "[PASS] " << (test_name) << std::endl; \
    } while(0)

// 测试用例失败标记（自动更新统计）
#define TEST_CASE_FAIL(local_stats, test_name) \
    do { \
        (local_stats).total++; \
        (local_stats).failed++; \
        OpsFftTest::g_global_stats.total++; \
        OpsFftTest::g_global_stats.failed++; \
        std::cout << "[FAIL] " << (test_name) << std::endl; \
    } while(0)

// 测试用例通过标记（带详情）
#define TEST_CASE_PASS_DETAIL(local_stats, test_name, detail) \
    do { \
        (local_stats).total++; \
        (local_stats).passed++; \
        OpsFftTest::g_global_stats.total++; \
        OpsFftTest::g_global_stats.passed++; \
        std::cout << "[PASS] " << (detail) << std::endl; \
        std::cout << "----------------------------------------" << std::endl; \
    } while(0)

// 测试用例失败标记（带详情）
#define TEST_CASE_FAIL_DETAIL(local_stats, test_name, detail) \
    do { \
        (local_stats).total++; \
        (local_stats).failed++; \
        OpsFftTest::g_global_stats.total++; \
        OpsFftTest::g_global_stats.failed++; \
        OpsFftTest::g_failed_cases.push_back(test_name); \
        std::cout << "[FAIL] " << (detail) << std::endl; \
        std::cout << "----------------------------------------" << std::endl; \
    } while(0)

// 断言宏：失败时打印错误信息、计入失败清单并退出进程（成功时不打印）。
// 退出路径的 ACL 资源释放与残留 .bin 清理由 ACLManager::init 注册的 atexit
// 兜底完成（issue #384），不再绕过 finalize 与数据清理；失败信息同时计入
// g_failed_cases，与 TEST_CASE_FAIL_DETAIL 口径对齐
#define TEST_ASSERT(local_stats, condition, error_msg) \
    do { \
        if (!(condition)) { \
            (local_stats).total++; \
            (local_stats).failed++; \
            OpsFftTest::g_global_stats.total++; \
            OpsFftTest::g_global_stats.failed++; \
            OpsFftTest::g_failed_cases.push_back(error_msg); \
            std::cerr << "  [ERROR] " << (error_msg) << std::endl; \
            std::exit(1); \
        } \
    } while(0)

// 精确数组比较宏（无容差）——真实数据比对由 compare_data.py 承担（issue #400），
// 本宏仅供宏防护自检用例（fft1_d_test_arch32.cpp）使用，勿在业务用例中新增调用
// 防护口径对齐 TEST_ASSERT_ARRAY_NEAR（issue #326，同 #247 修复模式）：先校验两容器
// size 一致（不一致直接判失败并打印两侧 size），再以 min(length, size) 钳制比较长度，
// length 为调用方传入值，与实际 size() 脱节时不再越界读；length 小于实际 size()
// 的少比情形打印告警（issue #386），避免尾部元素被静默跳过
#define TEST_ASSERT_ARRAY_EQ(local_stats, actual, expected, length, error_msg) \
    do { \
        bool all_match = true; \
        size_t first_mismatch = 0; \
        if ((actual).size() != (expected).size()) { \
            all_match = false; \
            std::cerr << "  [ERROR] " << (error_msg) << ": actual.size() (" << (actual).size() \
                      << ") != expected.size() (" << (expected).size() << ")" << std::endl; \
        } else { \
            if (static_cast<size_t>(length) < (actual).size()) { \
                std::cout << "  [WARN] " << (error_msg) << ": length (" << static_cast<size_t>(length) \
                          << ") < actual.size() (" << (actual).size() << "), tail " \
                          << ((actual).size() - static_cast<size_t>(length)) << " elements not compared" << std::endl; \
            } \
            for (size_t _i = 0; _i < std::min(static_cast<size_t>(length), (actual).size()); ++_i) { \
                if ((actual)[_i] != (expected)[_i]) { \
                    all_match = false; \
                    first_mismatch = _i; \
                    break; \
                } \
            } \
            if (!all_match) { \
                std::cerr << "  [ERROR] " << (error_msg) << " at index " << first_mismatch \
                          << ": actual=" << (actual)[first_mismatch] \
                          << ", expected=" << (expected)[first_mismatch] << std::endl; \
            } \
        } \
        TEST_ASSERT((local_stats), all_match, error_msg); \
    } while(0)

// 容差数组比较宏（有限浮点数，带容差）；NaN/Inf 不作为有效比较结果——真实数据
// 比对由 compare_data.py 承担（issue #400），本宏仅供宏防护自检用例
// （fft1_d_test_arch32.cpp）使用，勿在业务用例中新增调用；
// 循环上界取 length 与 size() 的较小者（issue #247）：length 为调用方传入值，
// 与实际 size() 脱节时不再越界读；length 小于实际 size() 的少比情形打印告警
// （issue #386），避免尾部元素被静默跳过
#define TEST_ASSERT_ARRAY_NEAR(local_stats, actual, expected, length, tol, error_msg) \
    do { \
        bool all_match = true; \
        size_t first_mismatch = 0; \
        const double _tol = static_cast<double>(tol); \
        if (std::isnan(_tol)) { \
            all_match = false; \
            std::cerr << "  [ERROR] " << (error_msg) << ": tolerance is NaN" << std::endl; \
        } else if ((actual).size() != (expected).size()) { \
            all_match = false; \
            std::cerr << "  [ERROR] " << (error_msg) << ": actual.size() (" << (actual).size() \
                      << ") != expected.size() (" << (expected).size() << ")" << std::endl; \
        } else { \
            if (static_cast<size_t>(length) < (actual).size()) { \
                std::cout << "  [WARN] " << (error_msg) << ": length (" << static_cast<size_t>(length) \
                          << ") < actual.size() (" << (actual).size() << "), tail " \
                          << ((actual).size() - static_cast<size_t>(length)) << " elements not compared" << std::endl; \
            } \
            for (size_t _i = 0; _i < std::min(static_cast<size_t>(length), (actual).size()); ++_i) { \
                if (!std::isfinite((actual)[_i]) || !std::isfinite((expected)[_i]) || \
                    !(std::abs(static_cast<double>((actual)[_i]) - static_cast<double>((expected)[_i])) <= _tol)) { \
                    all_match = false; \
                    first_mismatch = _i; \
                    break; \
                } \
            } \
            if (!all_match) { \
                std::cerr << "  [ERROR] " << (error_msg) << " at index " << first_mismatch \
                          << ": actual=" << (actual)[first_mismatch] \
                          << ", expected=" << (expected)[first_mismatch] << std::endl; \
            } \
        } \
        TEST_ASSERT((local_stats), all_match, error_msg); \
    } while(0)

// 测试抬头宏
#define TEST_PRINT_HEADER(op_name) \
    do { \
        std::cout << "========================================" << std::endl; \
        std::cout << "    " << (op_name) << "算子单元测试" << std::endl; \
        std::cout << "========================================" << std::endl; \
        std::cout << std::endl; \
    } while(0)

// 测试结果宏（包含抬头和结尾）
#define TEST_PRINT_RESULT(op_name, local_stats) \
    do { \
        std::cout << std::endl; \
        std::cout << "========================================" << std::endl; \
        std::cout << "       " << (op_name) << "算子测试结果" << std::endl; \
        std::cout << "========================================" << std::endl; \
        (local_stats).print(op_name); \
        std::cout << "========================================" << std::endl; \
    } while(0)

// 打印单个测试结果宏（用于循环中，name 是字符串变量）
#define TEST_PRINT_RESULT_NAME(name, local_stats) \
    do { \
        std::cout << std::endl; \
        (local_stats).print(name); \
    } while(0)

// 打印全局测试结果宏
#define TEST_PRINT_GLOBAL_RESULT() \
    do { \
        std::cout << std::endl; \
        std::cout << "========================================" << std::endl; \
        std::cout << "       全局测试结果" << std::endl; \
        std::cout << "========================================" << std::endl; \
        OpsFftTest::g_global_stats.print("全部算子"); \
        std::cout << "========================================" << std::endl; \
    } while(0)

// 打印失败用例列表宏
#define TEST_PRINT_FAILED_CASES() \
    do { \
        if (!OpsFftTest::g_failed_cases.empty()) { \
            std::cout << std::endl; \
            std::cout << "========================================" << std::endl; \
            std::cout << "       失败用例列表" << std::endl; \
            std::cout << "========================================" << std::endl; \
            for (const auto& case_name : OpsFftTest::g_failed_cases) { \
                std::cout << "  - " << case_name << std::endl; \
            } \
            std::cout << "========================================" << std::endl; \
        } \
    } while(0)

// ACL 管理
class ACLManager {
public:
    static int init(aclrtStream& stream);
    static void finalize(aclrtStream& stream);
};

// 测试函数类型
using TestFunc = void(*)(aclrtStream, TestStats&);

// 测试注册表
struct TestRegistry {
    struct TestEntry {
        const char* name;
        TestFunc func;
    };

    static std::vector<TestEntry>& get_tests() {
        static std::vector<TestEntry> tests;
        return tests;
    }

    static void register_test(const char* name, TestFunc func) {
        get_tests().push_back({name, func});
    }
};

// 自动注册宏
#define REGISTER_OP_TEST(op_name) \
    namespace op_name##Test { \
        void run_all_tests(aclrtStream, OpsFftTest::TestStats&); \
        namespace { \
            struct Registrar { \
                Registrar() { \
                    OpsFftTest::TestRegistry::register_test(#op_name, run_all_tests); \
                } \
            }; \
            static Registrar registrar; \
        } \
    }

// Read .bin file into a vector<float>
inline bool ReadFile(const std::string& filepath, std::vector<float>& buf)
{
    FILE* fp = fopen(filepath.c_str(), "rb");
    if (!fp) {
        std::cerr << "  [ERROR] Cannot open " << filepath << " for reading" << std::endl;
        return false;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        std::cerr << "  [ERROR] Failed to seek " << filepath << std::endl;
        return false;
    }
    long fsize = ftell(fp);
    if (fsize < 0 || static_cast<size_t>(fsize) % sizeof(float) != 0) {
        fclose(fp);
        std::cerr << "  [ERROR] Invalid file size for " << filepath << std::endl;
        return false;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        std::cerr << "  [ERROR] Failed to seek " << filepath << std::endl;
        return false;
    }
    size_t num_floats = static_cast<size_t>(fsize) / sizeof(float);
    buf.resize(num_floats);
    size_t read_count = fread(buf.data(), sizeof(float), num_floats, fp);
    fclose(fp);
    if (read_count != num_floats) {
        std::cerr << "  [ERROR] Read " << read_count << " floats, expected " << num_floats << " from " << filepath
                  << std::endl;
        return false;
    }
    return true;
}

// Write vector<float> to .bin file
inline bool WriteFile(const std::string& filepath, const std::vector<float>& buf) {
    FILE* fp = fopen(filepath.c_str(), "wb");
    if (!fp) {
        std::cerr << "  [ERROR] Cannot open " << filepath << " for writing" << std::endl;
        return false;
    }
    size_t write_count = fwrite(buf.data(), sizeof(float), buf.size(), fp);
    fclose(fp);
    if (write_count != buf.size()) {
        std::cerr << "  [ERROR] Write " << write_count << " floats, expected " << buf.size() << " to " << filepath << std::endl;
        return false;
    }
    return true;
}

// Get operator-specific data root directory
inline std::string GetDataRoot(const std::string& op_name) {
    const char* env = std::getenv("OPS_FFT_TEST_DATA_ROOT");
    if (env && std::strlen(env) > 0) {
        return std::string(env) + "/" + op_name + "/tests/" + op_name + "_data";
    }
    char exe_path[4096] = {};
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len > 0) {
        exe_path[len] = '\0';
        std::string path(exe_path);
        for (int i = 0; i < 3; i++) {
            std::string::size_type pos = path.rfind('/');
            if (pos != std::string::npos) path = path.substr(0, pos);
        }
        // 推导结果自校验（issue #593）：固定 3 级上溯仅适配 <root>/x/y/ 两层目录结构，
        // 二进制被部署到非标准层级时推导错位，后续仅报 Cannot open 而根因不可见；
        // 目录不存在时打印实际推导路径与 OPS_FFT_TEST_DATA_ROOT 设置提示
        std::string derived = path + "/src/" + op_name + "/tests/" + op_name + "_data";
        if (access(derived.c_str(), F_OK) != 0) {
            std::cerr << "  [WARN] derived test data dir does not exist: " << derived
                      << " (binary may not be deployed at <repo>/x/y/ depth); set OPS_FFT_TEST_DATA_ROOT"
                      << " to <repo>/src to override" << std::endl;
        }
        return derived;
    }
    // 回退分支（issue #593）：readlink 失败时不再静默回退相对路径，打印回退目录与
    // 设置提示，避免 gen/compare 全量失败时根因（目录推导失败）不可见
    std::cerr << "  [WARN] readlink /proc/self/exe failed, falling back to relative dir '" << op_name
              << "_data'; set OPS_FFT_TEST_DATA_ROOT to <repo>/src" << std::endl;
    return op_name + "_data";
}

// shell 单引号包装（issue #335）：OPS_FFT_TEST_DATA_ROOT 与数据目录可经环境
// 变量或仓库检出路径引入空格/shell 元字符，拼接进 system()/popen() 命令前
// 统一包装，避免被拆参或当命令语法执行（含单引号转义）
inline std::string ShellQuote(const std::string& raw) {
    std::string out = "'";
    for (char c : raw) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

// Build the --cases argument restricted to the cases this binary actually runs
// (issue #345): gen/compare 必须只覆盖本架构用例集，否则 compare_data.py 的
// 两架构并集 configs 会让脚本退出码恒为 1（诊断信号被空触发），并为对端架构
// 专属超大 shape 白做 golden。用例名来自静态用例表（字母/数字/下划线），
// 经 ShellQuote 包装后拼接。
template <typename CaseT>
inline std::string BuildCasesArg(const std::vector<CaseT>& cases) {
    std::string joined;
    for (const auto& tc : cases) {
        if (!joined.empty()) joined += ",";
        joined += tc.name;
    }
    return " --cases=" + ShellQuote(joined);
}

// Batch generate all test data (one Python call)
// 退出码检查（issue #212）：gen_data.py 失败（缺 torch/numpy/脚本异常）原先
// 无感知，后续比对可能误用旧数据。失败时停止本批次。
inline bool BatchGenAllData(const std::string& data_dir, const std::string& cases_arg = "") {
    std::string cmd = "cd " + ShellQuote(data_dir) + " && PYTHONPATH=" + ShellQuote(data_dir + "/../../common/host")
                      + " TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u gen_data.py" + cases_arg;
    int genRes = system(cmd.c_str());
    if (genRes != 0) {
        // system() 返回 wait status：脚本正常退出时取高 8 位的真实退出码（与下方 compare 路径
        // 的 WEXITSTATUS 口径一致），否则原始 status 会被误读成 768 之类的数值
        int genExit = WIFEXITED(genRes) ? WEXITSTATUS(genRes) : -1;
        std::cerr << "[ERROR] gen_data.py failed (exit=" << genExit << ") in " << data_dir
                  << "; skipping this batch." << std::endl;
        return false;
    }
    return true;
}

// 异常退出兜底清理的登记表：RunBatchTests 执行前登记 (数据目录, 用例名)，test_common.cpp 的
// ExitCleanupHandler 只清理这些用例的自有产物，与 CleanupCaseData 同口径（#374 之后正常
// 收尾已不再做通配删除，兜底路径不应扩大范围）。登记表在堆上常驻：函数级静态对象若晚于
// atexit 注册才构造，会先于兜底处理函数析构。
inline std::vector<std::pair<std::string, std::string>>& ExecutedCaseRegistry() {
    static auto* registry = new std::vector<std::pair<std::string, std::string>>();
    return *registry;
}

// Match test_helper.cleanup_case: remove only one case's owned artifacts.
inline void RemoveOwnedCaseFiles(const std::string& data_dir, const std::string& case_name) {
    for (const char* suffix : {"input", "golden", "golden_forward", "output"}) {
        std::string path = data_dir + "/" + case_name + "_" + suffix + ".bin";
        std::remove(path.c_str());
    }
}

// Match test_helper.cleanup_case: remove only the executed cases' owned artifacts.
template <typename CaseT>
inline void CleanupCaseData(const std::string& data_dir, const std::vector<CaseT>& cases) {
    for (const auto& tc : cases) {
        RemoveOwnedCaseFiles(data_dir, tc.name);
    }
}

// Batch compare all cases (one Python call), returns map of name -> (passed, detail)
// plus the compare script's exit status (issue #316)
struct CompareResult {
    bool passed;
    std::string detail;
};

struct BatchCompareOutcome {
    std::map<std::string, CompareResult> cases;
    // compare_data.py 退出码（test_helper 约定：任一用例失败为 1，脚本异常中断
    // 为非 0 且通常无完整输出）；0 = 正常结束
    int scriptExit = 0;
};

inline BatchCompareOutcome BatchCompareAllData(const std::string& data_dir,
                                               const std::string& cases_arg = "") {
    BatchCompareOutcome outcome;
    auto& results = outcome.cases;
    std::string cmd = "cd " + ShellQuote(data_dir) + " && PYTHONPATH=" + ShellQuote(data_dir + "/../../common/host")
                      + " TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u compare_data.py" + cases_arg;
    std::string output;
    std::array<char, 4096> buffer;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::cerr << "[compare] popen failed for command: " << cmd << "\n";
        outcome.scriptExit = -1;
        return outcome;
    }
    while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
        output += buffer.data();
    }
    // pclose 退出码检查（issue #316）：原先返回值丢弃，脚本级失败（import 失败、
    // 路径错误等异常中断）被静默吞掉，失败根因被“解析到的失败用例数”掩盖；
    // 区分用例级失败（退出 1 但有可解析结果）与脚本级失败（非 0 且无结果）
    int script_status = pclose(pipe);
    if (WIFEXITED(script_status)) {
        outcome.scriptExit = WEXITSTATUS(script_status);
    } else {
        outcome.scriptExit = -1;
    }
    if (outcome.scriptExit != 0) {
        std::cerr << "[compare] compare_data.py exited with status " << outcome.scriptExit
                  << " (script-level failure; missing entries below may be caused by it)" << std::endl;
    }

    std::istringstream iss(output);
    std::string line;
    while (std::getline(iss, line)) {
        const bool passed = line.find("[PASS] ") == 0;
        if (!passed && line.find("[FAIL] ") != 0) continue;
        const size_t name_start = 7;
        const size_t colon = line.find(':', name_start);
        if (colon == std::string::npos) continue;
        std::string name = line.substr(name_start, colon - name_start);
        std::string detail = line.substr(colon + 1);
        if (!detail.empty() && detail.front() == ' ') detail.erase(0, 1);
        if (!name.empty()) {
            while (!name.empty() && name.back() == ' ') name.pop_back();
            while (!name.empty() && name.front() == ' ') name.erase(name.begin());
            auto entry = results.emplace(name, CompareResult{passed, detail});
            if (!entry.second && !passed) {
                entry.first->second = {false, detail};
            }
        }
    }
    return outcome;
}

inline bool IsBatchCaseNameValid(const std::string& name) {
    const char* whitespace = " \t\r\n\v\f";
    return !name.empty() && name != "." && name != ".." &&
           name.find_first_of(",/\\:") == std::string::npos &&
           name.find_first_not_of(whitespace) == 0 &&
           name.find_last_not_of(whitespace) == name.size() - 1;
}

template <typename CaseT>
inline bool ValidateBatchCases(const std::vector<CaseT>& cases, TestStats& stats) {
    // An empty --cases value makes the Python scripts run every registered case.
    if (cases.empty()) {
        return false;
    }
    // Python splits --cases on commas and strips each name before selection.
    for (const auto& tc : cases) {
        const std::string name = tc.name;
        if (!IsBatchCaseNameValid(name)) {
            TEST_CASE_FAIL_DETAIL(stats, name, "Invalid batch case name");
            return false;
        }
    }
    return true;
}

template <typename CaseT>
inline bool HasUnexplainedCompareExit(const BatchCompareOutcome& compare, const std::vector<CaseT>& cases) {
    // A normal mismatch exits 1 and already has a failed case. A nonzero exit
    // with only PASS results would otherwise go unreported in the test stats.
    return compare.scriptExit != 0 &&
        std::all_of(cases.begin(), cases.end(), [&compare](const CaseT& tc) {
            const auto it = compare.cases.find(tc.name);
            return it != compare.cases.end() && it->second.passed;
        });
}

// Generic batch test runner: gen all → run all → compare all → report → cleanup
// CaseT: test case struct type (must have .name field)
// RunFunc: bool(aclrtStream, const CaseT&) — returns true on NPU success
template <typename CaseT, typename RunFunc>
inline void RunBatchTests(aclrtStream stream, TestStats& stats,
                           const std::string& op_name,
                           const std::vector<CaseT>& cases,
                           RunFunc run_func) {
    if (!ValidateBatchCases(cases, stats)) {
        return;
    }
    std::string data_dir = GetDataRoot(op_name);
    for (const auto& tc : cases) {
        ExecutedCaseRegistry().emplace_back(data_dir, tc.name);
    }

    // issue #345：仅对本架构实际运行的用例做 golden 生成与比对
    std::string cases_arg = BuildCasesArg(cases);
    if (!BatchGenAllData(data_dir, cases_arg)) {
        for (const auto& tc : cases) {
            TEST_CASE_FAIL_DETAIL(stats, tc.name, "Golden data generation failed");
        }
        CleanupCaseData(data_dir, cases);
        return;
    }

    std::vector<bool> npu_success;
    npu_success.reserve(cases.size());
    for (const auto& tc : cases) {
        npu_success.push_back(run_func(stream, tc));
    }

    auto compare = BatchCompareAllData(data_dir, cases_arg);
    const auto& compare_results = compare.cases;
    const bool inconsistentExit = HasUnexplainedCompareExit(compare, cases);

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& tc = cases[i];
        std::cout << "[RUN] " << tc.name << std::endl;
        if (!npu_success[i]) {
            // 失败原因见上方 run_func 各失败分支的 [ERROR] 诊断输出（issue #400）
            TEST_CASE_FAIL_DETAIL(stats, tc.name, "NPU execution failed (see [ERROR] diagnostics above)");
            continue;
        }
        auto it = compare_results.find(tc.name);
        if (it == compare_results.end()) {
            // 缺失条目附带脚本级失败信息（issue #316）：区分脚本异常中断
            // （scriptExit != 0）与用例名不匹配
            if (compare.scriptExit != 0) {
                TEST_CASE_FAIL_DETAIL(stats, tc.name,
                    "No compare result (script exited " + std::to_string(compare.scriptExit) + ")");
            } else {
                TEST_CASE_FAIL_DETAIL(stats, tc.name, "No compare result found");
            }
            continue;
        }
        if (inconsistentExit) {
            TEST_CASE_FAIL_DETAIL(stats, tc.name, "Comparison script exited " + std::to_string(compare.scriptExit));
        } else if (it->second.passed) {
            TEST_CASE_PASS_DETAIL(stats, tc.name, it->second.detail);
        } else {
            TEST_CASE_FAIL_DETAIL(stats, tc.name, it->second.detail);
        }
    }

    CleanupCaseData(data_dir, cases);
}

} // namespace OpsFftTest

#endif // CANN_OPS_FFT_TEST_COMMON_H
