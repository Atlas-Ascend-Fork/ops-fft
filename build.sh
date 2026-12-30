#!/bin/bash

#-----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#-----------------------------------------------------------------------------

##############################################################################
# ops-fft Build Script
#
# 使用方法:
#   ./build.sh [OPTIONS]
#
# 选项:
#   --ops=OP_LIST       指定要编译的算子列表 (逗号分隔)
#   --run               编译后执行测试
#   --pkg               编译并打包成 .run 文件
#   --soc=SOC           指定目标 SoC 型号 (支持: Ascend950、Ascend910B、
#                       Ascend910_93，支持小写输入)
#   -j[N]               编译线程数，默认为 8，例如: -j16
#   --test-timeout=N    测试超时时间（秒），默认为 300
#   --test=TEST_FILTER  按过滤条件只运行指定测试（逗号分隔，如 fft1_d）
#   -v, --verbose       输出详细构建日志
#   --make_clean        清理构建产物
#   --cann_3rd_lib_path=PATH
#                       指定 CANN 三方依赖目录 (默认: ./third_party)
#   -h, --help          显示帮助信息
#
# 行为说明:
#   无参数                          编译所有算子，不执行测试
#   --ops=rfft1_d                  只编译 rfft1_d 算子，不执行测试
#   --ops=rfft1_d,irfft1_d         编译 rfft1_d 和 irfft1_d 算子，不执行测试
#   --run                          编译所有算子，并执行所有算子的测试
#   --ops=rfft1_d --run            编译 rfft1_d 算子，并执行 rfft1_d 算子的测试
#   --ops=rfft1_d,irfft1_d --run   编译 rfft1_d,irfft1_d 算子，并执行这些算子的测试
#   --pkg                          编译所有算子并打包成 .run 文件 (默认 SoC: Ascend950)
#   --ops=rfft1_d --pkg            编译 rfft1_d 算子并打包成 .run 文件
#   --soc=ascend950 --pkg          为 Ascend950 芯片打包 (支持小写)
#   -j16                           使用 16 个线程编译
#
# 示例:
#   ./build.sh                            # 编译所有算子 (默认 8 线程)
#   ./build.sh --ops=rfft1_d              # 只编译 rfft1_d 算子
#   ./build.sh -j16                       # 使用 16 线程编译所有算子
#   ./build.sh --run                      # 编译所有算子并执行测试
#   ./build.sh --ops=rfft1_d --run        # 编译 rfft1_d 算子并执行测试
#   ./build.sh --pkg                      # 编译所有算子并打包 (默认: Ascend950)
#   ./build.sh --ops=rfft1_d --pkg        # 编译 rfft1_d 算子并打包
#   ./build.sh --soc=ascend950 --pkg      # 为 Ascend950 打包 (支持小写输入)
#   ./build.sh --test-timeout=600 --run   # Run tests with 600s timeout
#
# 支持的 SoC 型号:
#   Ascend950   (dav-3510, 默认)
#   Ascend910B  (dav-2201)
#   Ascend910_93(dav-2201)
# 注: Ascend910、Ascend310P、Ascend310B 可识别但当前版本暂不支持构建
##############################################################################

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 默认参数
BUILD_OPERATORS="all"
RUN_TESTS=false
ENABLE_PACKAGE=false
SOC_NAME="Ascend950"  # 默认 SoC 型号
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 尽早校验仓库完整性，避免在错误目录下构建无关工程（issue #83）
if [ ! -f "${SCRIPT_DIR}/CMakeLists.txt" ]; then
    echo -e "${RED}错误: ${SCRIPT_DIR} 下未找到 CMakeLists.txt，请确认脚本位于 ops-fft 仓库根目录${NC}" >&2
    exit 1
fi
# 构建目录基于脚本绝对路径拼接，支持从任意工作目录调用本脚本（issue #83）
BUILD_DIR="${SCRIPT_DIR}/build"
THREAD_NUM=8  # 默认编译线程数
# CPU 核数可靠探测（issue #195）：原管道 `cat /proc/cpuinfo | grep | wc -l` 的
# 退出码取决于最后的 wc（几乎恒成功），|| 兜底不可达；无 /proc/cpuinfo 环境
# 会得到 CORE_NUMS=0 并以 -j0 构建。改为 nproc → getconf → /proc/cpuinfo → 4。
# 命令替换内部补 || true（PR #93 检视修正 + issue #199 补齐 2/3 级）：本脚本顶部
# set -e，命令替换非零退出会连同其所在赋值语句一起使脚本中止（如极端环境下
# nproc 不存在/失败、getconf 不存在、/proc/cpuinfo 缺失或无 "processor" 行时
# grep -c 以退出码 1 结束），兜底链根本不会执行，CORE_NUMS=4 终极兜底不可达
CORE_NUMS=$(nproc 2>/dev/null || true)
if [ -z "$CORE_NUMS" ] || [ "$CORE_NUMS" -lt 1 ] 2>/dev/null; then
    CORE_NUMS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)
fi
if [ -z "$CORE_NUMS" ] || [ "$CORE_NUMS" -lt 1 ] 2>/dev/null; then
    CORE_NUMS=$(cat /proc/cpuinfo 2>/dev/null | grep -c "processor" || true)
fi
if [ -z "$CORE_NUMS" ] || [ "$CORE_NUMS" -lt 1 ] 2>/dev/null; then
    CORE_NUMS=4
fi
TEST_TIMEOUT=300  # 默认测试超时时间（秒）
BUILD_OUT_DIR="${SCRIPT_DIR}/build_out"
VERBOSE=""
CANN_3RD_LIB_PATH="${SCRIPT_DIR}/third_party"
TEST_FILTER=""  # 测试过滤器（逗号分隔的算子名称，如 "fft1_d"）

# 设置 _ASCEND_INSTALL_PATH（优先级：ASCEND_INSTALL_PATH > ASCEND_HOME_PATH > 默认值）
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

# 统一导出 ASCEND_HOME_PATH，使后续 check_ascend_env 与 CMake 均可使用
export ASCEND_HOME_PATH="${_ASCEND_INSTALL_PATH}"

# SoC 名称映射到完整的 SOC_VERSION（CANN ASC 编译器要求的格式）
get_soc_version() {
    local soc_name="$1"
    local soc_lower=$(echo "$soc_name" | tr '[:upper:]' '[:lower:]')

    # 映射表：友好名称 -> CANN 期望的完整版本标识
    case "$soc_lower" in
        "ascend950")
            echo "Ascend950"
            ;;
        "ascend910b"|"ascend910_b")
            echo "Ascend910B"
            ;;
        "ascend910_93")
            echo "Ascend910_93"
            ;;
        "ascend910")
            echo "Ascend910"
            ;;
        "ascend310p"|"ascend310_p")
            echo "Ascend310P"
            ;;
        "ascend310b"|"ascend310_b")
            echo "Ascend310B"
            ;;
        *)
            log_error "Unknown SoC: '${soc_name}'. Recognized SoCs: Ascend950, Ascend910B, Ascend910_93, Ascend910, Ascend310P, Ascend310B" >&2
            exit 1
            ;;
    esac
}

# SoC 名称映射到 NPU 架构标识（决定 CMake arch 目录选择）
# issue #257：映射收敛至 cmake/soc_map.cmake 单一事实源，此处经脚本模式查询，
# 不再自维护第二份映射；未识别的 SoC 返回非零并由调用方报错
soc_to_npu_arch() {
    local soc_name="$1"
    local query_result=""
    # 先检查 cmake -P 的退出状态，再取标准输出末行，避免管道掩盖查询失败。
    # 查询失败/未识别均以 UNSUPPORTED_SOC 哨兵回传，调用方显式报错（不触发 set -e）。
    # 查询使用形参而非全局 SOC_NAME（issue #291）：形参契约失效时函数一旦被
    # 复用或以其它值调用，会静默查询错误 SoC 的映射；soc_lower 死变量一并删除
    # issue #304：stdout 只回传哨兵值，报错由唯一调用方单次输出——原 log_error
    # 的裸 echo 经命令替换与 UNSUPPORTED_SOC 一同被捕获，多行垃圾值进入
    # -DASCEND_NPU_ARCH，报错延迟到 cmake 阶段且信息混乱
    if ! query_result=$(cmake -DSOC_NAME="${soc_name}" -P "$SCRIPT_DIR/cmake/soc_map.cmake" 2>/dev/null); then
        echo "UNSUPPORTED_SOC"
        return 0
    fi
    query_result="${query_result##*$'\n'}"
    if [ -z "$query_result" ] || [ "$query_result" = "UNSUPPORTED_SOC" ]; then
        echo "UNSUPPORTED_SOC"
        return 0
    fi
    echo "$query_result"
}

# 检查 ASCEND 环境变量
check_ascend_env() {
    log_info "Checking ASCEND environment..."

    if [ ! -d "${ASCEND_HOME_PATH}" ]; then
        log_error "ASCEND_HOME_PATH directory does not exist: ${ASCEND_HOME_PATH}"
        echo ""
        echo "Please source the CANN environment script:"
        echo "  source /usr/local/Ascend/cann/set_env.sh"
        echo "or set ASCEND_INSTALL_PATH / ASCEND_HOME_PATH manually."
        echo ""
        echo "Then run build.sh again."
        exit 1
    fi

    # Keep the selected SDK relative to the caller, not the later build directory.
    if [[ "${ASCEND_HOME_PATH}" != /* ]]; then
        ASCEND_HOME_PATH="$(pwd -P)/${ASCEND_HOME_PATH}"
    fi
    log_success "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
}

# 日志函数（统一接口）
log() {
    local level=$1
    local msg=$2
    local color=""
    local prefix=""

    case $level in
        info)
            color="${BLUE}"
            prefix="[INFO]"
            ;;
        success)
            color="${GREEN}"
            prefix="[SUCCESS]"
            ;;
        warning)
            color="${YELLOW}"
            prefix="[WARNING]"
            ;;
        error)
            color="${RED}"
            prefix="[ERROR]"
            ;;
        verbose)
            if [ -z "$VERBOSE" ]; then
                return
            fi
            color="${BLUE}"
            prefix="[VERBOSE]"
            ;;
        *)
            color="${NC}"
            prefix="[LOG]"
            ;;
    esac

    # 日志统一输出到 stderr（issue 修复口径与 #304 一致）：get_soc_version 在
    # 命令替换 $( ... ) 中调用 log_error，裸 echo 的错误信息会与映射结果一同被
    # 捕获进变量、随子 shell exit 丢弃，导致 `./build.sh --soc=<未知型号>` 静默
    # 失败；stderr 不参与命令替换取值，构建日志走 stderr 亦是脚本惯例
    echo -e "${color}${prefix}${NC} ${msg}" >&2
}

# 兼容性别名
log_info() { log info "$1"; }
log_success() { log success "$1"; }
log_warning() { log warning "$1"; }
log_error() { log error "$1"; }
log_verbose() { log verbose "$1"; }

# 显示帮助信息
show_help() {
    cat << EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --ops=OP_LIST       Specify operators to build (comma-separated)
  --run               Run tests after build
  --test=TEST_FILTER  Run only specified test(s) (comma-separated, e.g., fft1_d)
  --pkg               Build package (.run file)
  --soc=SOC           Target SoC model (default: Ascend950, case-insensitive)
  -j[N]               Number of compile threads (default: 8), e.g., -j16
  --test-timeout=N    Test timeout in seconds (default: 300)
  --cann_3rd_lib_path=PATH
                      CANN third-party dependency path (default: ./third_party)
  -h, --help          Show this help message
  -v, --verbose       Verbose output
  --make_clean        Clean build artifacts

Supported SoC models:
  Ascend950     (dav-3510, default)
  Ascend910B    (dav-2201)
  Ascend910_93  (dav-2201)

Note: Ascend910, Ascend310P and Ascend310B are recognized but not supported for building.
      Other SoC models are not supported.

Examples:
  $(basename "$0")                              # Build all operators (default 8 threads)
  $(basename "$0") --ops=rfft1_d                # Build only 'rfft1_d' operator
  $(basename "$0") --ops=rfft1_d,irfft1_d       # Build 'rfft1_d' and 'irfft1_d' operators
  $(basename "$0") -j16                         # Build with 16 threads
  $(basename "$0") --run                        # Build all and run tests
  $(basename "$0") --ops=rfft1_d --run          # Build 'rfft1_d' and run tests
  $(basename "$0") --pkg                        # Build package (default SoC: Ascend950)
  $(basename "$0") --ops=rfft1_d --pkg          # Build 'rfft1_d' and package
  $(basename "$0") --soc=Ascend950 --pkg        # Build package for Ascend950
  $(basename "$0") --soc=Ascend910B --pkg       # Build package for Ascend910B
  $(basename "$0") --soc=ascend950 --pkg        # Build package (lowercase also works)
  $(basename "$0") --cann_3rd_lib_path=/path    # Specify CANN third-party dependencies
  $(basename "$0") --test-timeout=600 --run     # Run tests with 600s timeout
  $(basename "$0") --make_clean                 # Clean build artifacts

EOF
}

# 解析逗号分隔的算子列表
parse_operators() {
    local ops_str=$1
    if [ "$ops_str" = "all" ]; then
        echo "all"
    else
        # 末尾补 "," 保留尾随空段（如 "fft1_d,"），避免 read -ra 吞掉空算子名
        local ops_arr=()
        IFS=',' read -ra ops_arr <<< "${ops_str},"
        printf '%s\n' "${ops_arr[@]}"
    fi
}

# 获取所有可用的算子
# 可移植写法（issue #268）：原 `find -printf` 为 GNU findutils 专有选项，BSD find
# （macOS）不支持且报错曾被 2>/dev/null 吞掉，导致 --ops 校验在 macOS 上以
# "Invalid operators" 误导性失败；glob 展开不依赖 find 实现，失败可见
get_available_operators() {
    # 仅算子目录（issue #334）：以 CMakeLists.txt 存在为准，src/common 等公共
    # 目录不再列为可选算子（否则 --ops=common 通过校验却注册 0 个算子）
    for d in "$SCRIPT_DIR"/src/*/; do
        [ -f "$d/CMakeLists.txt" ] && basename "$d"
    done | sort
}

# 验证指定的算子是否存在
validate_operators() {
    local ops=("$@")
    local available_ops=($(get_available_operators))
    local invalid_ops=()
    local op=""
    local found=false
    local avail_op=""

    if [ ${#ops[@]} -eq 0 ]; then
        log_error "--ops requires a non-empty operator list; use --ops=all to build all operators"
        exit 1
    fi

    for op in "${ops[@]}"; do
        op="${op#"${op%%[![:space:]]*}"}"
        op="${op%"${op##*[![:space:]]}"}"
        if [ -z "$op" ]; then
            local empty_err="--ops contains an empty operator name;"
            log_error "${empty_err} remove leading, trailing, or consecutive commas"
            exit 1
        fi
        found=false
        for avail_op in "${available_ops[@]}"; do
            if [ "$op" = "$avail_op" ]; then
                found=true
                break
            fi
        done
        if [ "$found" = false ]; then
            invalid_ops+=("$op")
        fi
    done

    if [ ${#invalid_ops[@]} -gt 0 ]; then
        log_error "Invalid operators: ${invalid_ops[*]}"
        log_info "Available operators: ${available_ops[*]}"
        exit 1
    fi
}

# 清理构建目录
clean_build() {
    if [ -d "$BUILD_DIR" ]; then
        rm -rf "$BUILD_DIR"
        log_success "Build directory cleaned"
    else
        log_warning "Build directory does not exist, nothing to clean"
    fi
}

clean_build_out() {
    if [ -d "${BUILD_OUT_DIR}" ]; then
        rm -rf "${BUILD_OUT_DIR}"
        log_success "build_out directory cleaned"
    else
        log_info "build_out directory does not exist, nothing to clean"
    fi
}

# 构建项目
build_project() {
    log_info "Starting build..."

    # 创建构建目录
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"

    # 配置CMake
    log_info "Configuring CMake..."
    local cmake_args=()

    if [ "$BUILD_OPERATORS" != "all" ]; then
        cmake_args+=(-DENABLED_OPERATORS="${BUILD_OPERATORS}")
        log_info "Enabled operators: ${BUILD_OPERATORS}"
    else
        cmake_args+=(-DENABLED_OPERATORS="")
        log_info "All operators enabled"
    fi

    # 如果需要运行测试，启用测试编译
    if [ "$RUN_TESTS" = true ]; then
        cmake_args+=(-DBUILD_TESTING=ON)
        log_info "Test compilation: ENABLED"
    else
        cmake_args+=(-DBUILD_TESTING=OFF)
        log_info "Test compilation: DISABLED"
    fi

    # 如果需要打包，启用打包（显式传递 OFF 防止缓存）
    if [ "$ENABLE_PACKAGE" = true ]; then
        cmake_args+=(-DENABLE_PACKAGE=ON)
        log_info "Package generation: ENABLED"
    else
        cmake_args+=(-DENABLE_PACKAGE=OFF)
    fi

    # 传递 SoC 型号和 ASCEND 路径
    # SOC_VERSION: ASC 编译器期望简化格式（如 ascend950，不是 ascend950dt_9595）
    # ASCEND_SOC: init_env.cmake 用于映射 NPU 架构
    SOC_NAME_LOWER=$(echo "${SOC_NAME}" | tr '[:upper:]' '[:lower:]')
    cmake_args+=(-DSOC_VERSION="${SOC_NAME_LOWER}")
    NPU_ARCH=$(soc_to_npu_arch "$SOC_NAME")
    # 哨兵值显式失败（issue #304）：Ascend310B 等被 get_soc_version 识别但
    # soc_map 无映射的 SoC，此前多行垃圾值随 NPU_ARCH 进入 cmake 参数、报错
    # 延迟到 cmake 阶段且信息混乱；现在参数准备阶段即单次清晰失败
    if [ "$NPU_ARCH" = "UNSUPPORTED_SOC" ]; then
        log_error "SoC '${SOC_NAME}' has no NPU arch mapping and is not supported for building (see cmake/soc_map.cmake)"
        exit 1
    fi
    cmake_args+=(-DASCEND_NPU_ARCH="${NPU_ARCH}")
    cmake_args+=(-DASCEND_SOC="${SOC_NAME}")
    cmake_args+=(-DASCEND_HOME_PATH="${ASCEND_HOME_PATH}")
    log_info "Target SoC: ${SOC_NAME}"
    log_info "  -> SOC_VERSION: ${SOC_NAME_LOWER} (for ASC compiler)"
    log_info "  -> ASCEND_NPU_ARCH: ${NPU_ARCH} (for arch dir selection)"
    log_info "  -> ASCEND_SOC: ${SOC_NAME} (for NPU arch mapping)"
    log_info "ASCEND path: ${ASCEND_HOME_PATH}"

    cmake_args+=(-DCANN_3RD_LIB_PATH="${CANN_3RD_LIB_PATH}")

    cmake "${cmake_args[@]}" ..

    # 编译
    log_info "Compiling with ${THREAD_NUM} threads..."
    # 临时禁用 set -e，手动处理错误（同 run_tests 的既有模式），
    # 使下面的失败提示真正可达（issue #109）
    set +e
    cmake --build . -j${THREAD_NUM} ${VERBOSE}
    build_result=$?
    set -e

    if [ $build_result -eq 0 ]; then
        log_success "Build succeeded"
    else
        log_error "Build failed"
        exit 1
    fi

    cd "$SCRIPT_DIR"
}

# 打包
build_package() {
    log_info "Building package..."

    cd "$BUILD_DIR"

    # 运行 ctest package target
    log_info "Running CPack..."
    # 临时禁用 set -e，手动处理错误（同 run_tests 的既有模式），
    # 使下面的失败提示真正可达（issue #109）
    set +e
    cpack
    cpack_result=$?
    set -e

    if [ $cpack_result -eq 0 ]; then
        log_success "Package created successfully"
        # 从 CPackConfig.cmake 读取实际打包输出目录（issue #315 支持自定义 CMAKE_INSTALL_PREFIX），
        # 未配置或解析为空时回退至源码根 build_out/
        local package_dir=""
        if [ -f "$BUILD_DIR/CPackConfig.cmake" ]; then
            package_dir=$(sed -n 's/^set(CPACK_PACKAGE_DIRECTORY "\(.*\)")$/\1/p' "$BUILD_DIR/CPackConfig.cmake" | head -n 1)
        fi
        if [ -z "$package_dir" ]; then
            package_dir="$SCRIPT_DIR/build_out"
        fi
        # build_out 下可能留有其他 SoC/版本的旧包；取最新生成的那个，而不是字母序第一个
        local run_file=""
        run_file=$(ls -t -- "$package_dir"/*.run 2>/dev/null | head -n 1 || true)
        if [ -n "$run_file" ]; then
            log_success "Package file: $run_file"
        else
            log_error "Package file not found under $package_dir"
            exit 1
        fi
    else
        log_error "Package creation failed"
        exit 1
    fi

    cd "$SCRIPT_DIR"
}

find_test_python() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" &> /dev/null; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

# 运行测试
run_tests() {
    log_info "Running tests (timeout: ${TEST_TIMEOUT}s)..."

    cd "$BUILD_DIR" || {
        log_error "Build directory not found: $BUILD_DIR"
        exit 1
    }

    # 检查测试可执行文件
    if [ ! -f "./tests/all_ops_test" ]; then
        log_error "Test executable not found: ./tests/all_ops_test"
        log_error "Please build the project first with: ./build.sh --run"
        exit 1
    fi

    # 临时禁用 set -e，手动处理错误
    set +e
    if [ -n "$TEST_FILTER" ]; then
        log_info "Test filter: ${TEST_FILTER}"
        export OPS_FFT_TEST_FILTER="${TEST_FILTER}"
    fi

    export OPS_FFT_TEST_DATA_ROOT="$SCRIPT_DIR/src"
    test_result=0
    if ! command -v timeout > /dev/null 2>&1; then
        # timeout 为 GNU coreutils 专属（issue #332）：macOS 默认无该命令，
        # 原样执行报 127 会被误读为"NPU test failed"而非缺少依赖，给出明确
        # 提示并按既有失败聚合口径记录
        log_error "command 'timeout' (GNU coreutils) not found; install coreutils (e.g. 'brew install coreutils') to run tests"
        test_result=127
    else
        timeout -k 1s ${TEST_TIMEOUT}s ./tests/all_ops_test 2>&1
        test_result=$?
    fi
    set -e

    cd "$SCRIPT_DIR"

    # 超时判定精确化（issue #256）：仅 124 为命令超时；125=timeout 自身失败、
    # 126/127=命令不可执行、>128=信号终止（如 139 段错误），均按测试失败上报
    # 原始退出码，避免段错误被误报成超时误导排查
    # NPU 失败不立即退出（issue #255）：仍执行后续 pytest 回归目录，最后统一退出
    npu_failed=0
    if [ $test_result -eq 124 ]; then
        log_error "Test timeout (${TEST_TIMEOUT}s exceeded)"
        npu_failed=1
    elif [ $test_result -ne 0 ]; then
        log_error "NPU test failed (exit code: $test_result)"
        npu_failed=1
    fi
    # host/python 两个 pytest 回归目录（issue #255）：随 --run 自动执行，
    # 保证存量用例"有人跑"；pytest 未安装时跳过并告警，不影响 NPU 测试结论
    local python_cmd
    if python_cmd=$(find_test_python) && "$python_cmd" -m pytest --version &> /dev/null; then
        for pt_dir in tests/host tests/python; do
            if [ -d "$SCRIPT_DIR/$pt_dir" ] && ls "$SCRIPT_DIR/$pt_dir"/test_*.py &> /dev/null; then
                log_info "Running pytest suite: $pt_dir"
                # 同上（issue #285）：pytest 失败不得中止后续回归目录
                set +e
                (cd "$SCRIPT_DIR" && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$python_cmd" -m pytest -q "$pt_dir")
                pytest_result=$?
                set -e
                if [ $pytest_result -ne 0 ]; then
                    log_error "pytest suite failed: $pt_dir (exit code: $pytest_result)"
                    npu_failed=1
                fi
            fi
        done
    else
        log_warning "pytest not installed, skipping host/python regression suites (pip install pytest)"
    fi

    # Bash regression tests do not require pytest.
    for sh_test in "$SCRIPT_DIR/tests/scripts"/test_*.sh; do
        [ -f "$sh_test" ] || continue
        log_info "Running bash test: $sh_test"
        # set -e 下失败即中止会跳过诊断日志与后续套件（issue #285）：
        # 沿用本文件 cmake/cpack 段的 set +e/手动判码/set -e 模式，
        # 保证"失败不立即退出、聚合后统一退出"（issue #255）可达
        set +e
        bash "$sh_test"
        sh_result=$?
        set -e
        if [ $sh_result -ne 0 ]; then
            log_error "bash test failed: $sh_test (exit code: $sh_result)"
            npu_failed=1
        fi
    done

    if [ $npu_failed -ne 0 ]; then
        exit 1
    fi
    log_success "All tests passed"
}

resolve_path() {
    local raw="$1"
    if realpath -m -- "$raw" 2>/dev/null; then
        return 0
    fi
    if [ -e "$raw" ]; then
        realpath -- "$raw"
        return $?
    fi
    local dir base
    dir="$(dirname -- "$raw")"
    base="$(basename -- "$raw")"
    if [ -d "$dir" ]; then
        printf '%s/%s\n' "$(CDPATH= cd -- "$dir" && pwd -P)" "$base"
    else
        case "$raw" in
            /*) printf '%s\n' "$raw" ;;
            *) printf '%s/%s\n' "$(pwd -P)" "$raw" ;;
        esac
    fi
}

# 校验并规范化 --ops 参数值，拒绝空列表与空算子段
normalize_ops_argument() {
    local raw_ops="$1"
    local normalized_ops=""
    normalized_ops=$(printf '%s' "${raw_ops}" | LC_ALL=C tr -d ',[:space:]')
    if [ -z "${normalized_ops}" ]; then
        log_error "--ops requires a non-empty operator list; use --ops=all to build all operators"
        exit 1
    fi
    local trimmed_ops=""
    trimmed_ops=$(
        printf '%s' "${raw_ops}" | LC_ALL=C sed -E \
            's/^[[:space:]]+//; s/[[:space:]]+$//; s/[[:space:]]*,[[:space:]]*/,/g'
    )
    case ",${trimmed_ops}," in
        *,,*)
            local empty_err="--ops contains an empty operator name;"
            log_error "${empty_err} remove leading, trailing, or consecutive commas"
            exit 1
            ;;
    esac
    BUILD_OPERATORS="${trimmed_ops}"
}

# 解析命令行参数
parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --ops=*)
                normalize_ops_argument "${1#*=}"
                shift
                ;;
            --run)
                RUN_TESTS=true
                shift
                ;;
            --test=*)
                TEST_FILTER="${1#*=}"
                # Align with tests/all_tests.cpp.in (should_run_test splits on ',',
                # normalize_name strips '_', '-', and C-locale std::isspace).
                local normalized_test_filter
                normalized_test_filter=$(printf '%s' "${TEST_FILTER}" | LC_ALL=C tr -d -- '-,_[:space:]')
                if [ -z "${normalized_test_filter}" ]; then
                    log_error "--test requires at least one non-empty filter token; use --run to run all tests"
                    exit 1
                fi
                RUN_TESTS=true
                shift
                ;;
            --pkg)
                ENABLE_PACKAGE=true
                shift
                ;;
            --soc=*)
                # 提取 SoC 型号并标准化（支持小写输入）
                SOC_INPUT="${1#*=}"
                SOC_NAME=$(get_soc_version "${SOC_INPUT}")
                shift
                ;;
            -j*)
                # 提取线程数
                if [[ "$1" == "-j" ]]; then
                    # -j N 的形式
                    if [[ -z "$2" ]]; then
                        log_error "Missing thread number after -j"
                        exit 1
                    fi
                    if [[ "$2" == -* ]]; then
                        local suggested_num="${2#-}"
                        log_error "Invalid thread number: $2 (did you mean -j${suggested_num}?)"
                        exit 1
                    fi
                    THREAD_NUM="$2"
                    shift 2
                else
                    # -jN 的形式
                    THREAD_NUM="${1#-j}"
                    shift
                fi
                if [[ ! "$THREAD_NUM" =~ ^[0-9]+$ ]]; then
                    log_error "non-integer argument: $THREAD_NUM"
                    exit 1
                fi
                # 8583bbc 同款口径：全数字但超出 shell 整数范围时，[ 会使条件为假
                # 而静默绕过校验（stderr 泄漏 integer expression expected），须以
                # 反向比较 + 丢弃 stderr 显式兜底（与 --test-timeout 修复对齐）
                if ! [ "$THREAD_NUM" -gt 0 ] 2>/dev/null; then
                    log_error "Thread number must be a positive integer within the shell's range, got: $THREAD_NUM"
                    exit 1
                fi
                ;;
            --test-timeout=*)
                # 读取测试超时时间（issue #256：非数字或 <=0 会使 timeout 行为异常，
                # 解析后立即校验并给出用法提示）
                TEST_TIMEOUT="${1#*=}"
                if [[ ! "$TEST_TIMEOUT" =~ ^[0-9]+$ ]]; then
                    log_error "non-integer argument for --test-timeout: $TEST_TIMEOUT"
                    exit 1
                fi
                if ! [ "$TEST_TIMEOUT" -gt 0 ] 2>/dev/null; then
                    log_error "Test timeout must be a positive integer within the shell's range, got: $TEST_TIMEOUT"
                    exit 1
                fi
                shift
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            --make_clean)
                clean_build
                clean_build_out
                exit 0
                ;;
            -v|--verbose)
                VERBOSE="-v"
                shift
                ;;
            --cann_3rd_lib_path=*)
                local cann_3rd_val="${1#*=}"
                if [ -z "${cann_3rd_val}" ]; then
                    log_error "--cann_3rd_lib_path requires a non-empty path"
                    exit 1
                fi
                CANN_3RD_LIB_PATH="$(resolve_path "${cann_3rd_val}")"
                shift
                ;;
            *)
                log_error "Unknown option: $1"
                echo ""
                show_help
                exit 1
                ;;
        esac
    done
}

# 检查依赖项
check_dependencies() {
    log_info "Checking dependencies..."

    local missing_deps=0

    # 版本探测失败的依赖按缺失计（与 #195 的 nproc 兜底同口径）：命令存在但
    # `--version` 失败/输出为空（动态库缺失、包装脚本损坏）时，原实现照打
    # "[SUCCESS] ... (version: )" 放行，真实故障被推迟到构建阶段以无关错误
    # 暴露（如损坏的 cmake 在 soc_map 查询处误报 "no NPU arch mapping"）。
    # 探测按「命令退出码非 0 或版本串为空」双条件判定：管道 | head | awk 的
    # 退出码恒为末段 awk 的 0，local 赋值又会再掩码一次，工具自身的失败必须
    # 单独捕获，否则损坏工具向 stdout 打垃圾文本并以非 0 退出时仍假 SUCCESS。
    # 例外：make 是可选依赖，探测失败只告警、不计缺失（与「make 未安装」
    # 同口径；BSD make 不支持 --version，不能因此中止构建）。
    version_probe_failed() {
        # 用法: version_probe_failed <工具名>
        log_error "$1 is installed but '$1 --version' failed or printed nothing (broken installation?)"
        missing_deps=$((missing_deps + 1))
    }

    # 检查cmake
    if ! command -v cmake &> /dev/null; then
        log_error "cmake is not installed"
        missing_deps=$((missing_deps + 1))
    else
        local cmake_out="" cmake_rc=0 cmake_version=""
        cmake_out=$(cmake --version 2>/dev/null) || cmake_rc=$?
        cmake_version=$(printf '%s\n' "$cmake_out" | head -n1 | awk '{print $3}')
        if [ "$cmake_rc" -ne 0 ] || [ -z "$cmake_version" ]; then
            version_probe_failed cmake
        else
            log_success "cmake is installed (version: $cmake_version)"
        fi
    fi

    # 检查make
    if ! command -v make &> /dev/null; then
        log_warning "make is not installed, will use ninja or other generator"
    else
        local make_out="" make_rc=0 make_version=""
        make_out=$(make --version 2>/dev/null) || make_rc=$?
        make_version=$(printf '%s\n' "$make_out" | head -n1)
        if [ "$make_rc" -ne 0 ] || [ -z "$make_version" ]; then
            log_warning "make --version probe failed or printed nothing, will use ninja or other generator"
        else
            log_success "make is installed ($make_version)"
        fi
    fi

    # 检查编译器 (gcc/g++)
    if ! command -v g++ &> /dev/null; then
        log_error "g++ is not installed"
        missing_deps=$((missing_deps + 1))
    else
        local gcc_out="" gcc_rc=0 gcc_version=""
        gcc_out=$(g++ --version 2>/dev/null) || gcc_rc=$?
        gcc_version=$(printf '%s\n' "$gcc_out" | head -n1)
        if [ "$gcc_rc" -ne 0 ] || [ -z "$gcc_version" ]; then
            version_probe_failed "g++"
        else
            log_success "g++ is installed ($gcc_version)"
        fi
    fi

    # 检查ASC编译器
    if ! command -v bisheng &> /dev/null; then
        log_error "ASC compiler (bisheng) is not installed"
        missing_deps=$((missing_deps + 1))
    else
        local asc_out="" asc_rc=0 asc_version=""
        asc_out=$(bisheng --version 2>/dev/null) || asc_rc=$?
        asc_version=$(printf '%s\n' "$asc_out" | head -n1)
        if [ "$asc_rc" -ne 0 ] || [ -z "$asc_version" ]; then
            version_probe_failed bisheng
        else
            log_success "bisheng compiler is installed ($asc_version)"
        fi
    fi

    # 检查Python (用于测试脚本)
    local python_cmd
    if ! python_cmd=$(find_test_python); then
        log_warning "Python is not installed, some test scripts may not run"
    else
        local python_version=""
        if python_version=$("$python_cmd" --version 2>&1) && [ -n "$python_version" ]; then
            log_success "Python is installed ($python_version)"
        else
            log_error "Python is installed but '$python_cmd --version' failed or printed nothing: $python_version"
            missing_deps=$((missing_deps + 1))
        fi
    fi

    if [ $missing_deps -gt 0 ]; then
        log_error "Missing $missing_deps required dependencies, please install and retry"
        exit 1
    fi

    # ASCEND 环境检查（强制要求）
    check_ascend_env

    log_success "All dependencies checked"
}

# 主函数
main() {
    echo "=========================================="
    echo "    ops-fft Build Script"
    echo "=========================================="
    echo ""

    parse_arguments "$@"

    # 依赖检查
    check_dependencies

    # 检查并调整线程数
    if [ "$THREAD_NUM" -gt "$CORE_NUMS" ]; then
        log_warning "Thread num $THREAD_NUM over core num $CORE_NUMS, adjust to $CORE_NUMS"
        THREAD_NUM=$CORE_NUMS
    fi
    # 钳位后下界保护（issue #195）：CORE_NUMS 异常为 0 时 THREAD_NUM 会被钳为 0，
    # cmake -j0 使 GNU make 不限并行度，与参数解析处对 -j0 的显式拒绝口径矛盾
    if [ "$THREAD_NUM" -lt 1 ]; then
        log_warning "Thread num adjusted to non-positive value, reset to default 8"
        THREAD_NUM=8
    fi

    # 验证算子（parse_operators 统一承担逗号拆分与 "all" 直通，issue #231：
    # 原内联拆分与死函数 parse_operators 同构两处维护，收敛为函数单点实现）
    # 兼容 bash 3.2（issue #332）：mapfile 是 bash 4.0+ 内建，macOS 自带
    # /bin/bash 3.2 下报 command not found（127）直接中断构建；改用 while
    # read 循环填充数组（parse_operators 保留末尾逗号对应的空行交由
    # validate_operators 报错，POSIX 兼容写法）
    OPS=()
    while IFS= read -r op_line; do
        OPS+=("$op_line")
    done < <(parse_operators "$BUILD_OPERATORS")
    if [ "$BUILD_OPERATORS" != "all" ]; then
        validate_operators "${OPS[@]}"
    fi

    # 显示执行计划
    echo ""
    log_info "========== Build Plan =========="
    if [ "$BUILD_OPERATORS" = "all" ]; then
        log_info "Build operators: all"
    else
        log_info "Build operators: ${BUILD_OPERATORS}"
    fi

    if [ "$RUN_TESTS" = true ]; then
        log_success "Run tests: YES"
        log_info "Test timeout: ${TEST_TIMEOUT}s"
        if [ "$BUILD_OPERATORS" != "all" ]; then
            log_info "Test operators: ${BUILD_OPERATORS}"
        else
            log_info "Test operators: all built operators"
        fi
    else
        log_info "Run tests: NO"
    fi

    if [ "$ENABLE_PACKAGE" = true ]; then
        log_success "Build package: YES"
        log_info "Target SoC: ${SOC_NAME}"
    else
        log_info "Build package: NO"
    fi
    echo "=================================="
    echo ""

    # 构建项目
    build_project

    # 运行测试（如果指定）
    if [ "$RUN_TESTS" = true ]; then
        run_tests
    fi

    # 打包（如果指定）
    if [ "$ENABLE_PACKAGE" = true ]; then
        build_package
    fi

    log_success "All operations completed!"
}

# 运行主函数
main "$@"
