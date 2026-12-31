#!/bin/bash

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

run_command() {
    local cmd="$*"
    local exit_code=0
    echo "Executing command: $cmd" >&2

    if "$@"; then
        return 0
    else
        exit_code=$?
    fi
    echo "Command execution failed: $cmd (exit code: $exit_code)" >&2
    return "$exit_code"
}

version_ge() {
    # Version comparison, format: xx.xx.xx (pre-release/suffix safe, pure Bash)
    local curr_core="${1%%[-+~]*}"
    local req_core="${2%%[-+~]*}"
    curr_core="${curr_core:-0}"
    req_core="${req_core:-0}"
    local -a curr_arr=() req_arr=()
    IFS='.' read -r -a curr_arr <<< "$curr_core"
    IFS='.' read -r -a req_arr <<< "$req_core"

    local max_len=${#req_arr[@]}
    if (( ${#curr_arr[@]} > max_len )); then
        max_len=${#curr_arr[@]}
    fi

    local i curr req zeros
    for ((i=0; i<max_len; i++)); do
        curr="${curr_arr[i]:-0}"
        curr="${curr%%[^0-9]*}"
        zeros="${curr%%[!0]*}"
        curr="${curr#${zeros}}"
        curr="${curr:-0}"

        req="${req_arr[i]:-0}"
        req="${req%%[^0-9]*}"
        zeros="${req%%[!0]*}"
        req="${req#${zeros}}"
        req="${req:-0}"

        if (( ${#curr} != ${#req} )); then
            (( ${#curr} > ${#req} )) && return 0 || return 1
        elif [[ "$curr" != "$req" ]]; then
            [[ "$curr" > "$req" ]] && return 0 || return 1
        fi
    done

    local pre_re='(^|[-.~_+0-9])([Rr][Cc]|[Aa][Ll][Pp][Hh][Aa]|[Bb][Ee][Tt][Aa]|[Pp][Rr][Ee]|[Dd][Ee][Vv])([0-9._-]|$)'
    if [[ "$1" =~ $pre_re ]] && ! [[ "$2" =~ $pre_re ]]; then
        return 1
    fi
    return 0
}

version_lt() {
    ! version_ge "$1" "$2"
}

# Homebrew keg-only 复探（macOS）：带版本号/keg-only 的 formula（gawk、python@3.9、
# gcc@11、cmake）按设计不链接进 PATH，brew install 成功后 command -v 永远复探不到，
# 安装器会对实际已装好的依赖误报 "installation failed" 并以 1 退出、中断后续依赖。
# 安装后把该 formula 的 keg 目录加入本会话 PATH，使复探与后续构建能找到真实安装位置。
# python@3.x 系 keg-only formula 的 keg/bin 只有版本化名（python3.9 等），无版本名的
# python3/pip3 符号链接在 keg/libexec/bin（brew info caveat 明示）；两目录实测存在时
# 一并前置，复探才能命中无版本名。
brew_use_keg() {
    local formula="$1" keg_prefix="" sub
    keg_prefix=$(brew --prefix "$formula" 2>/dev/null || true)
    keg_prefix="${keg_prefix%/}"
    if [ -n "$keg_prefix" ]; then
        for sub in bin libexec/bin; do
            if [ -d "$keg_prefix/$sub" ]; then
                PATH="$keg_prefix/$sub:${PATH}"
            fi
        done
        export PATH
    fi
}

# gcc@11 特例：其 keg 只有版本化名（gcc-11/g++-11 等），不存在任何可加入 PATH 的
# 裸名可执行文件，而本脚本复探（command -v gcc）与写入 ~/.zshrc 的 CC/CXX 约定均
# 用裸名；且 CLT 未落盘时 /usr/bin/gcc 是残废 shim（--version 失败、版本解析回退
# 0.0.0），同样挡住复探。故造一个会话级软链目录，把 keg 版本化名映射为裸名后前置
# 进 PATH（仅在目标版本化名实测存在时映射；创建失败降级为不前置，复探落回原有报错
# 路径，不静默吞错）。
brew_use_keg_gcc11() {
    local keg_prefix="" shim_dir="" name tmpbase
    keg_prefix=$(brew --prefix gcc@11 2>/dev/null || true)
    keg_prefix="${keg_prefix%/}"
    if [ -z "$keg_prefix" ] || [ ! -d "$keg_prefix/bin" ]; then
        return 0
    fi
    PATH="$keg_prefix/bin:${PATH}"
    tmpbase="${TMPDIR:-/tmp}"
    tmpbase="${tmpbase%/}"
    shim_dir="$(mktemp -d "$tmpbase/ops-fft-gcc11.XXXXXXXX" 2>/dev/null || true)"
    if [ -n "$shim_dir" ]; then
        for name in gcc g++; do
            if [ -e "$keg_prefix/bin/${name}-11" ]; then
                ln -s "$keg_prefix/bin/${name}-11" "$shim_dir/${name}" 2>/dev/null || true
            fi
        done
        PATH="$shim_dir:${PATH}"
    fi
    export PATH
}

# GCC/g++ 版本解析（issue #312）：原 `--version | awk '/^gcc/ {print $4}'` 依赖
# 品牌串字段位——Ubuntu 格式“gcc (品牌) 11.4.0 ...”第 4 段为版本，RHEL 格式
# “gcc (GCC) 8.3.1 20190507 ...”第 4 段为日期、无日期后缀时为空串，取错值后
# version_ge 误判触发安装分支。改为对首行提取首个 x.y.z 版本串，无 x.y.z 时
# 回退 -dumpfullversion（GCC 7+ 恒输出完整版本），仍无则回 0.0.0 走安装分支。
# 两处探测管道失败时清空输出，避免误用失败命令打印的版本。编译器
# 存在但 --version 失败时，裸管道在 set -euo pipefail 下会静默终止调用方，
# 丢弃失败后空版本落入下方 -dumpfullversion / 0.0.0 回退走设计路径
parse_gcc_version() {
    local compiler="$1"
    local ver
    ver=$("$compiler" --version 2>/dev/null | awk 'NR == 1' | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | awk 'NR == 1') || ver=""
    if [ -z "$ver" ]; then
        ver=$("$compiler" -dumpfullversion 2>/dev/null | awk 'NR == 1') || ver=""
    fi
    if [ -z "$ver" ]; then
        ver="0.0.0"
    fi
    echo "$ver"
}

detect_os() {
    # OS detection, supports debian (uses apt), rhel (uses dnf or yum), macos
    if [[ "$(uname -s)" == "Linux" ]]; then
        if [[ -f /etc/debian_version ]]; then
            OS="debian"
            PKG_MANAGER="apt"
        elif [[ -f /etc/redhat-release ]]; then
            OS="rhel"
            if command -v dnf &> /dev/null; then
                PKG_MANAGER="dnf"
            else
                PKG_MANAGER="yum"
            fi
        else
            echo "自动安装脚本不支持该Linux发行版本，请手动安装依赖"
            exit 1
        fi
    elif [[ "$(uname -s)" == "Darwin" ]]; then
        OS="macos"
        if ! command -v brew &> /dev/null; then
            echo "Please install Homebrew first"
            exit 1
        fi
        PKG_MANAGER="brew"
    else
        echo "Unsupported OS type"
        exit 1
    fi
}

install_gawk() {
    echo -e "\n==== Checking Gawk ===="

    if command -v gawk &> /dev/null; then
        echo "Gawk has been installed"
        return
    fi

    echo "Installing Gawk..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        rhel)
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        macos)
            run_command brew install gawk
            brew_use_keg gawk
            ;;
    esac

    if command -v gawk &> /dev/null; then
        echo "Gawk installed successfully"
    else
        echo "Gawk installation failed"
        exit 1
    fi
}

install_python() {
    # Python version >= 3.7.0, < 3.14 (issue #244: align with torch 2.8.0 support matrix;
    # the former <3.10 hard cap exited on mainstream distros like Ubuntu 22.04/24.04)
    # Note: versions beyond the cap warn but no longer abort the whole setup
    echo -e "\n==== Checking Python ===="
    local req_ver="3.7.0"
    local max_ver="3.14.0"
    local curr_ver=""

    if command -v python3 &> /dev/null; then
        # 取首个 x.y[.z] 数字段而非按字段位取值，并丢弃 stderr（与 parse_gcc_version 一致）：
        # 字段位解析遇额外行会取错令 version_ge 的 10# 算术崩溃；而保留 2>&1 时，损坏
        # python3 的报错文案（如 libpython3.11.so.1.0）会把 3.11 误提成版本号造成假通过。
        # python3 >= 3.7 的 --version 恒走 stdout，无输出时 curr_ver 为空、照旧走安装分支
        curr_ver=$(python3 --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | awk 'NR == 1') || curr_ver=""
        echo "Current Python version: $curr_ver"
        if version_ge "$curr_ver" "$req_ver" && version_lt "$curr_ver" "$max_ver"; then
            echo "Python version meets requirements"
            return
        elif version_ge "$curr_ver" "$max_ver"; then
            echo "WARNING: Python version $curr_ver is newer than the tested range (>= 3.7.0, < 3.14); continuing, report issues if build tools misbehave"
            return
        fi
    fi
    echo "Installing Python..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-dev
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y centos-release-scl
                run_command sudo $PKG_MANAGER install -y rh-python38 rh-python38-python-devel
                # issue #412：source 是 shell 内建命令，不能经 run_command 的 `if "$@"` 执行
                # （恒报 127 且在 set -e 下中断全流程）；改为在当前 shell 直接 source 使 PATH
                # 生效（子壳中 source 对本进程无效），失败时降级为下方手动激活提示
                echo "Executing command: source /opt/rh/rh-python38/enable" >&2
                # shellcheck disable=SC1091
                if ! source /opt/rh/rh-python38/enable; then
                    echo "Warning: failed to activate python3.8, run 'source /opt/rh/rh-python38/enable' manually" >&2
                fi
                echo "Need to execute 'source /opt/rh/rh-python38/enable' to activate python3.8"
            else
                run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-devel
            fi
            ;;
        macos)
            run_command brew install python@3.9
            brew_use_keg python@3.9
            # 幂等追加（issue #331）：重复运行不再向 ~/.zshrc 叠加重复行；
            # 不在安装器进程内 source 用户 rc——bash 下执行 ~/.zshrc 的 zsh
            # 语法（compdef/setopt/oh-my-zsh 等）退出码常非零，set -e 会误判
            # 安装失败中断流程，改为提示用户重开终端生效。
            # 提示路径须按 keg 实际前缀写入：python@3.9 为 keg-only，无版本名的
            # python3/pip3 符号链接在 keg/libexec/bin（brew info caveat 明示，
            # keg/bin 只有 python3.9 等版本化名），且前缀不一定是 /usr/local
            # （Apple Silicon 为 /opt/homebrew）；原硬编码 /usr/local/opt/
            # python@3.9/bin 在两种架构下均不能让用户新终端解析到 python3
            local py_keg_prefix
            py_keg_prefix=$(brew --prefix python@3.9 2>/dev/null || true)
            py_keg_prefix="${py_keg_prefix%/}"
            if [ -n "$py_keg_prefix" ]; then
                if ! grep -qF "export PATH=\"${py_keg_prefix}/libexec/bin:\$PATH\"" ~/.zshrc 2>/dev/null; then
                    echo "export PATH=\"${py_keg_prefix}/libexec/bin:\$PATH\"" >> ~/.zshrc
                fi
            fi
            echo "python@3.9 installed; open a new terminal (or run 'source ~/.zshrc') to take effect"
            ;;
    esac

    if command -v python3 &> /dev/null; then
        curr_ver=$(python3 --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | awk 'NR == 1') || curr_ver=""
        if version_ge "$curr_ver" "$req_ver" && version_lt "$curr_ver" "$max_ver"; then
            echo "Python installed successfully ($curr_ver)"
        else
            # 报错文案与 max_ver 统一（issue #311）：实际校验上限已按 #244 提升至
            # < 3.14，文案停留 "< 3.10" 会误导 3.10~3.13 用户降级到 3.9
            echo "Python version $curr_ver does not meet requirements (required: >= 3.7.0, < 3.14), please install manually"
            exit 1
        fi
    else
        echo "Python installation failed"
        exit 1
    fi
}

install_gcc() {
    # GCC version >= 7.3.0
    echo -e "\n==== Checking GCC ===="
    local req_ver="7.3.0"
    local curr_ver=""

    if command -v gcc &> /dev/null; then
        curr_ver=$(parse_gcc_version gcc)
    elif command -v g++ &> /dev/null; then
        curr_ver=$(parse_gcc_version g++)
    else
        curr_ver="0.0.0"
    fi
    echo "Current GCC version: $curr_ver"
    if version_ge "$curr_ver" "$req_ver"; then
        echo "GCC version meets requirements ($curr_ver)"
        return
    fi

    echo "Installing GCC..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y gcc-9 g++-9
            run_command sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-9 90 \
                --slave /usr/bin/g++ g++ /usr/bin/g++-9
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y centos-release-scl
                run_command sudo $PKG_MANAGER install -y devtoolset-9-gcc devtoolset-9-gcc-c++
                # issue #412：同 python 分支，source 为内建命令不能经 run_command 执行，
                # 当前 shell 直接 source，失败时降级为下方手动激活提示
                echo "Executing command: source /opt/rh/devtoolset-9/enable" >&2
                # shellcheck disable=SC1091
                if ! source /opt/rh/devtoolset-9/enable; then
                    echo "Warning: failed to activate GCC9, run 'source /opt/rh/devtoolset-9/enable' manually" >&2
                fi
                echo "Need to execute 'source /opt/rh/devtoolset-9/enable' to activate GCC9"
            else
                run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            fi
            ;;
        macos)
            if ! xcode-select -p &> /dev/null; then
                xcode-select --install
            fi
            run_command brew install gcc@11
            brew_use_keg_gcc11
            # 幂等追加（issue #331）：同 python 分支，不 source 用户 rc、不重复追加。
            # gcc@11 为 keg-only、从不链接进任何 PATH 目录，/usr/local/bin/gcc-11
            # 恒不存在（Apple Silicon 前缀为 /opt/homebrew，/usr/local 甚至不存在），
            # 原硬编码 CC/CXX 指向不存在的文件，用户按提示重开终端后构建必然
            # 找不到编译器；改为按 keg 实际前缀写入真实位置
            local gcc_keg_prefix
            gcc_keg_prefix=$(brew --prefix gcc@11 2>/dev/null || true)
            gcc_keg_prefix="${gcc_keg_prefix%/}"
            if [ -n "$gcc_keg_prefix" ]; then
                if ! grep -qF "export CC=\"${gcc_keg_prefix}/bin/gcc-11\"" ~/.zshrc 2>/dev/null; then
                    echo "export CC=\"${gcc_keg_prefix}/bin/gcc-11\"" >> ~/.zshrc
                fi
                if ! grep -qF "export CXX=\"${gcc_keg_prefix}/bin/g++-11\"" ~/.zshrc 2>/dev/null; then
                    echo "export CXX=\"${gcc_keg_prefix}/bin/g++-11\"" >> ~/.zshrc
                fi
            fi
            echo "gcc@11 installed; open a new terminal (or run 'source ~/.zshrc') to take effect"
            ;;
    esac

    if command -v gcc &> /dev/null; then
        curr_ver=$(parse_gcc_version gcc)
        if version_ge "$curr_ver" "$req_ver"; then
            echo "GCC installed successfully ($curr_ver)"
        else
            echo "GCC version still doesn't meet requirements, please install manually."
            exit 1
        fi
    else
        echo "GCC installation failed"
        exit 1
    fi
}

cmake_meets_minimum() {
    local version="$1" minimum="$2"
    if [[ ! "$version" =~ ^([0-9]+(\.[0-9]+)*)(.*)$ ]]; then
        return 1
    fi
    local release="${BASH_REMATCH[1]}" suffix="${BASH_REMATCH[3]}"
    version_ge "$release" "$minimum" || return 1
    if [[ -n "$suffix" ]] && version_ge "$minimum" "$release"; then
        # Treat prerelease suffixes (e.g. -rc1, -alpha, -beta) as earlier than the release.
        if [[ "$suffix" =~ ^[-.~_]?([Rr][Cc]|[Aa][Ll][Pp][Hh][Aa]|[Bb][Ee][Tt][Aa]|[Pp][Rr][Ee]|[Dd][Ee][Vv])([^A-Za-z]|$) ]]; then
            return 1
        fi
    fi
    return 0
}

install_cmake() {
    # CMake version >= 3.16.0
    echo -e "\n==== Checking CMake ===="
    local req_ver="3.16.0"
    local curr_ver=""

    if command -v cmake &> /dev/null; then
        # 探测失败不得终止整个依赖安装（与 python/pigz 探测一致）：
        # cmake 存在但 --version 失败（包装器/工具链未配置）时，裸管道在
        # set -euo pipefail 下令子壳直接退出——无安装尝试、无终态诊断，且跳过
        # 后续全部依赖；丢弃失败后空版本自然落入下方安装分支走设计路径
        curr_ver=$(cmake --version 2>/dev/null | awk '/^cmake/ {print $3}') || curr_ver=""
        echo "Current CMake version: $curr_ver"
        if cmake_meets_minimum "$curr_ver" "$req_ver"; then
            echo "CMake meets requirements"
            return
        fi
    fi

    echo "Installing CMake..."
    case "$OS" in
        debian)
            if grep -q "Ubuntu 18.04" /etc/os-release; then
                # 固定指纹校验：latest.asc 内容可变，未校验即写入系统 keyring 等于信任任意 key
                local key_asc key_fprs
                key_asc=$(wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc 2>/dev/null) \
                    || { echo "FATAL: download Kitware GPG key failed." >&2; exit 1; }
                key_fprs=$(printf '%s\n' "$key_asc" \
                    | gpg --batch --with-colons --import-options show-only --import 2>/dev/null \
                    | awk -F: '/^pub:/{w=1;next} w&&length($10)==40{print $10; w=0}') || true
                [[ "$key_fprs" == "4DBEBE3EEC96E7B8C6EC5BE99E92FDC6C5B9BA75" ]] \
                    || { echo "FATAL: Kitware GPG key fingerprint mismatch ($key_fprs); refuse to trust it." >&2; exit 1; }
                printf '%s\n' "$key_asc" | gpg --batch --dearmor | sudo tee /usr/share/keyrings/kitware-archive-keyring.gpg >/dev/null
                run_command echo 'deb [signed-by=/usr/share/keyrings/kitware-archive-keyring.gpg] https://apt.kitware.com/ubuntu/ bionic main' | sudo tee /etc/apt/sources.list.d/kitware.list >/dev/null
                run_command sudo apt update
                run_command sudo apt install -y cmake make
            else
                run_command sudo $PKG_MANAGER update
                run_command sudo $PKG_MANAGER install -y cmake make
            fi
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y epel-release
                run_command sudo $PKG_MANAGER install -y cmake3 make
                run_command sudo ln -s /usr/bin/cmake3 /usr/bin/cmake
            else
                run_command sudo $PKG_MANAGER install -y cmake make
            fi
            ;;
        macos)
            run_command brew install cmake
            brew_use_keg cmake
            ;;
    esac

    if command -v cmake &> /dev/null; then
        # 同前置探测：安装后复探失败同样不得裸退（空版本走下方拒绝分支）
        curr_ver=$(cmake --version 2>/dev/null | awk '/^cmake/ {print $3}') || curr_ver=""
        if cmake_meets_minimum "$curr_ver" "$req_ver"; then
            echo "CMake installed successfully ($curr_ver)"
        else
            echo "CMake version still doesn't meet requirements, please install manually"
            exit 1
        fi
    else
        echo "CMake installation failed"
        exit 1
    fi
}

install_pigz() {
    # pigz version >= 2.4
    echo -e "\n==== Checking pigz ===="
    local req_ver="2.4"
    local curr_ver=""

    if command -v pigz &> /dev/null; then
        # 同 install_python：按模式取首个版本号且丢弃 stderr，避免报错文案中的数字被误当版本号
        curr_ver=$(pigz --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | awk 'NR == 1') || curr_ver=""
        echo "Current pigz version: $curr_ver"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "pigz meets requirements"
            return
        fi
    fi

    # stdin 已关闭（CI/Dockerfile 中非交互执行）时 read 失败，set -e 会让脚本在此无提示退出；
    # 按未确认处理并继续后续依赖安装
    if ! read -p "Install pigz? [Y/n] " -n 1 -r; then
        echo
        echo "Skipping pigz installation (non-interactive stdin)"
        return
    fi
    echo
    # [Y/n] 语义：直接回车（REPLY 为空）取默认 yes 走安装；仅显式回答非 Y/y 才跳过
    if [[ -n "${REPLY}" && ! "${REPLY}" =~ ^[Yy]$ ]]; then
        echo "Skipping pigz installation"
        return
    fi

    echo "Installing pigz..."
    case "$OS" in
        debian|rhel)
            run_command sudo $PKG_MANAGER install -y pigz
            ;;
        macos)
            run_command brew install pigz
            ;;
    esac

    if command -v pigz &> /dev/null; then
        curr_ver=$(pigz --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | awk 'NR == 1') || curr_ver=""
        if version_ge "$curr_ver" "$req_ver"; then
            echo "pigz installed successfully ($curr_ver)"
            return
        fi
    fi
    echo "pigz installation failed, can be ignored"
}

main() {
    if [ "$#" -gt 0 ]; then
        case "$1" in
            -h|--help)
                cat <<'EOF'
Usage: install_deps.sh
Install build dependencies for ops-fft. No arguments are required.
EOF
                return 0
                ;;
            *)
                echo "[ERROR]: Unknown argument: $1" >&2
                echo "Try 'install_deps.sh --help' for usage." >&2
                return 1
                ;;
        esac
    fi

    echo "===================================================="
    echo "Starting project dependency installation"
    echo "===================================================="

    detect_os
    install_gawk
    install_python
    install_gcc
    install_cmake
    install_pigz
    # dos2unix removed: no scripts in the repository call dos2unix

    echo -e "===================================================="
    echo "All dependencies installed successfully!"
    echo "===================================================="
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
