# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# ops-fft 安装路径定义

# 包名称
set(PKG_NAME "ops_fft")

# 架构检测
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _fft_processor)
if(_fft_processor MATCHES "x86_64|amd64")
    set(ARCH x86_64)
elseif(_fft_processor MATCHES "aarch64|arm64|arm")
    set(ARCH aarch64)
else()
    message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
    set(ARCH x86_64)
endif()

# Built-in 算子包安装路径 (简化版: lib64 和 include)
set(PATH_NAME "ops_fft")

# 头文件安装到 ops_fft/include/
set(OPS_FFT_INC_INSTALL_DIR           ops_fft/include)
# 库文件安装到 ops_fft/lib64/
set(OPS_FFT_LIB_INSTALL_DIR           ops_fft/lib64)

# 仅在 CMake 使用内置默认值时切换到 build_out；显式指定 /usr/local 也应保留。
if(NOT DEFINED CMAKE_INSTALL_PREFIX OR CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_SOURCE_DIR}/build_out" CACHE PATH "Install prefix" FORCE)
endif()

# 打包相关路径
set(SCRIPT_PACKAGE_DIR ${CMAKE_SOURCE_DIR}/scripts/package)
set(COMMON_SCRIPT_DIR ${SCRIPT_PACKAGE_DIR}/common)
set(OPS_FFT_SCRIPT_DIR ${SCRIPT_PACKAGE_DIR}/ops_fft/scripts)

message(STATUS "Package: ${PKG_NAME}")
message(STATUS "Architecture: ${ARCH}")
message(STATUS "Install Prefix: ${CMAKE_INSTALL_PREFIX}")
