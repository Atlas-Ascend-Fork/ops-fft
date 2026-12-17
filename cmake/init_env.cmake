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
# 环境初始化模块
# 功能：检查环境、设置 NPU 架构、发现算子
##############################################################################

macro(init_env)
    # 1. 检查 ASCEND 环境
    _check_ascend()

    # 2. 设置 NPU 架构
    _setup_npu_arch()

    # 3. 发现算子
    _discover_operators()
endmacro()

##############################################################################
# 内部宏
##############################################################################

# 1. 检查 ASCEND 路径
macro(_check_ascend)
    if(NOT IS_DIRECTORY "${ASCEND_HOME_PATH}")
        message(FATAL_ERROR
            "✗ ASCEND_HOME_PATH is not a directory: ${ASCEND_HOME_PATH}\n"
            "  Fix: source /usr/local/Ascend/cann/set_env.sh"
        )
    endif()
    message(STATUS "✓ ASCEND: ${ASCEND_HOME_PATH}")
endmacro()

# 2. 设置 NPU 架构（SoC 映射）
macro(_setup_npu_arch)
    # SoC 映射收敛为单一事实源（issue #257）：表定义见 soc_map.cmake，
    # build.sh 侧亦经该文件查询，不再两处重复维护
    include(${CMAKE_SOURCE_DIR}/cmake/soc_map.cmake)

    # 确定架构优先级：显式指定 > SoC映射 > 默认
    if(DEFINED ASCEND_NPU_ARCH AND NOT "${ASCEND_NPU_ARCH}" STREQUAL "")
        message(STATUS "? NPU: ${ASCEND_NPU_ARCH} (user)")
    elseif(DEFINED ASCEND_SOC)
        fft_soc_to_npu_arch("${ASCEND_SOC}" _ARCH)
        if(_ARCH STREQUAL "")
            message(FATAL_ERROR "? Unknown SoC: ${ASCEND_SOC}")
        endif()
        set(ASCEND_NPU_ARCH "${_ARCH}")
        message(STATUS "? NPU: ${ASCEND_NPU_ARCH} (${ASCEND_SOC})")
    else()
        set(ASCEND_NPU_ARCH "dav-3510")
        message(STATUS "? NPU: ${ASCEND_NPU_ARCH} (default)")
    endif()
endmacro()

# 3. 发现算子
macro(_discover_operators)
    # 清空变量（防止多次 configure 时累积）
    set(OPERATOR_DIRS "")
    set(BUILD_OPERATORS "")

    # 跟踪算子入口的增删。脚本模式没有构建系统，不能使用 CONFIGURE_DEPENDS。
    set(_op_glob_options "")
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        set(_op_glob_options CONFIGURE_DEPENDS)
    endif()
    file(GLOB _op_entries LIST_DIRECTORIES FALSE RELATIVE "${CMAKE_SOURCE_DIR}/src"
        ${_op_glob_options} "${CMAKE_SOURCE_DIR}/src/*/CMakeLists.txt")
    foreach(_entry IN LISTS _op_entries)
        get_filename_component(OP "${_entry}" DIRECTORY)
        list(APPEND OPERATOR_DIRS "${OP}")
    endforeach()
    list(SORT OPERATOR_DIRS)

    # 解析用户指定（不强制清空，检查是否已定义）
    if(NOT DEFINED ENABLED_OPERATORS OR "${ENABLED_OPERATORS}" STREQUAL "")
        set(BUILD_OPERATORS ${OPERATOR_DIRS})
        message(STATUS "✓ Build: all (${OPERATOR_DIRS})")
    else()
        string(REPLACE "," ";" OP_LIST "${ENABLED_OPERATORS}")
        foreach(OP ${OP_LIST})
            string(STRIP "${OP}" OP)
            if("${OP}" STREQUAL "")
                continue()
            endif()
            list(FIND OPERATOR_DIRS "${OP}" IDX)
            if(IDX EQUAL -1)
                message(FATAL_ERROR "✗ Unknown operator: ${OP}")
            endif()
            list(APPEND BUILD_OPERATORS ${OP})
        endforeach()
        list(REMOVE_DUPLICATES BUILD_OPERATORS)
        # 仅含分隔符的选择（如 --ops=,,）与"全部算子被架构跳过"同样会得到空算子列表，
        # 但不会触发下方 ALL_OPERATORS_SKIPPED 守卫（issue #211），这里直接报错
        if(NOT BUILD_OPERATORS)
            message(FATAL_ERROR
                "ENABLED_OPERATORS '${ENABLED_OPERATORS}' selects no operator. "
                "Use a comma separated list of operator names, or omit --ops to build all.")
        endif()
        message(STATUS "✓ Build: ${BUILD_OPERATORS}")
    endif()
endmacro()
