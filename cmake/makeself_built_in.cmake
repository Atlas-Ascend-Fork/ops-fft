# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# makeself_built_in.cmake - ops-fft 内置自解压打包脚本

# 设置 makeself 路径
set(MAKESELF_EXE ${CPACK_MAKESELF_PATH}/makeself.sh)
set(MAKESELF_HEADER_EXE ${CPACK_MAKESELF_PATH}/makeself-header.sh)

# 创建临时安装目录
set(STAGING_DIR "${CPACK_CMAKE_BINARY_DIR}/_CPack_Packages/makeself_staging")

# 先删除再创建
file(REMOVE_RECURSE "${STAGING_DIR}")
file(MAKE_DIRECTORY "${STAGING_DIR}")

# 执行安装到临时目录
set(install_config_args)
if(NOT "${CPACK_BUILD_CONFIG}" STREQUAL "")
    list(APPEND install_config_args --config "${CPACK_BUILD_CONFIG}")
endif()
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${CPACK_CMAKE_BINARY_DIR}" --prefix "${STAGING_DIR}" ${install_config_args}
    RESULT_VARIABLE INSTALL_RESULT
)

if(NOT INSTALL_RESULT EQUAL 0)
    message(FATAL_ERROR "Installation to staging directory failed: ${INSTALL_RESULT}")
endif()

# 生成安装配置文件
set(CSV_OUTPUT "${CPACK_CMAKE_BINARY_DIR}/filelist.csv")
file(REMOVE "${CSV_OUTPUT}")
execute_process(
    COMMAND "${CPACK_PROJECT_PYTHON}" "${CPACK_CMAKE_SOURCE_DIR}/scripts/package/package.py"
        --pkg_name ops_fft --chip_name "${CPACK_SOC}" --os_arch "linux-${CPACK_ARCH}"
    WORKING_DIRECTORY "${CPACK_CMAKE_BINARY_DIR}"
    OUTPUT_VARIABLE result
    ERROR_VARIABLE error
    RESULT_VARIABLE code
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "package.py exit code: ${code}")
if(NOT "${code}" STREQUAL "0")
    message(FATAL_ERROR "Filelist generation failed (exit code: ${code}). stdout: ${result} stderr: ${error}")
endif()

if(NOT EXISTS "${CSV_OUTPUT}")
    message(FATAL_ERROR "Filelist generation succeeded but output file was not created: ${CSV_OUTPUT}")
endif()
message(STATUS "Filelist generated successfully")

# 复制版本信息
set(SCENE_OUT_PUT ${CPACK_CMAKE_BINARY_DIR}/scene.info)
set(OPS_FFT_VERSION_OUT_PUT ${CPACK_CMAKE_BINARY_DIR}/version.ops_fft.info)
set(OPS_FFT_VERSION_H ${CPACK_CMAKE_BINARY_DIR}/ops_fft_version.h)

if(EXISTS ${SCENE_OUT_PUT})
    configure_file(
        ${SCENE_OUT_PUT}
        ${STAGING_DIR}/share/info/ops_fft/
        COPYONLY
    )
endif()

if(EXISTS ${CSV_OUTPUT})
    configure_file(
        ${CSV_OUTPUT}
        ${STAGING_DIR}/share/info/ops_fft/script/
        COPYONLY
    )
endif()

if(EXISTS ${OPS_FFT_VERSION_OUT_PUT})
    configure_file(
        ${OPS_FFT_VERSION_OUT_PUT}
        ${STAGING_DIR}/share/info/ops_fft/
        COPYONLY
    )
endif()

if(EXISTS ${OPS_FFT_VERSION_H})
    configure_file(
        ${OPS_FFT_VERSION_H}
        ${STAGING_DIR}/share/info/ops_fft/
        COPYONLY
    )
endif()

# makeself打包
file(READ "${CPACK_CMAKE_BINARY_DIR}/makeself.txt" script_output)
# package.py emits shell-quoted arguments, ending in the archive name and label.
separate_arguments(makeself_param_string UNIX_COMMAND "${script_output}")
list(LENGTH makeself_param_string LIST_LENGTH)
if(LIST_LENGTH LESS 2)
    message(FATAL_ERROR "Missing archive name or label in makeself.txt")
endif()
list(GET makeself_param_string -2 package_name)
if(NOT package_name MATCHES "^cann[^/]*[.]run$")
    message(FATAL_ERROR "Invalid archive name in makeself.txt: ${package_name}")
endif()

math(EXPR INSERT_INDEX "${LIST_LENGTH} - 2")
list(INSERT makeself_param_string ${INSERT_INDEX} "${STAGING_DIR}")

message(STATUS "script output: ${script_output}")
message(STATUS "makeself: ${makeself_param_string}")
message(STATUS "package: ${package_name}")

execute_process(
    COMMAND bash "${MAKESELF_EXE}"
        --header "${MAKESELF_HEADER_EXE}"
        --help-header share/info/ops_fft/script/help.info
        ${makeself_param_string} share/info/ops_fft/script/install.sh
    WORKING_DIRECTORY "${STAGING_DIR}"
    RESULT_VARIABLE EXEC_RESULT
    ERROR_VARIABLE EXEC_ERROR
)

if(NOT EXEC_RESULT EQUAL 0)
    message(FATAL_ERROR "makeself packaging failed: ${EXEC_ERROR}")
endif()

set(staged_archive "${STAGING_DIR}/${package_name}")
if(NOT EXISTS "${staged_archive}" OR IS_DIRECTORY "${staged_archive}")
    message(FATAL_ERROR "Missing staged archive: ${staged_archive}")
endif()
file(SIZE "${staged_archive}" archive_size)
if(archive_size EQUAL 0)
    message(FATAL_ERROR "Empty staged archive: ${staged_archive}")
endif()


# 移动最终包到输出目录
# 移动安装包到目标目录（issue #243：mkdir/mv 补结果校验 + 产物存在性断言，
# 任一失败不再以"打包成功"静默收尾）
execute_process(
    COMMAND mkdir -p "${CPACK_PACKAGE_DIRECTORY}"
    RESULT_VARIABLE MKDIR_RESULT
)
if(NOT MKDIR_RESULT EQUAL 0)
    message(FATAL_ERROR "failed to create package directory ${CPACK_PACKAGE_DIRECTORY}")
endif()
execute_process(
    COMMAND mv "${STAGING_DIR}/${package_name}" "${CPACK_PACKAGE_DIRECTORY}/"
    RESULT_VARIABLE MV_RESULT
)
if(NOT MV_RESULT EQUAL 0)
    message(FATAL_ERROR "failed to move package ${STAGING_DIR}/${package_name} to ${CPACK_PACKAGE_DIRECTORY}")
endif()
if(NOT EXISTS "${CPACK_PACKAGE_DIRECTORY}/${package_name}")
    message(FATAL_ERROR "package ${CPACK_PACKAGE_DIRECTORY}/${package_name} not found after mv")
endif()
execute_process(
    COMMAND echo "Build package success: ${CPACK_PACKAGE_DIRECTORY}/${package_name}"
)

message(STATUS "Package created successfully: ${CPACK_PACKAGE_DIRECTORY}/${package_name}")
