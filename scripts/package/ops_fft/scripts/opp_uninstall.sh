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

OPERATE_FAILED="0x0001"
PARAM_INVALID="0x0002"
FILE_NOT_EXIST="0x0080"

CURR_PATH=$(dirname "$(readlink -f "$0")")
COMMON_INC_FILE="${CURR_PATH}/common_func.inc"
OPP_COMMON_FILE="${CURR_PATH}/opp_common.sh"

. "${COMMON_INC_FILE}"
. "${OPP_COMMON_FILE}"

ARCH_INFO=$(uname -m)
OPP_PLATFORM_DIR=ops_fft
OPP_PLATFORM_UPPER=$(echo "${OPP_PLATFORM_DIR}" | tr '[:lower:]' '[:upper:]')
FILELIST_FILE="${CURR_PATH}/filelist.csv"
COMMON_PARSER_FILE="${CURR_PATH}/install_common_parser.sh"

TARGET_INSTALL_PATH=""
TARGET_VERSION_DIR="${CURR_PATH}/../../../.."
TARGET_VERSION_DIR=$(readlink -f "${TARGET_VERSION_DIR}")
TARGET_SHARED_INFO_DIR="${TARGET_VERSION_DIR}/share/info"

ASCEND_INSTALL_INFO="ascend_install.info"
INSTALL_INFO_FILE="${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/${ASCEND_INSTALL_INFO}"
VERSION_INFO_FILE="${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/version.info"

# keys of infos in ascend_install.info
KEY_INSTALLED_UNAME="USERNAME"
KEY_INSTALLED_UGROUP="USERGROUP"
KEY_INSTALLED_TYPE="${OPP_PLATFORM_UPPER}_INSTALL_TYPE"
KEY_INSTALLED_PATH="${OPP_PLATFORM_UPPER}_INSTALL_PATH_VAL"

get_opts() {
  INSTALLED_PATH="$1"
  UNINSTALL_MODE="$2"
  IS_QUIET="$3"
  IN_FEATURE="$4"
  IS_DOCKER_INSTALL="$5"
  DOCKER_ROOT="$6"
  PKG_VERSION_DIR="$7"
  local parameter_num="$#"

  if [ "${parameter_num}" != 0 ]; then
    if [ "${INSTALLED_PATH}" = "" ] ||
      [ "${UNINSTALL_MODE}" = "" ] ||
      [ "${IS_QUIET}" = "" ]; then
      logandprint "[ERROR]: ERR_NO:${PARAM_INVALID};ERR_DES:Empty parameters is invalid for uninstall."
      exit 1
    fi
  fi
}

log_with_errorlevel() {
  local ret_status="$1"
  local level="$2"
  local msg="$3"
  if [ "${ret_status}" != 0 ]; then
    if [ "${level}" = "error" ]; then
      logandprint "${msg}"
      exit 1
    else
      logandprint "${msg}"
    fi
  fi
}

check_file_exist() {
  local path_param="${1}"
  if [ ! -f "${path_param}" ]; then
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST};ERR_DES:The file (${path_param}) does not existed."
    exit 1
  fi
}

check_installed_files() {
  check_file_exist "${INSTALL_INFO_FILE}"
  check_file_exist "${FILELIST_FILE}"
  check_file_exist "${COMMON_PARSER_FILE}"
}

check_installed_type() {
  local type="$1"
  if [ "${type}" != "run" ] && [ "${type}" != "full" ] && [ "${type}" != "devel" ]; then
    logandprint "[ERROR]: Install type of opp module is not right!"
    exit 1
  fi
}

unsetenv() {
  if [ "${IS_DOCKER_INSTALL}" = y ]; then
    UNINSTALL_OPTION="--docker-root=${DOCKER_ROOT}"
  else
    UNINSTALL_OPTION=""
  fi
}

get_installed_info() {
  local key="$1"
  local res=""
  if [ -f "${INSTALL_INFO_FILE}" ]; then
    # issue #429：与 opp_install.sh 同口径，awk 按 $1 精确匹配键并取首个 = 之后的
    # 完整值，替代 grep 子串匹配与 awk -F= '{print $2}' 的键截断。
    # 读取路径不再强制 chmod 644 放宽权限（#428 已在 install.sh/opp_install.sh
    # 移除该副作用，本副本为最后一处残留）：非 root 安装写入的 600 权限不再被
    # 读取动作放宽，升级路径（clean_before_reinstall → upgrade 模式）保留的
    # ascend_install.info 维持原权限。
    res=$(awk -F= -v k="${key}" '$1 == k { print substr($0, index($0, "=") + 1); exit }' "${INSTALL_INFO_FILE}" 2>/dev/null)
  fi
  echo "${res}"
}

get_installed_param() {
  INSTALLED_TYPE=$(get_installed_info "${KEY_INSTALLED_TYPE}")
  TARGET_USERNAME=$(get_installed_info "${KEY_INSTALLED_UNAME}")
  TARGET_USERGROUP=$(get_installed_info "${KEY_INSTALLED_UGROUP}")
  get_package_version "RUN_PKG_VERSION" "$VERSION_INFO_FILE"
  # issue #632：version.info 缺失/损坏时 get_package_version 返回非零且输出为空，
  # 空版本号透传给 install_common_parser.sh 的卸载流程会按下游默认口径静默执行，
  # 用户得不到明确失败指示；此处显式报错退出（PARAM_INVALID 口径）
  if [ $? -ne 0 ] || [ "${RUN_PKG_VERSION}" = "" ]; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID};ERR_DES:Failed to get package version from (${VERSION_INFO_FILE}), cannot uninstall."
    exit 1
  fi
  if [ "${PKG_VERSION_DIR}" = "" ]; then
    TARGET_INSTALL_PATH=${TARGET_VERSION_DIR}
  else
    TARGET_INSTALL_PATH=$(readlink -f "${TARGET_VERSION_DIR}/../")
  fi
}

remove_module() {
  chmod u+w "${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/scene.info" 2>/dev/null

  logandprint "[INFO]: Delete the installed opp source files in (${TARGET_VERSION_DIR})."

  # issue #429：标量参数加引号、UNINSTALL_OPTION 经数组显式分词后传入，路径含空格时
  # 不再被错误拆分，UNINSTALL_OPTION 为空时也不产生多余空参数位
  local parser_args=(--package="${OPP_PLATFORM_DIR}" --uninstall --remove-install-info \
    --username="${TARGET_USERNAME}" --usergroup="${TARGET_USERGROUP}" --version="${RUN_PKG_VERSION}" \
    --use-share-info --version-dir="${PKG_VERSION_DIR}")
  if [ -n "${UNINSTALL_OPTION}" ]; then
    local option_words
    read -r -a option_words <<< "${UNINSTALL_OPTION}"
    parser_args+=("${option_words[@]}")
  fi
  parser_args+=("${INSTALLED_TYPE}" "${TARGET_INSTALL_PATH}" \
    "${FILELIST_FILE}" "${IN_FEATURE}" --recreate-softlink)
  bash "${COMMON_PARSER_FILE}" "${parser_args[@]}"
  log_with_errorlevel "$?" "error" "[ERROR]: ERR_NO:${OPERATE_FAILED};ERR_DES:Uninstall opp module failed."
}

remove_ops_fft() {
  remove_module

  if [ "${UNINSTALL_MODE}" != "upgrade" ]; then
    logandprint "[INFO]: Delete the install info file (${INSTALL_INFO_FILE})."
    rm -f "${INSTALL_INFO_FILE}"
    log_with_errorlevel "$?" "warn" "[WARNING] Delete ops install info file failed, please delete it by yourself."
  fi
}

logandprint "[INFO]: Begin uninstall the opp module."

main() {
  get_opts "$@"

  check_installed_files

  get_installed_param

  check_installed_type "${INSTALLED_TYPE}"

  unsetenv

  remove_ops_fft

  if [ "${UNINSTALL_MODE}" != "upgrade" ]; then
    remove_dir_if_empty "${TARGET_VERSION_DIR}"
  fi
  remove_dir_if_empty "${INSTALLED_PATH}"

  logandprint "[INFO]: Opp package uninstalled successfully! Uninstallation takes effect immediately."
}

main "$@"
exit 0
