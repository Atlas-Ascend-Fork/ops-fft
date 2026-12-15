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

PARAM_INVALID="0x0002"
INSTALL_FAILED="0x0001"
INSTALL_FAILED_DES="Install failed."
FILE_NOT_EXIST="0x0080"
FILE_NOT_EXIST_DES="File not found."
FILE_READ_FAILED="0x0082"
FILE_READ_FAILED_DES="File read failed."
FILE_WRITE_FAILED="0x0081"
FILE_WRITE_FAILED_DES="File write failed."
PERM_DENIED="0x0093"
PERM_DENIED_DES="Permission denied."

# run package's files info
SOURCEDIR="$PWD/ops_fft"
CURR_PATH=$(dirname "$(readlink -f "$0")")
VERSION_INFO_FILE="${CURR_PATH}/../version.info"
FILELIST_FILE="${CURR_PATH}/filelist.csv"
COMMON_PARSER_FILE="${CURR_PATH}/install_common_parser.sh"
SCENE_FILE="${CURR_PATH}/../scene.info"
ASCEND_INSTALL_INFO="ascend_install.info"

ARCH_INFO=$(uname -m)
OPP_PLATFORM_DIR=ops_fft
OPP_PLATFORM_UPPER=$(echo "${OPP_PLATFORM_DIR}" | tr '[:lower:]' '[:upper:]')

TARGET_INSTALL_PATH=""
TARGET_MOULDE_DIR=""  # TARGET_INSTALL_PATH + PKG_VERSION_DIR + OPP_PLATFORM_DIR
TARGET_VERSION_DIR="" # TARGET_INSTALL_PATH + PKG_VERSION_DIR
TARGET_SHARED_INFO_DIR="" # TARGET_INSTALL_PATH + PKG_VERSION_DIR + share/info
TARGET_OPP_BUILT_IN=""

COMMON_INC_FILE="${CURR_PATH}/common_func.inc"
COMMON_FUNC_V2_PATH="${CURR_PATH}/common_func_v2.inc"
VERSION_CFG="${CURR_PATH}/version_cfg.inc"
OPP_COMMON_FILE="${CURR_PATH}/opp_common.sh"

. "${COMMON_INC_FILE}"
. "${COMMON_FUNC_V2_PATH}"
. "${VERSION_CFG}"
. "${OPP_COMMON_FILE}"

# keys of infos in ascend_install.info
KEY_INSTALLED_UNAME="USERNAME"
KEY_INSTALLED_UGROUP="USERGROUP"
KEY_INSTALLED_TYPE="${OPP_PLATFORM_UPPER}_INSTALL_TYPE"
KEY_INSTALLED_FEATURE="${OPP_PLATFORM_UPPER}_INSTALL_FEATURE"
KEY_INSTALLED_CHIP="${OPP_PLATFORM_UPPER}_INSTALL_CHIP"
KEY_INSTALLED_PATH="${OPP_PLATFORM_UPPER}_INSTALL_PATH_VAL"
KEY_INSTALLED_VERSION="${OPP_PLATFORM_UPPER}_VERSION"

get_opts() {
  TARGET_INSTALL_PATH="$1"
  TARGET_USERNAME="$2"
  TARGET_USERGROUP="$3"
  IN_FEATURE="$4"
  INSTALL_TYPE="$5"
  IS_FOR_ALL="$6"
  IS_SETENV="$7"
  IS_DOCKER_INSTALL="$8"
  DOCKER_ROOT="$9"
  PKG_VERSION_DIR="${10}"

  if [ "${TARGET_INSTALL_PATH}" = "" ] || [ "${TARGET_USERNAME}" = "" ] ||
    [ "${TARGET_USERGROUP}" = "" ] || [ "${INSTALL_TYPE}" = "" ]; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID};ERR_DES:Empty parameters is invalid for install."
    exit 1
  fi

  INSTALL_FOR_ALL=""
  if [ "${IS_FOR_ALL}" = "y" ]; then
    INSTALL_FOR_ALL="--install_for_all"
  fi
}

init_install_env() {
  get_package_version "RUN_PKG_VERSION" "$VERSION_INFO_FILE"
  if [ "${PKG_VERSION_DIR}" = "" ]; then
    TARGET_VERSION_DIR=${TARGET_INSTALL_PATH}
  else
    TARGET_VERSION_DIR=${TARGET_INSTALL_PATH}/${PKG_VERSION_DIR}
  fi
  TARGET_MOULDE_DIR=${TARGET_VERSION_DIR}/${OPP_PLATFORM_DIR}
  TARGET_OPP_BUILT_IN=${TARGET_VERSION_DIR}/opp/built-in
  TARGET_SHARED_INFO_DIR=${TARGET_VERSION_DIR}/share/info
  INSTALL_INFO_FILE=${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/${ASCEND_INSTALL_INFO}

  if [ "$(id -u)" != "0" ]; then
    LOG_PATH_PERM="740"
    LOG_FILE_PERM="640"
    INSTALL_INFO_PERM="600"
  else
    LOG_PATH_PERM="750"
    LOG_FILE_PERM="640"
    INSTALL_INFO_PERM="644"
  fi

  if [ "${IS_FOR_ALL}" = "y" ]; then
    BUILTIN_PERM="555"
    CUSTOM_PERM="755"
    CREATE_DIR_PERM="755"
    ONLYREAD_PERM="444"
  else
    BUILTIN_PERM="550"
    CUSTOM_PERM="750"
    CREATE_DIR_PERM="750"
    ONLYREAD_PERM="440"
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

get_installed_info() {
  local key="$1"
  local res=""
  if [ -f "${INSTALL_INFO_FILE}" ]; then
    # issue #428：awk 按 $1 精确匹配键并取首个 = 之后的完整值，替代 grep 子串匹配
    # （误命中键名互为子串的其他键）与 awk -F= '{print $2}'（截断含 = 的值）
    res=$(awk -F= -v k="${key}" '$1 == k { print substr($0, index($0, "=") + 1); exit }' "${INSTALL_INFO_FILE}" 2>/dev/null)
  fi
  echo "${res}"
}

update_install_info() {
  local key_val="$1"
  local val="$2"
  local old_val=$(get_installed_info "${key_val}")
  if [ -f "${INSTALL_INFO_FILE}" ]; then
    if [ "x${old_val}" = "x" ]; then
      echo "${key_val}=${val}" >>"${INSTALL_INFO_FILE}" || return 1
    else
      # issue #428：sed -i "/${key_val}/c" 按行内容子串替换，值含 / & 等字符或键名互为
      # 子串时报错或破坏配置；改为 awk 按 $1 精确匹配键整文件重写，经临时文件回写原
      # inode，保留 comm_create_file 设置的权限与属主（不引入 mv 换 inode 的属主回退）
      # issue #618：awk/回写失败需清理或保留临时文件并向上传播失败，避免吞错
      local tmp_file="${INSTALL_INFO_FILE}.tmp.$$"
      if ! awk -F= -v k="${key_val}" -v kv="${key_val}=${val}" \
          '$1 == k { print kv; next } { print }' "${INSTALL_INFO_FILE}" > "${tmp_file}"; then
        rm -f "${tmp_file}"
        return 1
      fi
      if ! cat "${tmp_file}" > "${INSTALL_INFO_FILE}"; then
        # 回写失败时目标文件可能已被截断，保留完整的重写副本供人工恢复
        logandprint "[ERROR]: Failed to write install info. Recovery file: ${tmp_file}"
        return 1
      fi
      rm -f "${tmp_file}"
    fi
  else
    echo "${key_val}=${val}" >"${INSTALL_INFO_FILE}" || return 1
  fi
}

update_install_infos() {
  local uname="$1"
  local ugroup="$2"
  local type="$3"
  local path="$4"
  local version
  get_package_version "version" "$VERSION_INFO_FILE"
  comm_create_file "${INSTALL_INFO_FILE}" "${INSTALL_INFO_PERM}" "${TARGET_USERNAME}:${TARGET_USERGROUP}" "${IS_FOR_ALL}" || return 1

  update_install_info "${KEY_INSTALLED_UNAME}" "${uname}" || return 1
  update_install_info "${KEY_INSTALLED_UGROUP}" "${ugroup}" || return 1
  update_install_info "${KEY_INSTALLED_TYPE}" "${type}" || return 1
  update_install_info "${KEY_INSTALLED_PATH}" "${path}" || return 1
  update_install_info "${KEY_INSTALLED_VERSION}" "${version}" || return 1
}

check_file_exist() {
  local path_param="${1}"
  if [ ! -f "${path_param}" ]; then
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST};ERR_DES:The file (${path_param}) does not existed."
    exit 1
  fi
}

check_env() {
  check_file_exist "${FILELIST_FILE}"
  check_file_exist "${COMMON_PARSER_FILE}"
}

get_install_path() {
  local docker_root_tmp="$(echo "${DOCKER_ROOT}" | sed 's#/\+$##g')"
  # DOCKER_ROOT 以数据方式按字面前缀剥离，不再拼接进 sed 正则：原实现仅转义
  # "/"，值中的正则元字符（如 . * + $）会被当作通配过度剥离，$ 被再次展开，
  # sed 报错时 relative_path_val 保持空值继续安装，写入安装信息的路径错误
  relative_path_val=$(echo "${TARGET_VERSION_DIR}" | awk -v root="${docker_root_tmp}" \
    '{ if (root != "" && index($0, root) == 1) $0 = substr($0, length(root) + 1); print }' \
    | sed 's#/\+$##g')
  return
}

setenv() {
  if [ "${IS_DOCKER_INSTALL}" = y ]; then
    INSTALL_OPTION="--docker-root=${DOCKER_ROOT}"
  else
    INSTALL_OPTION=""
  fi
  if [ "${IS_SETENV}" = "y" ]; then
    INSTALL_OPTION="${INSTALL_OPTION} --setenv"
  fi
}

install_opp() {
  logandprint "[INFO]: Begin install opp module."
  comm_create_dir "${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}" "${CREATE_DIR_PERM}" "${TARGET_USERNAME}:${TARGET_USERGROUP}" "${IS_FOR_ALL}"

  setenv

  logandprint "[INFO]: Update the opp install info."

  update_install_infos "${TARGET_USERNAME}" "${TARGET_USERGROUP}" "${INSTALL_TYPE}" "${relative_path_val}"
  log_with_errorlevel "$?" "error" "[ERROR]: ERR_NO:${INSTALL_FAILED};ERR_DES:Update opp install info failed."

  # issue #428：标量参数加引号、多选项串经数组显式分词后传入，路径含空格时不再被
  # 错误拆分；INSTALL_OPTION/INSTALL_FOR_ALL 的既有空格分词语义保持不变
  local parser_args=(--package="${OPP_PLATFORM_DIR}" --install --username="${TARGET_USERNAME}" \
    --usergroup="${TARGET_USERGROUP}" --set-cann-uninstall --version="${RUN_PKG_VERSION}" \
    --use-share-info --version-dir="${PKG_VERSION_DIR}")
  if [ -n "${INSTALL_OPTION}" ]; then
    local option_words
    read -r -a option_words <<< "${INSTALL_OPTION}"
    parser_args+=("${option_words[@]}")
  fi
  if [ -n "${INSTALL_FOR_ALL}" ]; then
    parser_args+=("${INSTALL_FOR_ALL}")
  fi
  parser_args+=(--feature=all --chip=all "${INSTALL_TYPE}" "${TARGET_INSTALL_PATH}" "${FILELIST_FILE}")
  bash "${COMMON_PARSER_FILE}" "${parser_args[@]}"
  log_with_errorlevel "$?" "error" "[ERROR]: ERR_NO:${INSTALL_FAILED};ERR_DES:Install opp module files failed."

}

main() {
  logandprint "[INFO]: Command opp_install"

  get_opts "$@"

  init_install_env

  # 原 upgrade_version_dir/last_installed/last_installed_version 三次计算
  # 全程无消费点（issue #203）：每次安装空跑两遍安装信息文件查询且误导维护者
  # 以为存在升级比对逻辑，直接删除
  get_install_path

  check_env

  install_opp

  # change log dir and file owner and rights
  chmod "${LOG_PATH_PERM}" "${COMM_LOG_DIR}" 2>/dev/null
  chmod "${LOG_FILE_PERM}" "${COMM_LOGFILE}" 2>/dev/null
  chmod "${LOG_FILE_PERM}" "${COMM_OPERATION_LOGFILE}" 2>/dev/null

  chmod "${ONLYREAD_PERM}" "${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/scene.info" 2>/dev/null
  chmod "${ONLYREAD_PERM}" "${TARGET_SHARED_INFO_DIR}/${OPP_PLATFORM_DIR}/version.info" 2>/dev/null
  chmod "${ONLYREAD_PERM}" "${INSTALL_INFO_FILE}" 2>/dev/null

  logandprint "[INFO]: Installation information listed below:"
  logandprint "[INFO]: Install path: (${TARGET_VERSION_DIR}/opp)"
  logandprint "[INFO]: Install log file path: (${COMM_LOGFILE})"
  logandprint "[INFO]: Operation log file path: (${COMM_OPERATION_LOGFILE})"

  logandprint "[INFO]: Opp package installed successfully! The new version takes effect immediately."
}

main "$@"
exit 0
