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

REQ_VER_PATH="$1"
_CURR_PATH=$(dirname "$(readlink -f "$0")")
_DEFAULT_INSTALL_PATH="/usr/local/Ascend"
FILE_NOT_EXIST="0x0080"

# Source common functions
OPP_COMMON_FILE="${_CURR_PATH}/opp_common.sh"
if [ -f "${OPP_COMMON_FILE}" ]; then
  . "${OPP_COMMON_FILE}"
fi

check_path_pre() {
  local in_checkpath_0="$1"
  local in_checkpath_1="${in_checkpath_0#*=}"
  if [ -z "${in_checkpath_1//[[:space:]]/}" ]; then
    logandprint "[WARNING]: please input correct path"
    exit 1
  fi
  # issue #430：改用标准 bash 数组替代 eval 动态变量构造（eval echo "\$arr_$i" 双层
  # 展开对输入路径中的 shell 元字符存在命令注入风险），并顺带消除 seq 0 ${len} 多出
  # 一次的越界迭代（末次访问未定义的 arr_${len}，经 select_last_dir_component 缺省串
  # 向结果集混入伪路径）
  local -a arr_items=()
  local item
  for item in ${in_checkpath_1}; do
    arr_items+=("${item}")
  done
  local -a checked_items=()
  local ret
  for item in "${arr_items[@]}"; do
    select_last_dir_component "${item}"
    ret="$last_component"
    if [ "${ret}" != "" ]; then
      checked_items+=("${item}")
    fi
  done
  if [ "${#checked_items[@]}" -eq 0 ]; then
    logandprint "[WARNING]: please input correct path"
    exit 1
  fi
  local check_all_path=""
  for item in "${checked_items[@]}"; do
    check_all_path="${item} ${check_all_path}"
  done
  checked_path="${check_all_path}"
  return
}

select_last_dir_component() {
  local path="$1"
  last_component=$(basename "${path}")
  if [ "${last_component}" = "atc" ]; then
    last_component="atc"
    return
  elif [ "${last_component}" = "fwkacllib" ]; then
    last_component="fwkacllib"
    return
  elif [ "${last_component}" = "compiler" ]; then
    last_component="compiler"
    return
  elif [ "${last_component}" = "fwkplugin" ]; then
    last_component="fwkplugin"
    return
  else
    # 未识别目录名返回空串，供 check_path_pre 过滤无效项而非拼接伪组件路径
    last_component=""
    return
  fi
}

check_version_file() {
  local pkg_path="$1"
  local component_ret="$2"
  local run_pkg_path_temp=$(dirname "${pkg_path}")
  local run_pkg_path="${run_pkg_path_temp}/${component_ret}"
  version_file="${run_pkg_path}/version.info"
  if [ -f "${version_file}" ]; then
    echo "${version_file}" 2>/dev/null
  else
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; The [${component_ret}] version.info in path [${pkg_path}] not exists."
    exit 1
  fi
  return
}

check_opp_version_file() {
  if [ -f "${_CURR_PATH}/../version.info" ]; then
    ver_info="${_CURR_PATH}/../version.info"
  elif [ -f "${_CURR_PATH}/../../version.info" ]; then
    ver_info="${_CURR_PATH}/../../version.info"
  # ops_fft/version.info -> ops_fft
  elif [ -f "${_DEFAULT_INSTALL_PATH}/ops_fft/version.info" ]; then
    ver_info="${_DEFAULT_INSTALL_PATH}/ops_fft/version.info"
  else
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; The [ops_fft] version.info not exists."
    # 自身版本信息缺失时确定性失败（issue #196）：ver_info 保持为空会导致
    # 后续依赖比对走入交互式 y/n 询问并以 0 退出，版本错配未被拦截；
    # 与 check_version_file 的既有 exit 1 口径一致
    exit 1
  fi
  return
}

check_relation() {
  local opp_ver_info="$1"
  local req_pkg_name="$2"
  local req_pkg_version="$3"
  local _COMMON_INC_FILE="${_CURR_PATH}/common_func.inc"
  if [ -f "${_COMMON_INC_FILE}" ]; then
    . "${_COMMON_INC_FILE}"
    check_pkg_ver_deps "${opp_ver_info}" "${req_pkg_name}" "${req_pkg_version}"
    ret_situation="$ver_check_status"
  else
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; The ${_COMMON_INC_FILE} not exists."
    # 公共函数库缺失属安装包损坏，确定性失败（PR #93 检视修正）：原先仅打日志
    # 且 ret_situation 保持空值，show_relation 拿空值进入交互式 y/n 询问，
    # 非交互安装场景下 read 立即读到 EOF 循环并最终按 y 继续，校验被静默跳过
    exit 1
  fi
  return
}

show_relation() {
  local relation_situation="$1"
  local req_pkg_name_val="$2"
  local req_pkg_path="$3"
  if [ "$relation_situation" = "SUCC" ]; then
    logandprint "[INFO]: Relationship of ops_fft with ${req_pkg_name_val} in path ${req_pkg_path} check successfully"
    return 0
  else
    logandprint "[WARNING]: Relationship of ops_fft with ${req_pkg_name_val} in path ${req_pkg_path} check failed. \
do you want to continue.  [y/n] "
    local yn
    while true; do
      if ! read yn; then
        echo "[ERROR]: stdin is closed; use non-interactive options or --quiet"
        exit 1
      fi
      if [ "$yn" = "n" ]; then
        echo "stop check!"
        exit 1
      elif [ "$yn" = "y" ]; then
        break
      else
        echo "[WARNING]: Input error, please input y or n to choose!"
      fi
    done
  fi
}

version_check() {
  local path_val="$1"
  #get ops_fft version
  check_opp_version_file
  local ret_check_opp_version_file="$ver_info"
  #get checked path
  check_path_pre "${path_val}"
  local ret_check_path_pre="$checked_path"
  if [ "${ret_check_path_pre}" != "" ]; then
    local var
    local ret_last_component
    local ret_check_version_file
    local ret_check_relation
    for var in ${ret_check_path_pre}; do
      # select_last_dir_component "${var}"
      # component_ret=$last_component
      #get atc or fwkacllib name
      select_last_dir_component "${var}"
      ret_last_component="$last_component"
      #get the version of atc/fwkacllib
      check_version_file "${var}" "${ret_last_component}"
      ret_check_version_file="$version_file"
      #check relation
      check_relation "${ret_check_opp_version_file}" "${ret_last_component}" "${ret_check_version_file}"
      ret_check_relation="$ret_situation"
      #show relation
      show_relation "${ret_check_relation}" "${ret_last_component}" "${var}"
    done
  fi
}

version_check "${REQ_VER_PATH}"
# 按校验结果退出（issue #196）：原无条件 exit 0 吞掉全部错误路径的失败状态，
# 上层安装器无法感知版本校验失败；version_check 内部错误路径均以 exit 1 终止，
# 走到这里说明常规成功路径完成
exit 0
