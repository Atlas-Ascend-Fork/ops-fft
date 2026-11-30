#!/bin/csh
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set func_name = "$1"
switch ( "$func_name" )
    case "mk_custom_path":
        if ( "`id -u`" == 0 ) then
            exit 0
        endif
        set file_path = "$2"
        foreach line ("` cat $file_path `")
            set custom_path = "`echo '$line' | cut --only-delimited -d= -f2`"
            if ( "$custom_path" == "" ) then
                continue
            endif
            # issue #427：不使用 eval 展开配置路径（配置项含 shell 元字符时会执行任意命令），
            # 仅安全展开前导 ~ / ~/，与 common_interface.sh 口径一致（!272 检视意见）
            switch ( "$custom_path" )
                case "~":
                    set custom_path = "$HOME"
                    breaksw
                case "~/*":
                    set custom_path = "$HOME`echo '$custom_path' | cut -c3-`"
                    breaksw
                default:
                    breaksw
            endsw
            if ( ! -d "$custom_path" ) then
                mkdir -p "$custom_path"
                if ( $status != 0 ) then
                    set cur_date = "`date +'%Y-%m-%d %H:%M:%S'`"
                    echo "[Common] [$cur_date] [ERROR]: create $custom_path failed."
                    exit 1
                endif
            endif
        end
        breaksw
    default:
        breaksw
endsw
