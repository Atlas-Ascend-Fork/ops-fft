# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

function strip(input) {
    sub(/^[[:space:]]+/, "", input)
    sub(/[[:space:]]+$/, "", input)
    return input
}

function cmp_version_seg(a, b) {
    if (a ~ /^[0-9]+$/ && b ~ /^[0-9]+$/) {
        # Compare decimal strings without rounding long build identifiers.
        sub(/^0+/, "", a)
        sub(/^0+/, "", b)
        if (length(a) != length(b)) {
            return length(a) < length(b) ? -1 : 1
        }
        if (("x" a) < ("x" b)) {
            return -1
        }
        if (("x" a) > ("x" b)) {
            return 1
        }
        return 0
    }
    # version_info.py orders textual segments before numeric release segments.
    if (a ~ /^[0-9]+$/) {
        return 1
    }
    if (b ~ /^[0-9]+$/) {
        return -1
    }
    if (a < b) {
        return -1
    }
    if (a > b) {
        return 1
    }
    return 0
}

function check_compatible_le(version_arr, len_version_arr, require_arr, len_require_arr,  i, cmp) {
    for (i = 1; i <= len_require_arr; i++) {
        if (require_arr[i] == "") {
            continue
        }
        # len_version_arr lt len_require_arr
        if (i > len_version_arr) {
            return 1
        }
        cmp = cmp_version_seg(version_arr[i], require_arr[i])
        if (cmp < 0) {
            return 1
        }
        if (cmp > 0) {
            return 0
        }
    }
    # 版本段数多于需求且需求段全等：版本已越过上界（如 9.0.1 对 <=9.0），判不兼容，
    # 与 version_le/version_valid 的区间上界口径一致；check_compatible_ge 的同形分支
    # 在 ">=" 下"更长即更大"成立，此处不等号方向相反，原实现误沿用了 GE 的结论。
    if (len_version_arr > len_require_arr) {
        return 0
    }
    # len_version_arr eq len_require_arr
    return 1
}

function check_compatible_lt(version_arr, len_version_arr, require_arr, len_require_arr,  i, cmp) {
    for (i = 1; i <= len_require_arr; i++) {
        if (require_arr[i] == "") {
            continue
        }
        # len_version_arr lt len_require_arr
        if (i > len_version_arr) {
            return 1
        }
        cmp = cmp_version_seg(version_arr[i], require_arr[i])
        if (cmp < 0) {
            return 1
        }
        if (cmp > 0) {
            return 0
        }
    }
    if (len_version_arr > len_require_arr) {
        return 0
    }
    # len_version_arr eq len_require_arr
    return 0
}

function check_compatible_ge(version_arr, len_version_arr, require_arr, len_require_arr,  i, cmp) {
    for (i = 1; i <= len_require_arr; i++) {
        if (require_arr[i] == "") {
            continue
        }
        # len_version_arr lt len_require_arr
        if (i > len_version_arr) {
            return 0
        }
        cmp = cmp_version_seg(version_arr[i], require_arr[i])
        if (cmp < 0) {
            return 0
        }
        if (cmp > 0) {
            return 1
        }
    }
    if (len_version_arr > len_require_arr) {
        return 1
    }
    # len_version_arr eq len_require_arr
    return 1
}

function check_compatible_gt(version_arr, len_version_arr, require_arr, len_require_arr,  i, cmp) {
    for (i = 1; i <= len_require_arr; i++) {
        if (require_arr[i] == "") {
            continue
        }
        # len_version_arr lt len_require_arr
        if (i > len_version_arr) {
            return 0
        }
        cmp = cmp_version_seg(version_arr[i], require_arr[i])
        if (cmp < 0) {
            return 0
        }
        if (cmp > 0) {
            return 1
        }
    }
    if (len_version_arr > len_require_arr) {
        return 1
    }
    # len_version_arr eq len_require_arr
    return 0
}

function check_compatible_eq(version_arr, len_version_arr, require_arr, len_require_arr,  i, cmp) {
    for (i = 1; i <= len_require_arr; i++) {
        if (require_arr[i] == "") {
            continue
        }
        # len_version_arr lt len_require_arr
        if (i > len_version_arr) {
            return 0
        }
        cmp = cmp_version_seg(version_arr[i], require_arr[i])
        if (cmp != 0) {
            return 0
        }
    }
    if (len_version_arr > len_require_arr) {
        return 1
    }
    # len_version_arr eq len_require_arr
    return 1
}

function check_compatible(version_arr, len_version_arr, require,  require_arr, len_require_arr, pos) {
    len_require_arr = split(require, require_arr, ".")

    pos = match(require_arr[1], /^>=/)
    if (pos != 0) {
        require_arr[1] = strip(substr(require_arr[1], pos + RLENGTH))
        return check_compatible_ge(version_arr, len_version_arr, require_arr, len_require_arr)
    }

    pos = match(require_arr[1], /^>/)
    if (pos != 0) {
        require_arr[1] = strip(substr(require_arr[1], pos + RLENGTH))
        return check_compatible_gt(version_arr, len_version_arr, require_arr, len_require_arr)
    }

    pos = match(require_arr[1], /^<=/)
    if (pos != 0) {
        require_arr[1] = strip(substr(require_arr[1], pos + RLENGTH))
        return check_compatible_le(version_arr, len_version_arr, require_arr, len_require_arr)
    }

    pos = match(require_arr[1], /^</)
    if (pos != 0) {
        require_arr[1] = strip(substr(require_arr[1], pos + RLENGTH))
        return check_compatible_lt(version_arr, len_version_arr, require_arr, len_require_arr)
    }

    return check_compatible_eq(version_arr, len_version_arr, require_arr, len_require_arr)
}

BEGIN {
    len_all_required_arr = split(all_required, all_required_arr, ",")

    for (i = 1; i <= len_all_required_arr; i++) {
        all_required_arr[i] = strip(all_required_arr[i])
        if (all_required_arr[i] ~ /^([<>]=?)?$/) {
            printf("F")
            exit
        }
    }

    compated = 0

    in_gt = 0
    matched_gt = 0

    len_version_arr = split(version, version_arr, ".")

    for (i = 1; i <= len_all_required_arr; i++) {
        one_compated = check_compatible(version_arr, len_version_arr, all_required_arr[i])

        pos = match(all_required_arr[i], /^>/)
        if (pos != 0) {
            gt_require = 1
            lt_require = 0
            eq_require = 0
        } else {
            pos = match(all_required_arr[i], /^</)
            if (pos != 0) {
                gt_require = 0
                lt_require = 1
                eq_require = 0
            } else {
                gt_require = 0
                lt_require = 0
                eq_require = 1
            }
        }

        if (matched_gt) {
            if (one_compated) {
                # gt after gt, all compated.
                if (gt_require) {
                    matched_gt = 1
                    in_gt = 1
                    continue
                }
                # lt after gt, all compated.
                if (lt_require) {
                    compated = 1
                    matched_gt = 0
                    in_gt = 0
                    break
                }
                # eq after gt, all compated.
                if (eq_require) {
                    # eq compated, go.
                    compated = 1
                    break
                }
            } else {
                # miscompated.
                # gt after gt, compated first gt. miscompated second gt.
                if (gt_require) {
                    matched_gt = 0
                    in_gt = 1
                    continue
                }
                # lt after gt, compated first gt. miscompated second lt.
                if (lt_require) {
                    matched_gt = 0
                    in_gt = 0
                    continue
                }
                # eq after gt, compated first gt. miscompated second eq.
                if (eq_require) {
                    continue
                }
            }
        } else {
            if (one_compated) {
                if (gt_require) {
                    matched_gt = !in_gt
                    in_gt = 1
                    continue
                }
                if (lt_require) {
                    if (in_gt) {
                        matched_gt = 0
                        in_gt = 0
                        continue
                    } else {
                        compated = 1
                        break
                    }
                }
                if (eq_require) {
                    # eq compated, go.
                    compated = 1
                    break
                }
            } else {
                # miscompated.
                if (gt_require) {
                    matched_gt = 0
                    in_gt = 1
                    continue
                }
                if (lt_require) {
                    matched_gt = 0
                    in_gt = 0
                    continue
                }
                if (eq_require) {
                    continue
                }
            }
        }
    }

    if (matched_gt) {
        compated = 1
    }

    if (compated == 0) {
        printf("F")
    } else {
        printf("T")
    }
}
