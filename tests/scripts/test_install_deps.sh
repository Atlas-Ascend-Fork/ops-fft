#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# Source the library functions without running the dependency installer.
source "$repo_root/install_deps.sh"

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

cat > "$tmp_dir/environment.sh" <<'EOF'
export INSTALL_DEPS_SOURCE_TEST=preserved
EOF
run_command source "$tmp_dir/environment.sh"
[[ "${INSTALL_DEPS_SOURCE_TEST:-}" == "preserved" ]]

run_command printf 'stdout-is-preserved\n' | cat > "$tmp_dir/stdout.txt"
[[ "$(cat "$tmp_dir/stdout.txt")" == "stdout-is-preserved" ]]

set +e
run_command bash -c 'exit 23' 2>"$tmp_dir/error.txt"
status=$?
set -e
[[ "$status" -eq 23 ]]
grep -q 'exit code: 23' "$tmp_dir/error.txt"

# issue #312: parse_gcc_version must tolerate Ubuntu / RHEL / no-suffix vendor
# string formats (the former awk '$4' field-position parse took the date on RHEL
# and an empty string on short outputs). Fake compilers cover the three shapes;
# they are passed by absolute path so the helper's own head/grep pipeline keeps
# the normal PATH (a PATH-prefix function call would leak into the pipeline).
fake_bin="$tmp_dir/fakebin"
mkdir -p "$fake_bin"
printf '#!/usr/bin/env bash\necho "gcc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"\n' > "$fake_bin/gcc-ubuntu"
printf '#!/usr/bin/env bash\necho "gcc (GCC) 8.3.1 20190507 (Red Hat 8.3.1-4.5)"\n' > "$fake_bin/gcc-rhel"
printf '#!/usr/bin/env bash\nif [ "${1:-}" = "-dumpfullversion" ]; then printf "12.2.0\\n"; else echo "gcc (GCC) 12"; fi\n' > "$fake_bin/gcc-short"
chmod +x "$fake_bin/gcc-ubuntu" "$fake_bin/gcc-rhel" "$fake_bin/gcc-short"

[[ "$(parse_gcc_version "$fake_bin/gcc-ubuntu")" == "11.4.0" ]]
[[ "$(parse_gcc_version "$fake_bin/gcc-rhel")" == "8.3.1" ]]
[[ "$(parse_gcc_version "$fake_bin/gcc-short")" == "12.2.0" ]]
[[ "$(parse_gcc_version "$tmp_dir/definitely-missing-compiler")" == "0.0.0" ]]

# A newer Python should warn and continue without attempting a package install.
for version in 3.13.0 3.14.0 3.15.0; do
    if ! (
        python3() { printf 'Python %s\n' "$version"; }
        run_command() { echo "unexpected package installation"; return 1; }
        OS=debian
        PKG_MANAGER=apt
        install_python
    ) > "$tmp_dir/python-$version.log" 2>&1; then
        echo "install_python failed for Python $version"
        cat "$tmp_dir/python-$version.log"
        exit 1
    fi
    if grep -q 'unexpected package installation' "$tmp_dir/python-$version.log"; then
        echo "install_python attempted package installation for Python $version"
        exit 1
    fi
done

echo "install_deps.sh run_command and parse_gcc_version tests passed"

# issue: install_pigz asks [Y/n] when pigz is missing or too old; with a closed stdin (CI,
# Dockerfile) the prompt must not abort the whole dependency installation.
pigz_bin="${tmp_dir}/bin"
mkdir -p "${pigz_bin}"
cat > "${pigz_bin}/pigz" <<'PIGZ'
#!/usr/bin/env bash
echo "pigz 2.3.5"
PIGZ
chmod +x "${pigz_bin}/pigz"
set +e
PATH="${pigz_bin}:${PATH}" bash -c 'source "$1"; install_pigz; echo "PIGZ_STEP_DONE"' _ "${repo_root}/install_deps.sh" \
    < /dev/null > "${tmp_dir}/pigz_eof.txt" 2>&1
status=$?
set -e
[[ "${status}" == "0" ]]
grep -q 'Current pigz version: 2.3.5' "${tmp_dir}/pigz_eof.txt"
grep -q 'Skipping pigz installation (non-interactive stdin)' "${tmp_dir}/pigz_eof.txt"
grep -q 'PIGZ_STEP_DONE' "${tmp_dir}/pigz_eof.txt"

# an explicit answer still decides whether pigz is installed. The recording stub
# must live inside the subshell: functions do not cross the `bash -c` boundary
# and sourcing install_deps.sh redefines run_command there, so a parent-shell
# stub can never observe an install attempt (its negative grep stays true).
pigz_answer_case() {
    local answer="$1" log="$2"
    set +e
    PATH="${pigz_bin}:${PATH}" PIGZ_CMD_LOG="${tmp_dir}/pigz_cmd.log" bash -c '
        source "$1"
        run_command() { printf "run_command: %s\n" "$*" >> "$PIGZ_CMD_LOG"; }
        OS="rhel"
        PKG_MANAGER="yum"
        install_pigz
        echo "PIGZ_STEP_DONE"
    ' _ "${repo_root}/install_deps.sh" <<< "${answer}" > "${log}" 2>&1
    local case_status=$?
    set -e
    [[ "${case_status}" == "0" ]]
    grep -q 'PIGZ_STEP_DONE' "${log}"
}

: > "${tmp_dir}/pigz_cmd.log"
pigz_answer_case "n" "${tmp_dir}/pigz_no.txt"
grep -q 'Skipping pigz installation' "${tmp_dir}/pigz_no.txt"
[[ ! -s "${tmp_dir}/pigz_cmd.log" ]]

# answering Y must actually attempt the package install
: > "${tmp_dir}/pigz_cmd.log"
pigz_answer_case "Y" "${tmp_dir}/pigz_yes.txt"
grep -q 'Installing pigz' "${tmp_dir}/pigz_yes.txt"
grep -q 'pigz installation failed' "${tmp_dir}/pigz_yes.txt"
grep -q 'sudo yum install -y pigz' "${tmp_dir}/pigz_cmd.log"

# a bare Enter (empty REPLY) must take the documented [Y/n] default (yes) and
# attempt the install, not silently skip like an explicit "n"
: > "${tmp_dir}/pigz_cmd.log"
pigz_answer_case "" "${tmp_dir}/pigz_enter.txt"
grep -q 'Installing pigz' "${tmp_dir}/pigz_enter.txt"
grep -q 'sudo yum install -y pigz' "${tmp_dir}/pigz_cmd.log"

echo "test_install_deps (pigz prompt): PASS"

# --help with extra trailing arguments must fail instead of returning 0 silently
bash "${repo_root}/install_deps.sh" --help > /dev/null
! bash "${repo_root}/install_deps.sh" --help --unexpected > /dev/null 2>&1
echo "test_install_deps (help extra args): PASS"

# A cmake binary whose --version fails (wrapper script / unconfigured toolchain)
# must not abort the whole dependency install: the probe pipeline runs under
# `set -euo pipefail`, and an unguarded failing substitution kills install_cmake
# (and with it every later dependency) with no diagnostic — worse than cmake
# being absent, which normally reaches the install branch. The probe must drop
# the failure and follow the designed path: attempt the install, then report
# the still-failing check and exit 1.
broken_cmake_bin="${tmp_dir}/cmakebin"
mkdir -p "${broken_cmake_bin}"
cat > "${broken_cmake_bin}/cmake" <<'BROKEN_CMAKE'
#!/usr/bin/env bash
echo 'cmake version 3.28.3'
exit 1
BROKEN_CMAKE
chmod +x "${broken_cmake_bin}/cmake"
set +e
(
    # production shape: install_deps.sh runs install_cmake under set -euo pipefail
    set -e
    export PATH="${broken_cmake_bin}:${PATH}"
    run_command() { printf 'run_command: %s\n' "$*"; }
    OS="debian"
    PKG_MANAGER="apt"
    install_cmake
    echo "CMAKE_STEP_DONE"
) > "${tmp_dir}/cmake_broken.log" 2>&1
cmake_broken_status=$?
set -e
[[ "${cmake_broken_status}" == "1" ]]
grep -q 'Installing CMake...' "${tmp_dir}/cmake_broken.log"
grep -q 'run_command: sudo apt install -y cmake make' "${tmp_dir}/cmake_broken.log"
grep -q "CMake version still doesn't meet requirements" "${tmp_dir}/cmake_broken.log"
if grep -q 'CMAKE_STEP_DONE' "${tmp_dir}/cmake_broken.log"; then
    echo "install_cmake did not take the designed post-install rejection path"
    cat "${tmp_dir}/cmake_broken.log"
    exit 1
fi

echo "test_install_deps (broken cmake probe): PASS"

# The same hidden failure shape for the GCC probe: a compiler that exists but
# whose --version/-dumpfullversion fails (wrapper / unconfigured toolchain) must
# not kill its caller. Unguarded, the ver=$(...) pipe fails under
# `set -euo pipefail`, and any shell with errexit active (e.g. a direct call
# instead of a command substitution) aborts silently with no diagnostic. The
# fallback keeps the probe total: it always returns a version string
# (0.0.0 on total probe failure), so the designed fallback always runs.
broken_gcc_bin="${tmp_dir}/gccbin"
mkdir -p "${broken_gcc_bin}"
cat > "${broken_gcc_bin}/gcc" <<'BROKEN_GCC'
#!/usr/bin/env bash
echo '12.2.0'
exit 1
BROKEN_GCC
chmod +x "${broken_gcc_bin}/gcc"
set +e
(
    set -e
    parse_gcc_version "${broken_gcc_bin}/gcc"
) > "${tmp_dir}/gcc_broken.log" 2>&1
gcc_broken_status=$?
set -e
[[ "${gcc_broken_status}" == "0" ]]
[[ "$(cat "${tmp_dir}/gcc_broken.log")" == "0.0.0" ]]

echo "test_install_deps (broken gcc probe): PASS"

(
    python3() { echo "Python 3.11.0"; return 1; }
    pigz() { echo "pigz 2.8"; return 1; }
    run_command() { :; }
    OS=debian
    PKG_MANAGER=apt
    if (install_python) > "$tmp_dir/python_failed.log"; then
        echo "failed Python probe accepted"
        cat "$tmp_dir/python_failed.log"
        exit 1
    fi
    grep -q 'does not meet requirements' "$tmp_dir/python_failed.log" || {
        cat "$tmp_dir/python_failed.log"
        exit 1
    }
    install_pigz <<< Y > "$tmp_dir/pigz_failed.log"
    grep -q 'pigz installation failed' "$tmp_dir/pigz_failed.log" || {
        cat "$tmp_dir/pigz_failed.log"
        exit 1
    }
)
echo "test_install_deps (failed Python and pigz probes): PASS"

# macOS keg-only 复探：带版本号/keg-only 的 formula（gawk、python@3.9、gcc@11、cmake）
# 按设计不链接进 PATH，brew install 成功后 command -v 复探永远落空，安装器曾对实际
# 已装好的依赖误报 "installation failed" 并以 1 退出。桩按真实 Homebrew 布局布设：
# python@3.9 的 keg/bin 只有版本化名（python3.9），无版本名 python3 在 libexec/bin；
# gcc@11 的 keg 只有版本化名（gcc-11/g++-11），全域无裸名。修复后复探须分别经
# libexec/bin 与会话软链目录命中真实安装位置并成功收尾。
macos_root="${tmp_dir}/macos"
mkdir -p "${macos_root}/bin" "${macos_root}/home" "${macos_root}/tmp" \
    "${macos_root}/opt/gawk/bin" "${macos_root}/opt/python@3.9/bin" \
    "${macos_root}/opt/python@3.9/libexec/bin" \
    "${macos_root}/opt/gcc@11/bin" "${macos_root}/opt/cmake/bin"
# 最小 PATH 沙箱：只暴露假系统工具与脚本所需的外部命令（shebang 一律绝对路径，
# 因为沙箱 PATH 内没有 bash/env 可供 #!/usr/bin/env 解析）
printf '#!/bin/bash\nif [ "${1:-}" = "-s" ]; then echo Darwin; fi\n' > "${macos_root}/bin/uname"
printf '#!/bin/bash\nexit 0\n' > "${macos_root}/bin/xcode-select"
cat > "${macos_root}/bin/brew" <<'BREW'
#!/bin/bash
if [ "$1" = "--prefix" ]; then
    if [ -n "${2:-}" ]; then echo "${BREW_ROOT}/opt/$2"; else echo "${BREW_ROOT}"; fi
    exit 0
fi
if [ "$1" = "install" ]; then echo "brew $*" >> "${BREW_ROOT}/brew.log"; fi
exit 0
BREW
printf '#!/bin/bash\necho "GNU awk, version 5.1.0"\n' > "${macos_root}/opt/gawk/bin/gawk"
printf '#!/bin/bash\necho "Python 3.9.7"\n' > "${macos_root}/opt/python@3.9/bin/python3.9"
ln -s ../../bin/python3.9 "${macos_root}/opt/python@3.9/libexec/bin/python3"
printf '#!/bin/bash\necho "gcc (Homebrew GCC 11.5.0) 11.5.0"\n' > "${macos_root}/opt/gcc@11/bin/gcc-11"
printf '#!/bin/bash\necho "g++ (Homebrew GCC 11.5.0) 11.5.0"\n' > "${macos_root}/opt/gcc@11/bin/g++-11"
printf '#!/bin/bash\necho "cmake version 3.28.3"\n' > "${macos_root}/opt/cmake/bin/cmake"
chmod +x "${macos_root}/bin/"* "${macos_root}/opt/"*"/bin/"*
for tool in grep head awk ln mktemp; do ln -s "$(command -v "${tool}")" "${macos_root}/bin/${tool}"; done

macos_installer() {
    local fn="$1" log="$2" status=0
    (
        export PATH="${macos_root}/bin"
        export BREW_ROOT="${macos_root}"
        export HOME="${macos_root}/home"
        export TMPDIR="${macos_root}/tmp"
        source "${repo_root}/install_deps.sh"
        detect_os
        "${fn}"
    ) > "${log}" 2>&1 || status=$?
    [[ "${status}" == "0" ]] || { cat "${log}" >&2; return 1; }
}

macos_installer install_gawk "${tmp_dir}/macos_gawk.log"
grep -q 'Gawk installed successfully' "${tmp_dir}/macos_gawk.log"
grep -q 'brew install gawk' "${macos_root}/brew.log"

macos_installer install_python "${tmp_dir}/macos_python.log"
grep -q 'Python installed successfully (3.9.7)' "${tmp_dir}/macos_python.log"
# zshrc 提示必须指向 keg 实际位置：在干净沙箱 PATH 下 source 后 python3（libexec/bin
# 的无版本名符号链接）须可解析。原断言固化的 /usr/local/opt/python@3.9/bin 在两种
# 架构下均失效（keg/bin 只有版本化名；Apple Silicon 前缀为 /opt/homebrew）
(
    export PATH="${macos_root}/bin"
    # shellcheck disable=SC1091
    source "${macos_root}/home/.zshrc"
    command -v python3 > /dev/null
) || { echo "zshrc python hint does not resolve python3"; cat "${macos_root}/home/.zshrc"; exit 1; }

macos_installer install_gcc "${tmp_dir}/macos_gcc.log"
grep -q 'GCC installed successfully (11.5.0)' "${tmp_dir}/macos_gcc.log"
# CC/CXX 必须指向真实存在的 keg 二进制；原 /usr/local/bin/gcc-11 恒不存在
# （keg-only 不链接进 PATH），用户按提示重开终端后构建必然找不到编译器
(
    export PATH="${macos_root}/bin"
    # shellcheck disable=SC1091
    source "${macos_root}/home/.zshrc"
    [ -n "${CC:-}" ] && [ -x "${CC}" ] && [ -n "${CXX:-}" ] && [ -x "${CXX}" ]
) || { echo "zshrc gcc hint CC/CXX not executable"; cat "${macos_root}/home/.zshrc"; exit 1; }

macos_installer install_cmake "${tmp_dir}/macos_cmake.log"
grep -q 'CMake installed successfully (3.28.3)' "${tmp_dir}/macos_cmake.log"

echo "test_install_deps (macos keg-only reprobe): PASS"

# version_ge must tolerate distro / pre-release suffixes (e.g. from -dumpfullversion)
# without crashing on base-10 arithmetic (10#...) under set -euo pipefail.
version_ge "11.4.0-ubuntu1" "7.3.0"
version_ge "12-experimental" "7.3.0"
version_ge "12ubuntu1" "7.3.0"
version_ge "3.28.0" "3.28.0-rc1"
if version_ge "7.3.0-rc1" "7.3.0"; then
    echo "FAIL: pre-release 7.3.0-rc1 unexpectedly satisfied 7.3.0"
    exit 1
fi
if version_ge "3.6.9-ubuntu1" "3.7.0"; then
    echo "FAIL: 3.6.9-ubuntu1 unexpectedly satisfied 3.7.0"
    exit 1
fi
echo "test_install_deps (version_ge suffix safety): PASS"
