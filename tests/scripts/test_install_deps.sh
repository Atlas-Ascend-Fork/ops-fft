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
grep -q 'sudo yum install -y pigz' "${tmp_dir}/pigz_cmd.log"

# a bare Enter (empty REPLY) must take the documented [Y/n] default (yes) and
# attempt the install, not silently skip like an explicit "n"
: > "${tmp_dir}/pigz_cmd.log"
pigz_answer_case "" "${tmp_dir}/pigz_enter.txt"
grep -q 'Installing pigz' "${tmp_dir}/pigz_enter.txt"
grep -q 'sudo yum install -y pigz' "${tmp_dir}/pigz_cmd.log"

echo "test_install_deps (pigz prompt): PASS"
