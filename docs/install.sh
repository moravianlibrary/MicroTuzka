#!/bin/sh
set -eu

main() {
    repo="moravianlibrary/MicroTuzka"
    python_version="3.12"
    docs="https://moravianlibrary.github.io/MicroTuzka"

    gpu=0
    case "${MICROTUZKA_GPU:-}" in
        ""|0|false|no) ;;
        *) gpu=1 ;;
    esac

    check_platform
    need_downloader

    uv=$(find_uv)
    if [ -z "$uv" ]; then
        say "Installing uv, the tool that installs MicroTuzka and its Python..."
        download https://astral.sh/uv/install.sh | sh || fail "uv could not be installed."
        uv=$(find_uv)
        [ -n "$uv" ] || fail "uv was installed but cannot be found. Open a new terminal and run this line again."
    fi

    tag="${MICROTUZKA_VERSION:-}"
    if [ -z "$tag" ]; then
        tag=$(latest_tag) || fail "could not reach GitHub to find the latest MicroTuzka release."
    fi
    case "$tag" in
        v[0-9]*) ;;
        *) fail "could not find the latest MicroTuzka release (got '$tag')." ;;
    esac
    archive="https://github.com/$repo/archive/refs/tags/$tag.zip"

    bin=$("$uv" tool dir --bin)
    PATH=$(path_without "$bin") "$uv" tool update-shell >/dev/null 2>&1 || true
    PATH="$bin:$PATH"
    export PATH

    if [ "$gpu" = 1 ]; then
        install_gpu
    else
        install_cpu
    fi

    "$bin/microtuzka" --version >/dev/null 2>&1 || fail "MicroTuzka was installed but does not start."

    say ""
    if [ "$gpu" = 1 ]; then
        say "MicroTuzka $tag with the GPU runtime is installed."
        say "Close this terminal window, open a new one, and type:  microtuzka scans/ --device gpu --out-dir results"
    else
        say "MicroTuzka $tag is installed."
        say "Close this terminal window, open a new one, and type:  microtuzka scan.jpg --out-dir results"
    fi
}

install_cpu() {
    say "Installing MicroTuzka $tag. This downloads about 150 megabytes and takes a minute or two..."
    rm -f "$bin/microtuzka"
    "$uv" tool install --force --python "$python_version" "$archive" \
        || fail "uv could not install MicroTuzka $tag."
}

install_gpu() {
    command -v nvidia-smi >/dev/null 2>&1 \
        || fail "nvidia-smi was not found. Install the NVIDIA driver (580 or newer) first."
    data="${XDG_DATA_HOME:-$HOME/.local/share}/microtuzka"
    venv="$data/gpu"
    requirements="$data/requirements-gpu.txt"

    say "Installing MicroTuzka $tag with the GPU runtime. This downloads several gigabytes and takes a while..."
    mkdir -p "$data" "$bin"
    download "https://raw.githubusercontent.com/$repo/$tag/requirements-gpu.txt" > "$requirements" \
        || fail "could not download the GPU requirements for $tag."
    rm -rf "$venv"
    "$uv" venv --quiet --python "$python_version" "$venv" \
        || fail "uv could not create the GPU environment."
    "$uv" pip install --python "$venv/bin/python" -r "$requirements" \
        || fail "uv could not install the GPU dependencies."
    "$uv" pip install --python "$venv/bin/python" --no-deps "$archive" \
        || fail "uv could not install MicroTuzka $tag."
    "$uv" tool uninstall microtuzka >/dev/null 2>&1 || true
    ln -sf "$venv/bin/microtuzka" "$bin/microtuzka"
}

say() {
    printf '%s\n' "$*"
}

fail() {
    printf '\nMicroTuzka install failed: %s\n' "$*" >&2
    printf 'Help: %s/troubleshooting/\n' "$docs" >&2
    exit 1
}

check_platform() {
    os=$(uname -s)
    arch=$(uname -m)
    if [ "$gpu" = 1 ]; then
        if [ "$os" != "Linux" ] || [ "$arch" != "x86_64" ]; then
            fail "the GPU runtime installs on x86-64 Linux only. Run this line without MICROTUZKA_GPU for the CPU version."
        fi
        return
    fi
    case "$os" in
        Linux) ;;
        Darwin)
            if [ "$arch" != "arm64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" != "1" ]; then
                fail "Intel Macs are not supported. Use the Docker image instead: $docs/docker/"
            fi
            if [ "$arch" != "arm64" ]; then
                fail "this Terminal runs under Rosetta. Open Terminal without 'Open using Rosetta' and run this line again."
            fi
            ;;
        *) fail "unsupported system '$os'. On Windows, use the PowerShell line from $docs/install/" ;;
    esac
}

need_downloader() {
    if command -v curl >/dev/null 2>&1; then
        return
    fi
    if command -v wget >/dev/null 2>&1; then
        return
    fi
    fail "neither curl nor wget is installed."
}

download() {
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf "$1"
    else
        wget -qO- "$1"
    fi
}

latest_tag() {
    url="https://github.com/$repo/releases/latest"
    if command -v curl >/dev/null 2>&1; then
        final=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$url") || return 1
    else
        final=$(wget -S --spider "$url" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tail -n 1 | tr -d '\r' | sed 's/ .*//') || return 1
    fi
    printf '%s\n' "${final##*/}"
}

path_without() {
    printf '%s\n' "$PATH" | tr ':' '\n' | grep -vxF "$1" | grep -vxF "$1/" | paste -sd: -
}

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return
    fi
    for dir in "${XDG_BIN_HOME:-}" "$HOME/.local/bin" "${CARGO_HOME:-$HOME/.cargo}/bin"; do
        if [ -n "$dir" ] && [ -x "$dir/uv" ]; then
            printf '%s\n' "$dir/uv"
            return
        fi
    done
}

main "$@"
