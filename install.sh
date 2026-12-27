#!/bin/sh
# Installs cvlib with a Python of its own; needs neither Python nor Node.js.
#   curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh
# Options go after "sh -s --": --no-app, --app, --torch cpu, --version X. See docs/en/guides/install.md.
set -eu

releases="${CVLIB_RELEASES:-https://github.com/hyouka0904/cvlib/releases}"
uv_release="https://github.com/astral-sh/uv/releases/latest/download"

fail() { echo "error: $*" >&2; exit 1; }

main() {
  [ "$(id -u)" -ne 0 ] || [ -n "${CVLIB_ALLOW_ROOT:-}" ] || echo "note: installing for the user root only" >&2
  case "$(uname -s)" in
    Linux)  root="${XDG_DATA_HOME:-$HOME/.local/share}/cvlib" ;;
    Darwin) root="$HOME/Library/Application Support/cvlib" ;;
    *) fail "this script is for Linux and macOS; on Windows use install.ps1" ;;
  esac
  root="${CVLIB_INSTALL_DIR:-$root}"
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) uv=uv-x86_64-unknown-linux-gnu ;;
    Linux-aarch64 | Linux-arm64) uv=uv-aarch64-unknown-linux-gnu ;;
    Darwin-arm64) uv=uv-aarch64-apple-darwin ;;
    *) fail "PyTorch has no packages for this machine ($(uname -sm))" ;;
  esac
  if command -v curl >/dev/null 2>&1; then
    get() { curl -fLsS --retry 3 -o "$2" "$1"; }
  elif command -v wget >/dev/null 2>&1; then
    get() { wget -q -O "$2" "$1"; }
  else
    fail "curl or wget is needed"
  fi

  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  trap 'exit 130' INT TERM
  if [ ! -x "$root/uv" ]; then
    echo "==> downloading uv (it manages the Python environment)"
    get "$uv_release/$uv.tar.gz" "$tmp/uv.tar.gz" || fail "cannot download uv from github.com"
    get "$uv_release/$uv.tar.gz.sha256" "$tmp/uv.sha256" || fail "cannot download uv from github.com"
    want="$(cut -d' ' -f1 <"$tmp/uv.sha256")"
    if command -v sha256sum >/dev/null 2>&1; then
      have="$(sha256sum "$tmp/uv.tar.gz" | cut -d' ' -f1)"
    else
      have="$(shasum -a 256 "$tmp/uv.tar.gz" | cut -d' ' -f1)"
    fi
    [ "$want" = "$have" ] || fail "the download of uv is damaged; try again"
    tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
    mkdir -p "$root"
    mv "$tmp/$uv/uv" "$root/uv"
  fi
  installer="${CVLIB_INSTALLER:-}"
  if [ -z "$installer" ]; then
    installer="$tmp/installer.py"
    get "$releases/latest/download/installer.py" "$installer" || fail "cannot download the installer from $releases"
  fi
  UV_PYTHON_INSTALL_DIR="$root/python" UV_CACHE_DIR="$root/cache" \
    "$root/uv" run --quiet --no-project --no-config --managed-python --python 3.12 "$installer" "$@" </dev/null
}

main "$@"
