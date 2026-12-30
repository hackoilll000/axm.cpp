#!/usr/bin/env bash
set -euo pipefail

# AXM.cpp one-line installer (Linux / macOS)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.sh | bash
# Optional env vars:
#   AXMCPP_VERSION=v0.3.0
#   AXMCPP_INSTALL_DIR=$HOME/.local/bin
#   AXMCPP_REPO=hackoilll000/axm.cpp
#   AXMCPP_FROM_SOURCE=1

REPO="${AXMCPP_REPO:-hackoilll000/axm.cpp}"
VERSION="${AXMCPP_VERSION:-latest}"
INSTALL_DIR="${AXMCPP_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE="${AXMCPP_FROM_SOURCE:-0}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "$OS" in
  linux)  PLATFORM="linux" ;;
  darwin) PLATFORM="macos" ;;
  *)
    echo "error: unsupported OS '$OS' (use install.ps1 on Windows)" >&2
    exit 1
    ;;
esac

case "$ARCH" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  arm64|aarch64) ARCH_TAG="arm64" ;;
  *)
    echo "error: unsupported CPU architecture '$ARCH'" >&2
    exit 1
    ;;
esac

ASSET="axmcpp-${PLATFORM}-${ARCH_TAG}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

verify_sha256() {
  local file="$1"
  local sums="$2"
  local name="$3"
  local expected actual
  expected="$(grep " ${name}\$" "$sums" | awk '{print $1}' | head -n1 || true)"
  if [[ -z "$expected" ]]; then
    echo "warning: checksum entry for ${name} not found; skipping SHA-256 verification" >&2
    return 0
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "warning: neither sha256sum nor shasum found; skipping SHA-256 verification" >&2
    return 0
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "error: SHA-256 mismatch for ${name} (expected ${expected}, got ${actual})" >&2
    exit 1
  fi
  echo "Verified SHA-256 for ${name}"
}

mkdir -p "$INSTALL_DIR"

if [[ "$FROM_SOURCE" != "1" ]] && command -v curl >/dev/null 2>&1; then
  if [[ "$VERSION" == "latest" ]]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
  else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
  fi
  echo "Downloading ${ASSET} from ${BASE_URL}..."
  if curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}" 2>/dev/null; then
    if curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
      verify_sha256 "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt" "$ASSET"
    else
      echo "warning: SHA256SUMS.txt not published for this release; install continuing" >&2
    fi
    chmod +x "${TMP_DIR}/${ASSET}"
    mv -f "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/axmcpp"
    echo "Installed axmcpp to ${INSTALL_DIR}/axmcpp"
    "${INSTALL_DIR}/axmcpp" --help | head -n 1 || true
    exit 0
  fi
  echo "Prebuilt release asset not found; falling back to source build..."
fi

if [[ -f "scripts/build.sh" && -f "src/main.axm" ]]; then
  echo "Building AXM.cpp from local checkout..."
  bash scripts/build.sh
  cp -f build/axmcpp "${INSTALL_DIR}/axmcpp"
  chmod +x "${INSTALL_DIR}/axmcpp"
  echo "Installed axmcpp to ${INSTALL_DIR}/axmcpp"
  exit 0
fi

echo "Cloning https://github.com/${REPO}.git..."
git clone --depth 1 "https://github.com/${REPO}.git" "${TMP_DIR}/axm.cpp"
if ! command -v axmc >/dev/null 2>&1 && [[ ! -x /tmp/AXM-LANG/release/axmc ]]; then
  echo "Cloning AXM-LANG compiler (hackoilll000/AXM-LANG)..."
  git clone --depth 1 https://github.com/hackoilll000/AXM-LANG.git /tmp/AXM-LANG
fi
(cd "${TMP_DIR}/axm.cpp" && bash scripts/build.sh)
cp -f "${TMP_DIR}/axm.cpp/build/axmcpp" "${INSTALL_DIR}/axmcpp"
chmod +x "${INSTALL_DIR}/axmcpp"
echo "Installed axmcpp to ${INSTALL_DIR}/axmcpp"
echo "Ensure ${INSTALL_DIR} is on your PATH."
