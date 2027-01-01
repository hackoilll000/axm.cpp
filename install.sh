#!/usr/bin/env bash
set -euo pipefail

# AXM.cpp one-line installer (Linux / macOS / Android Termux)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.sh | bash
# Optional env vars:
#   AXMCPP_VERSION=v0.6.0
#   AXMCPP_INSTALL_DIR=$HOME/.local/bin
#   AXMCPP_REPO=hackoilll000/axm.cpp
#   AXMCPP_FROM_SOURCE=1

REPO="${AXMCPP_REPO:-hackoilll000/axm.cpp}"
VERSION="${AXMCPP_VERSION:-v0.6.0}"
INSTALL_DIR="${AXMCPP_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE="${AXMCPP_FROM_SOURCE:-0}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

if [[ -n "${ANDROID_ROOT:-}" || -n "${TERMUX_VERSION:-}" || "$OS" == *"android"* ]]; then
  PLATFORM="android"
elif [[ "$OS" == "linux" ]]; then
  PLATFORM="linux"
elif [[ "$OS" == "darwin" ]]; then
  PLATFORM="macos"
else
  echo "error: unsupported OS '$OS' (use install.ps1 on Windows)" >&2
  exit 1
fi

case "$ARCH" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  arm64|aarch64) ARCH_TAG="arm64" ;;
  *)
    echo "error: unsupported CPU architecture '$ARCH'" >&2
    exit 1
    ;;
esac

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

verify_sha256() {
  local file="$1"
  local sums="$2"
  local name="$3"
  local expected actual
  expected="$(grep -E " (\./)?${name}\$" "$sums" | awk '{print $1}' | head -n1 || true)"
  if [[ -z "$expected" ]]; then
    echo "error: checksum entry for ${name} not found in SHA256SUMS.txt" >&2
    exit 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "error: neither sha256sum nor shasum found; refusing unverified binary install" >&2
    exit 1
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "error: SHA-256 mismatch for ${name} (expected ${expected}, got ${actual})" >&2
    exit 1
  fi
  echo "Verified SHA-256 for ${name}: ${actual}"
}

mkdir -p "$INSTALL_DIR"

if [[ "$FROM_SOURCE" != "1" ]] && command -v curl >/dev/null 2>&1; then
  if [[ "$VERSION" == "latest" ]]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
    CANDIDATES=("axmcpp-${PLATFORM}-${ARCH_TAG}")
  else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
    CANDIDATES=(
      "axmcpp-${VERSION}-${PLATFORM}-${ARCH_TAG}"
      "axmcpp-${PLATFORM}-${ARCH_TAG}"
    )
  fi

  for ASSET in "${CANDIDATES[@]}"; do
    echo "Trying ${BASE_URL}/${ASSET}..."
    if curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}" 2>/dev/null; then
      if ! curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
        echo "error: SHA256SUMS.txt missing from release ${VERSION}; refusing unverified install" >&2
        exit 1
      fi
      verify_sha256 "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt" "$ASSET"
      chmod +x "${TMP_DIR}/${ASSET}"
      mv -f "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/axmcpp"
      echo "Installed axmcpp to ${INSTALL_DIR}/axmcpp"
      "${INSTALL_DIR}/axmcpp" --help | head -n 1 || true
      exit 0
    fi
  done
  echo "Prebuilt release asset not found for ${PLATFORM}-${ARCH_TAG}; falling back to source build..."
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
(cd "${TMP_DIR}/axm.cpp" && bash scripts/build.sh)
cp -f "${TMP_DIR}/axm.cpp/build/axmcpp" "${INSTALL_DIR}/axmcpp"
chmod +x "${INSTALL_DIR}/axmcpp"
echo "Installed axmcpp to ${INSTALL_DIR}/axmcpp"
echo "Ensure ${INSTALL_DIR} is on your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")."
