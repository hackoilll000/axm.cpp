#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

AXM_VERSION="0.6.0"
AXMC_PINNED_SHA256_LINUX_X86_64="55da6dc0b8faf80f45539b819414ff9761c8996872c4f09edafe25ec8c7a354d"
AXMC_RAW_BASE="https://raw.githubusercontent.com/hackoilll000/AXM-LANG/main/release"

# Detect OS and CPU architecture
RAW_OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
RAW_ARCH="$(uname -m)"
PLATFORM="linux"
if [[ -n "${ANDROID_ROOT:-}" || -n "${TERMUX_VERSION:-}" || "$RAW_OS" == *"android"* ]]; then
  PLATFORM="android"
elif [[ "$RAW_OS" == "darwin" ]]; then
  PLATFORM="macos"
elif [[ "$RAW_OS" == mingw* || "$RAW_OS" == msys* || "$RAW_OS" == cygwin* ]]; then
  PLATFORM="windows"
fi

case "$RAW_ARCH" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  arm64|aarch64) ARCH_TAG="arm64" ;;
  *) ARCH_TAG="$RAW_ARCH" ;;
esac

# Auto-detect C11 compiler
if [[ -n "${CC:-}" ]]; then
  CC_BIN="$CC"
elif command -v gcc >/dev/null 2>&1; then
  CC_BIN="gcc"
elif command -v clang >/dev/null 2>&1; then
  CC_BIN="clang"
elif command -v cc >/dev/null 2>&1; then
  CC_BIN="cc"
else
  echo "error: no C11 compiler found (install gcc or clang, or set CC=...)" >&2
  exit 1
fi

# Platform-specific link, compile, and strip flags (zero libgomp!)
LINK_FLAGS=()
EXTRA_CFLAGS=()
case "$PLATFORM" in
  linux)
    EXTRA_CFLAGS+=(-pthread)
    LINK_FLAGS+=(--link=-lpthread --link=-lm --link=-ldl)
    STRIP_CMD=(strip --strip-all)
    ;;
  android)
    EXTRA_CFLAGS+=(-pthread)
    LINK_FLAGS+=(--link=-lm --link=-ldl)
    STRIP_CMD=(strip --strip-all)
    ;;
  macos)
    EXTRA_CFLAGS+=(-pthread)
    LINK_FLAGS+=(--link=-pthread --link=-lm)
    STRIP_CMD=(strip -x)
    ;;
  windows)
    EXTRA_CFLAGS+=(-pthread)
    LINK_FLAGS+=(--link=-lpthread --link=-lm --link=-lws2_32)
    STRIP_CMD=(strip --strip-all)
    ;;
esac

# Detect git SHA (honest fallback if building from tarball without .git)
GIT_SHA="unknown"
if command -v git >/dev/null 2>&1 && [[ -d .git ]]; then
  GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

sha256_of() {
  local f="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print $1}'
  else
    echo ""
  fi
}

fetch_axmc() {
  local cache_dir="$ROOT_DIR/.cache/axmc"
  mkdir -p "$cache_dir"
  local dst="$cache_dir/axmc"

  if [[ "$PLATFORM" == "linux" && "$ARCH_TAG" == "x86_64" ]]; then
    echo "Fetching AXM-LANG compiler (axmc 0.5.1-beta) into .cache/axmc..." >&2
    if command -v curl >/dev/null 2>&1; then
      if curl -fsSL "${AXMC_RAW_BASE}/axmc" -o "${dst}.tmp" 2>/dev/null; then
        local got
        got="$(sha256_of "${dst}.tmp")"
        local expected="$AXMC_PINNED_SHA256_LINUX_X86_64"
        if curl -fsSL "${AXMC_RAW_BASE}/SHA256SUMS.txt" -o "$cache_dir/SHA256SUMS.txt" 2>/dev/null; then
          local sum_line
          sum_line="$(grep -E ' (release/)?axmc$' "$cache_dir/SHA256SUMS.txt" | awk '{print $1}' | head -n1 || true)"
          if [[ -n "$sum_line" ]]; then
            expected="$sum_line"
          fi
        fi
        if [[ -n "$got" && "$got" != "$expected" ]]; then
          rm -f "${dst}.tmp"
          echo "error: downloaded axmc SHA-256 mismatch (expected $expected, got $got)" >&2
          exit 1
        fi
        mv -f "${dst}.tmp" "$dst"
        chmod +x "$dst"
        echo "Verified axmc SHA-256: ${got:-skipped (no sha256sum)}" >&2
        echo "$dst"
        return 0
      fi
      rm -f "${dst}.tmp"
    fi
    if command -v git >/dev/null 2>&1; then
      local tmp_repo="$cache_dir/AXM-LANG"
      rm -rf "$tmp_repo"
      if git clone --depth 1 https://github.com/hackoilll000/AXM-LANG.git "$tmp_repo" >/dev/null 2>&1 && [[ -f "$tmp_repo/release/axmc" ]]; then
        chmod +x "$tmp_repo/release/axmc"
        local got
        got="$(sha256_of "$tmp_repo/release/axmc")"
        if [[ -n "$got" && -f "$tmp_repo/release/SHA256SUMS.txt" ]]; then
          local expected
          expected="$(grep -E ' (release/)?axmc$' "$tmp_repo/release/SHA256SUMS.txt" | awk '{print $1}' | head -n1 || true)"
          if [[ -n "$expected" && "$got" != "$expected" ]]; then
            echo "error: cloned axmc SHA-256 mismatch (expected $expected, got $got)" >&2
            exit 1
          fi
        fi
        cp -f "$tmp_repo/release/axmc" "$dst"
        chmod +x "$dst"
        rm -rf "$tmp_repo"
        echo "$dst"
        return 0
      fi
    fi
  fi

  echo "error: axmc compiler not found for ${PLATFORM}-${ARCH_TAG}. Install AXM-LANG and run: AXMC=/path/to/axmc bash scripts/build.sh" >&2
  exit 1
}

# Locate axmc compiler
if [[ -n "${AXMC:-}" ]]; then
  AXMC_BIN="$AXMC"
elif command -v axmc >/dev/null 2>&1; then
  AXMC_BIN="$(command -v axmc)"
elif [[ -x "$ROOT_DIR/.cache/axmc/axmc" ]]; then
  AXMC_BIN="$ROOT_DIR/.cache/axmc/axmc"
elif [[ -x /tmp/AXM-LANG/release/axmc ]]; then
  AXMC_BIN="/tmp/AXM-LANG/release/axmc"
else
  AXMC_BIN="$(fetch_axmc)"
fi

if [[ ! -x "$AXMC_BIN" && -f "$AXMC_BIN" ]]; then
  chmod +x "$AXMC_BIN" 2>/dev/null || true
fi

OUT_BIN="build/axmcpp"
if [[ "$PLATFORM" == "windows" ]]; then
  OUT_BIN="build/axmcpp.exe"
fi

mkdir -p build

# Use -flto only when gcc/clang supports it cleanly without wrapper mismatches
LTO_FLAG="-flto"
if [[ "$PLATFORM" == "macos" ]]; then
  LTO_FLAG=""
fi

echo "[1/3] Compiling minimal ISO C11 FFI shim with $CC_BIN (${PLATFORM}-${ARCH_TAG})..."
"$CC_BIN" -std=c11 -O3 $LTO_FLAG -fno-asynchronous-unwind-tables -fno-unwind-tables \
  "${EXTRA_CFLAGS[@]}" -Wall -Wextra -Werror -DNDEBUG \
  -DAXM_VERSION="\"${AXM_VERSION}\"" \
  -DAXM_GIT_SHA="\"${GIT_SHA}\"" \
  -c ffi/axm_ffi.c -o build/axm_ffi.o
"$CC_BIN" -std=c11 -O3 $LTO_FLAG -fno-asynchronous-unwind-tables -fno-unwind-tables \
  -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/wgpu_bridge.c -o build/wgpu_bridge.o

echo "[2/3] Compiling AXM.cpp v${AXM_VERSION} (src/main.axm) with $("$AXMC_BIN" version)..."
"$AXMC_BIN" build src/main.axm \
  --target=c11 \
  --release \
  --link=build/axm_ffi.o \
  --link=build/wgpu_bridge.o \
  "${LINK_FLAGS[@]}" \
  --toml=axm.toml \
  --out="$OUT_BIN"

echo "[3/3] Stripping release binary..."
"${STRIP_CMD[@]}" "$OUT_BIN" 2>/dev/null || strip "$OUT_BIN" 2>/dev/null || true

SIZE_BYTES=$(wc -c < "$OUT_BIN")
SIZE_KB=$(( (SIZE_BYTES + 1023) / 1024 ))
echo "Built: ${OUT_BIN} (${SIZE_BYTES} bytes / ${SIZE_KB} KB stripped)"
