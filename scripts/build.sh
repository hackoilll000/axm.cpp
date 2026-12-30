#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Locate axmc compiler
if [[ -n "${AXMC:-}" ]]; then
  AXMC_BIN="$AXMC"
elif command -v axmc >/dev/null 2>&1; then
  AXMC_BIN="$(command -v axmc)"
elif [[ -x /tmp/AXM-LANG/release/axmc ]]; then
  AXMC_BIN="/tmp/AXM-LANG/release/axmc"
else
  echo "error: axmc compiler not found. Set AXMC=/path/to/axmc" >&2
  exit 1
fi

mkdir -p build

echo "[1/3] Compiling minimal C11 FFI shim (ffi/axm_ffi.c + ffi/wgpu_bridge.c)..."
gcc -std=c11 -O3 -flto -fno-asynchronous-unwind-tables -fno-unwind-tables -pthread -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/axm_ffi.c -o build/axm_ffi.o
gcc -std=c11 -O3 -flto -fno-asynchronous-unwind-tables -fno-unwind-tables -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/wgpu_bridge.c -o build/wgpu_bridge.o

echo "[2/3] Compiling AXM.cpp (src/main.axm) with $("$AXMC_BIN" version)..."
"$AXMC_BIN" build src/main.axm \
  --target=c11 \
  --release \
  --link=build/axm_ffi.o \
  --link=build/wgpu_bridge.o \
  --link=-lpthread \
  --link=-lm \
  --link=-ldl \
  --toml=axm.toml \
  --out=build/axmcpp

echo "[3/3] Stripping release binary..."
strip --strip-all build/axmcpp 2>/dev/null || strip build/axmcpp 2>/dev/null || true

SIZE_BYTES=$(wc -c < build/axmcpp)
SIZE_KB=$(( (SIZE_BYTES + 1023) / 1024 ))
echo "Built: build/axmcpp (${SIZE_BYTES} bytes / ${SIZE_KB} KB stripped)"
