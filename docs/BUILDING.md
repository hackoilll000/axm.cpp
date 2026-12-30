# Building AXM.cpp

## Prerequisites

- **AXM-LANG compiler (`axmc 0.3.0-beta`)** from [hackoilll000/AXM-LANG](https://github.com/hackoilll000/AXM-LANG)
- **C11 compiler** (`gcc` or `clang`) with OpenMP (`-fopenmp`), `libm` (`-lm`), and `libdl` (`-ldl` on POSIX)
- **Python 3** (used only by `tests/gen_tiny_gguf.py` and verification scripts; zero runtime dependency)

## Linux x86_64 (Native Verified)

```bash
git clone --depth 1 https://github.com/hackoilll000/AXM-LANG.git /tmp/AXM-LANG
bash scripts/build.sh
```

Produces stripped `build/axmcpp` (`277,336 B / 271 KB` on Linux x86_64).

To also build the C-ABI shared/static libraries (`build/libaxmcpp.so`, `build/libaxmcpp.a`) and run `axmc` cross-target emit probes:

```bash
bash scripts/build_all.sh
```

## Cross-Platform Linking Notes

`scripts/build_all.sh` verifies `axmc 0.3.0-beta` cross-target emission (`android-arm64`, `win-x64`, `macos-arm64`) and outputs a portable C11 engine amalgamation (`build/axmcpp_engine.c`). To link the full engine (including the C11 FFI shim) for non-host platforms, use the platform SDK toolchain:

### Android ARM64 (`.so`)
1. Install Android NDK r26+ (`aarch64-linux-android24-clang`).
2. Compile `build/axmcpp_engine_lib.c`, `ffi/axm_ffi.c`, `ffi/wgpu_bridge.c`, and `ffi/axmcpp_capi.c` with `-O3 -fPIC -shared -llog -ldl -lm -o libaxmcpp.so`.

### Windows x86_64 (`.exe` / `.dll`)
1. Use MSYS2/MinGW-w64 (`x86_64-w64-mingw32-gcc`) or MSVC.
2. Replace POSIX `mmap` / TCP socket wrappers in `ffi/axm_ffi.c` with `CreateFileMapping`/`MapViewOfFile` and Winsock2 (`ws2_32.lib`); `ffi/wgpu_bridge.c` already uses `LoadLibraryA`.

### macOS ARM64 (`.dylib` / CLI)
1. Install Xcode Command Line Tools (`clang -arch arm64`).
2. Run `bash scripts/build.sh` or link `build/axmcpp_engine_lib.c` + `ffi/*.c` with `-shared -lm -ldl -o libaxmcpp.dylib`.

## Optional WebGPU (`libwgpu_native`) Setup

**AXM.cpp** has **zero link-time dependency** on GPU drivers or libraries. At runtime, `--gpu-layers <N|all>` dynamically probes:
- Linux / Android: `libwgpu_native.so`, `libwgpu_native.so.0`
- macOS: `libwgpu_native.dylib`
- Windows: `wgpu_native.dll`, `libwgpu_native.dll`

Place a compatible `wgpu-native` shared library on your loader path (`LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, or `PATH`). When absent, `axmcpp` logs a clear notice and automatically runs on multi-core CPU SIMD with no crash.
