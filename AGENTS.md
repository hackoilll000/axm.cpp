# AGENTS.md — AXM.cpp Repository Guide

Standalone, Apache-2.0 local LLM inference engine written in **AXM-LANG (`axmc 0.3.0-beta`)** with minimal C11 OS/libm/socket/WebGPU shims.

## Repository Map

- `src/*.axm` — Core engine in Pure AXM-LANG (`7,299` lines):
  - `main.axm` — CLI entry (`info`, `run`, `chat`, `batch`, `serve`, `test-tok`, `test-dequant`, `test-flash`, `test-kv-pool`)
  - `gguf.axm` — Zero-copy `mmap` GGUF v2/v3 parser & metadata/tensor index
  - `tokenizer.axm` — BPE & SentencePiece/Unigram tokenizer + streaming UTF-8 decode
  - `quant.axm` — `F32`, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K` dequant + fused `vec_dot` + batched `matmat_quant_batch`
  - `tensor.axm`, `model.axm`, `sampler.axm` — Arena allocator, multi-arch transformer (Llama 2/3.x, Qwen 2.5/3, Gemma 2/3/4), deterministic sampler
  - `kv_paged.axm`, `prefix_cache.axm`, `flash_attn.axm`, `scheduler.axm` — 16-token Paged KV (`f16`/`q8_0`/`fp8`), chained `XXH64` prefix cache + CoW + LRU, tiled FlashAttention, continuous batching (up to 32 agents)
  - `speculative.axm`, `grammar.axm`, `server.axm`, `gpu_wgpu.axm`, `ffi.axm` — Speculative decoding, RFC 8259 JSON masker, OpenAI HTTP/SSE server, dynamic WebGPU wrapper, FFI declarations
- `ffi/` — Minimal isolated C11 shims (`axm_ffi.{c,h}`, `wgpu_bridge.c`, `axmcpp_capi.c`)
- `include/axmcpp.h` — Public stable C-ABI header (`axmcpp_load`, `axmcpp_generate`, `axmcpp_free`, `axmcpp_last_error`)
- `shaders/*.wgsl` — 5 WGSL compute shaders (`gemv_q4_0`, `gemv_q4_k`, `rmsnorm_rope`, `flash_attn`, `swiglu`)
- `scripts/` — `build.sh` (native CLI), `build_all.sh` (CLI + `libaxmcpp.{so,a}` + `axmc` cross-target probes)
- `tests/` — `gen_tiny_gguf.py`, `run_tests.sh` (Phase 1), `test_phase2.sh`, `test_phase3.sh`
- `docs/` — Architecture, CLI, API, and Building references
- `assets/` — Dark-mode SVGs (`axmcpp-banner.svg`, `architecture.svg`)

## Essential Commands

```bash
bash scripts/build.sh       # Build stripped build/axmcpp (must stay < 500 KB)
bash scripts/build_all.sh   # Build CLI + libaxmcpp.{so,a} + axmc cross-target probes
bash tests/run_tests.sh     # Phase 1 verification (regenerates tests/tiny_refs.json if missing)
bash tests/test_phase2.sh   # Phase 2 verification (FlashAttention, CoW/LRU, prefix parity, Q8_0/FP8 KV)
bash tests/test_phase3.sh   # Phase 3 verification (speculative, JSON, OpenAI server, WGSL/GPU fallback, C-ABI)
```

## Non-Negotiable Engineering Rules

1. **Binary size cap:** Stripped `build/axmcpp` must stay strictly `< 500 KB` (currently `277,336 B / 271 KB`).
2. **AXM-LANG first:** Write inference logic in Pure AXM-LANG (`src/*.axm`). Isolate OS/libm/socket/`dlopen` glue strictly in `ffi/` — never duplicate math in C.
3. **Zero fake syntax / zero `axmc` quirks:** Do not use `pub const` or inline `if` expressions in AXM-LANG (C11 backend emits getters only). Bind struct `str` fields to local `let` variables before `io.print` interpolation. Never return a stack-promoted constant-length `alloc_*(N)` buffer inside a struct — use a runtime length variable.
4. **Clean stdout/stderr:** Token output goes to `stdout`; diagnostics such as `SPEC_STATS:` must go to `stderr` (`sys_eprintln`).
5. **No fabricated benchmarks:** Never invent or publish synthetic tok/s claims. Report only live-verified correctness and binary-size measurements.
6. **Zero link-time GPU dependencies:** `ffi/wgpu_bridge.c` must load `libwgpu_native` dynamically via `dlopen`/`LoadLibraryA` and gracefully fall back to CPU SIMD when unavailable.
7. **Git hygiene:** Never commit `build/`, `*.so`, `*.o`, `*.a`, `*.dylib`, `*.exe`, `*.dll`, `tests/*.gguf`, or `tests/tiny_refs.json`.
8. **100% standalone:** Never couple `AXM.cpp` to external video, 3D, or unrelated applications.
