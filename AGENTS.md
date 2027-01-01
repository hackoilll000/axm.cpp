# AGENTS.md — AXM.cpp Repository Guide

Standalone, Apache-2.0 local LLM inference engine written in **AXM-LANG (`axmc 0.5.1-beta`)** with minimal ISO C11 OS/SIMD/libm/socket/WebGPU shims.

## Repository Map

- `src/*.axm` — Core engine in Pure AXM-LANG (`9,026` lines):
  - `main.axm` — CLI entry (`info`, `run`, `chat`, `batch`, `serve`, `bench`, `test-tok`, `test-gpt2-bpe`, `test-dequant`, `test-flash`, `test-kv-pool`, `test-kv-q4`)
  - `gguf.axm` — Zero-copy `mmap` GGUF v2/v3 parser, MoE metadata & tensor index
  - `tokenizer.axm` — GPT-2 byte-level BPE & SentencePiece/Unigram tokenizer + streaming UTF-8 decode + auto chat templates
  - `quant.axm` — 13 GGML quant types (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) dequant + fused `vec_dot` + batched `matmat_quant_batch`
  - `tensor.axm`, `model.axm`, `sampler.axm` — Arena allocator, multi-arch transformer (Llama 2/3.x/SmolLM2, Qwen 2.5/3, Gemma 2/3/4, Phi-3, StarCoder2, OLMo2, Falcon, MoE `qwen2moe`/`qwen3moe`/`qwen4moe`), `--low-ram` layer streaming, deterministic sampler
  - `kv_paged.axm`, `prefix_cache.axm`, `flash_attn.axm`, `scheduler.axm` — 16-token Paged KV (`f16`/`q8_0`/`fp8`/`q4_0`), chained `XXH64` RAM + `0600` SSD `.kvb` prefix cache + CoW + LRU, tiled FlashAttention with attention-sink sliding window (`--kv-window`/`--kv-sink`), continuous batching (up to 64 agents)
  - `speculative.axm`, `grammar.axm`, `server.axm`, `gpu_wgpu.axm`, `ffi.axm` — Speculative decoding, RFC 8259 JSON masker, OpenAI + Anthropic HTTP/SSE server, dynamic WebGPU wrapper, FFI declarations
- `ffi/` — Minimal isolated C11 shims (`axm_ffi.{c,h}`, `wgpu_bridge.c`, `axmcpp_capi.c`; `3,855` lines incl. `include/axmcpp.h`)
- `include/axmcpp.h` — Public stable C-ABI header (`axmcpp_load`, `axmcpp_generate`, `axmcpp_free`, `axmcpp_last_error`)
- `shaders/*.wgsl` — 5 WGSL compute shaders (`gemv_q4_0`, `gemv_q4_k`, `rmsnorm_rope`, `flash_attn`, `swiglu`)
- `scripts/` — `build.sh` (portable native CLI + `axmc 0.5.1-beta` auto-fetch), `build_all.sh` (CLI + `libaxmcpp.{so,a}` + `axmc` cross-target probes)
- `tests/` — `gen_tiny_gguf.py` (incl. `tiny_moe.gguf`), `run_tests.sh`, `test_phase2.sh`, `test_phase3.sh`, `test_v040_real.sh`, `test_v050.sh`
- `docs/` — Architecture, CLI, API, and Building references
- `assets/` — Dark-mode SVGs (`axmcpp-banner.svg`, `architecture.svg`)

## Essential Commands

```bash
bash scripts/build.sh          # Build stripped build/axmcpp (must stay <= 512 KB, zero libgomp)
bash scripts/build_all.sh      # Build CLI + libaxmcpp.{so,a} + axmc cross-target probes
bash tests/run_tests.sh        # Phase 1 + MoE + test-kv-q4 (regenerates tests/tiny_refs.json if missing)
bash tests/test_phase2.sh      # Phase 2 verification (FlashAttention, CoW/LRU, prefix parity, Q8_0/FP8 KV)
bash tests/test_phase3.sh      # Phase 3 verification (speculative, JSON, OpenAI server, WGSL/GPU fallback, C-ABI)
bash tests/test_v040_real.sh   # v0.4.0 verification (GPT-2 BPE, 6 quants, real HF Q4_K_M, Anthropic SSE, SSD .kvb, 64 agents)
bash tests/test_v050.sh        # v0.5.1/v0.6.0 verification (<=512 KB, zero libgomp, 12-quant test-dequant, KV leak, HTTP 400, 50-iter sleep/wake)
```

## Non-Negotiable Engineering Rules

1. **Binary size cap:** Stripped `build/axmcpp` must stay `<= 512 KB` (`524,288 B`; currently `449,560 B / 440 KB`) with zero `libgomp` dependencies.
2. **AXM-LANG first:** Write inference logic in Pure AXM-LANG (`src/*.axm`). Isolate OS/SIMD/libm/socket/`dlopen` glue strictly in `ffi/`.
3. **Zero fake syntax / zero `axmc` quirks:** Do not use `pub const` or inline `if` expressions in AXM-LANG (C11 backend emits getters only). Bind struct `str` fields to local `let` variables before `io.print` interpolation. Never return a stack-promoted constant-length `alloc_*(N)` buffer inside a struct — use a runtime length variable.
4. **Clean stdout/stderr:** Token output goes to `stdout`; diagnostics such as `SPEC_STATS:` must go to `stderr` (`sys_eprintln`).
5. **No fabricated benchmarks:** Never invent or publish synthetic tok/s claims. Report only live-verified `axmcpp bench` measurements and binary-size measurements.
6. **Zero link-time GPU dependencies:** `ffi/wgpu_bridge.c` must load `libwgpu_native` dynamically via `dlopen`/`LoadLibraryA` and gracefully fall back to CPU SIMD when unavailable.
7. **Git hygiene:** Never commit `build/`, `*.so`, `*.o`, `*.a`, `*.dylib`, `*.exe`, `*.dll`, `tests/*.gguf`, or `tests/tiny_refs.json`.
8. **100% standalone:** Never couple `AXM.cpp` to external video, 3D, or unrelated applications.
