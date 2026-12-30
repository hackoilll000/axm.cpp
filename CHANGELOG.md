# Changelog

All notable changes to **AXM.cpp** are documented in this file. The project adheres to Semantic Versioning.

## [0.3.0] — Phase 3: Production & All-Device Layer

### Added
- **Speculative Decoding (`src/speculative.axm`)**: `--draft-model` and `--draft-k` (default `4`) with independent target/draft Paged KV-Caches, single batched target verification pass, exact Leviathan/Chen rejection sampling, clean KV rollback, and 100% bit-identical greedy (`--temp 0`) token-ID parity.
- **Structured JSON Constraints (`src/grammar.axm`)**: Deterministic RFC 8259 pushdown state-machine logit masker enabled via `--json` and OpenAI `response_format: {"type": "json_object"}`.
- **OpenAI-Compatible HTTP/SSE Server (`src/server.axm`)**: Zero-dependency native TCP server (`axmcpp serve`) implementing `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions` (`stream: true|false`) backed by Phase 2 Paged KV & Prefix Caching.
- **Unified WebGPU Backend (`src/gpu_wgpu.axm`, `ffi/wgpu_bridge.c`, `shaders/*.wgsl`)**: Optional `--gpu-layers <N|all>` via dynamic `dlopen`/`LoadLibraryA` loading of `libwgpu_native` with 5 WGSL shaders (`gemv_q4_0`, `gemv_q4_k`, `rmsnorm_rope`, `flash_attn`, `swiglu`) and automatic CPU SIMD fallback.
- **Production C-ABI & Build Scripts (`include/axmcpp.h`, `ffi/axmcpp_capi.c`, `scripts/build_all.sh`)**: Exports `axmcpp_load`, `axmcpp_generate`, `axmcpp_free`, and `axmcpp_last_error`, emitting `libaxmcpp.{so,a}` and `axmc` cross-target probes for Android ARM64, Windows x86_64, and macOS ARM64.
- **Repository Polish**: One-line installers (`install.sh`, `install.ps1`), dark-mode SVGs (`assets/`), complete `docs/`, agent guides (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `llms.txt`, `.agents/skills/axmcpp/SKILL.md`), governance files, and GitHub Actions CI/CD workflows.

### Changed
- `SPEC_STATS:` diagnostic output now writes to `stderr` so piped `stdout` token streams stay clean.
- Removed unused web template files and excluded generated `build/` and `tests/tiny_refs.json` blobs from git tracking (`tests/run_tests.sh` regenerates fixtures on demand).

## [0.2.0] — Phase 2: Multi-Agent Memory & Attention

### Added
- **16-Token Paged KV-Cache (`src/kv_paged.axm`)**: O(1) free-list allocator, `block_table`, `ref_count`, Copy-on-Write, and strict `--max-ram-mb` / `--max-blocks` budgeting.
- **Automatic Prefix Caching (`src/prefix_cache.axm`)**: Chained 64-bit `XXH64` content hashing with full 16-token collision verification, LRU eviction (`ref_count == 0` only), and hit/miss/reuse stats.
- **Quantized KV-Cache (`--kv-type f16|q8_0|fp8`)**: Selectable `f16`, `q8_0`, and `fp8` (`E4M3`) KV storage with quantize-on-write and fused dequantize-on-read.
- **Tiled FlashAttention (`src/flash_attn.axm`)**: `Bc = 16` tiling directly over physical KV pages with online running-max softmax, GQA, softcapping, and sliding-window masking.
- **Continuous Batching Scheduler (`src/scheduler.axm`)**: `axmcpp batch` supporting up to 32 concurrent agents with single shared-prefix prefill and dynamic slot release.

### Fixed
- Prevented `axmc` escape analysis from stack-promoting `PagedKvPool.state` by allocating with a runtime length variable.

## [0.1.0] — Phase 1: Core Working Engine

### Added
- Zero-copy `mmap` GGUF v2/v3 loader (`src/gguf.axm`).
- Embedded BPE & SentencePiece/Unigram tokenizer (`src/tokenizer.axm`) with split-safe streaming UTF-8 decode.
- Byte-exact quantization dequant + fused `vec_dot` kernels (`src/quant.axm`): `F32`, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K`.
- Pre-allocated arena & multi-architecture forward pass (`src/tensor.axm`, `src/model.axm`): Llama 2/3.x, Qwen 2.5/3, Gemma 2/3/4.
- Deterministic sampler (`src/sampler.axm`) and CLI (`info`, `run`, `chat`, `test-tok`, `test-dequant`).
