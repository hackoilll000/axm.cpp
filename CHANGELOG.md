# Changelog

All notable changes to **AXM.cpp** are documented in this file. The project adheres to Semantic Versioning.

## [0.6.0] — Low-RAM Engine Upgrades, MoE Routing, Audit Benchmark Harness & Cross-Platform Release CI

### Added
- **Portable Cross-Platform Build & Release CI (`scripts/build.sh`, `install.sh`, `install.ps1`, `.github/workflows/ci.yml`, `.github/workflows/ci-release.yml`)**: Auto-detects Linux (`x86_64`/`arm64`), Android Termux (`arm64`), macOS (`arm64`, `strip -x`), and Windows (`x64`), auto-fetches SHA-256-pinned `axmc 0.5.1-beta` (`55da6dc0...`), removes `libgomp1` from CI, enforces `<= 524,288 B` + zero `libgomp`, enforces strict `SHA256SUMS.txt` verification in `install.sh`/`install.ps1`, and adds a 5-target release workflow matrix.
- **`Q4_0` KV-Cache (`ffi/axm_ffi.c`, `src/kv_paged.axm`, `src/main.axm`)**: Exact GGML `Q4_0` block quantization/dot/accumulation (`--kv-type q4_0`, `kv_type=3`) achieving `3.56x` smaller KV RAM vs `f16` at `head_dim=64`, plus `axmcpp test-kv-q4` (`dot_err=0.000e+00`, `accum_err=0.000e+00`).
- **Attention-Sink Sliding Window (`src/flash_attn.axm`, `src/model.axm`, `src/scheduler.axm`)**: `--kv-window W --kv-sink N` attends over `[0..eff_sink) U [start_pos..seq_len)` inside tiled FlashAttention.
- **Sparse Top-k Mixture-of-Experts (`src/gguf.axm`, `src/model.axm`, `src/scheduler.axm`, `tests/gen_tiny_gguf.py`)**: Parses `expert_count`/`expert_used_count`/`expert_feed_forward_length`, routes `qwen2moe`/`qwen3moe`/`qwen4moe` expert slices in Pure AXM-LANG (`moe_ffn_forward`), and adds `tests/tiny_moe.gguf` parity testing (`cosine_sim=0.99997308`).
- **Low-RAM Layer Streaming (`ffi/axm_ffi.c`, `src/model.axm`, `src/scheduler.axm`)**: `--low-ram` applies page-aligned `madvise(MADV_WILLNEED / MADV_DONTNEED)` per transformer layer; verified reducing Peak RSS on `SmolLM2-135M-Instruct-Q4_K_M.gguf` from `123.22 MB` (`f16`) to `58.17 MB` (`-52.8%`).
- **Audit-Grade Benchmark Harness (`axmcpp bench`)**: Outputs human-readable or `--json` metrics (`version`, `git_sha`, `binary_bytes`, `model_sha256_prefix`, `model_arch`, `quant_type`, `cpu`, `simd_isa`, `threads`, `kv_type`, `kv_memory_mb`, `peak_rss_mb`, `pp`/`tg` median/min/max tok/s).

### Changed
- Stripped release binary (`build/axmcpp`, Linux x86_64) is **`449,560 B` (`440 KB`)** under `-Wall -Wextra -Werror` with zero `libgomp` dependencies (`<= 512 KB` cap).
- Updated `GET /health` to report `version: "0.6.0"` and `kv_type`.

## [0.5.1] — Threadpool Lost-Wakeup Deadlock Fix & Sleep/Wake Stress Gate

### Fixed
- **Threadpool Lost-Wakeup Deadlock (`ffi/axm_ffi.c`)**: Replaced the boolean `sleeping` flag with `atomic_int sleeping_count`, upgraded `sleeping_count`/`epoch`/`stop` ordering in `axm_worker_main` and `axm_pool_dispatch` to `memory_order_seq_cst` to eliminate x86_64/ARM64 StoreLoad reordering, and passed `cur_epoch` into `axm_worker_arg_t.init_epoch` in `axm_pool_ensure` so dynamically added workers never re-execute a stale epoch.

### Added
- **50-Iteration Sleep/Wake Stress Test (`tests/test_v050.sh`)**: Exercises 50 back-to-back dispatches with inter-request sleeps exceeding `AXM_SPIN_ITERS` across both `2` and `4` threads (`0` deadlocks, `0` timeouts).
- **Version Alignment (`v0.5.1`)**: Updated CLI/server `/health`, `axm.toml`, `package.json`, `README.md`, and preview UI; stripped binary remains `404,504 B` (`396 KB`, zero `libgomp`, zero `-Wall -Wextra -Werror` warnings).

## [0.5.0] — Production Finalization: Zero KV Leak, Strict HTTP 400, VNNI/AVX2 Int8 Turbo & Lock-Free Pool

### Fixed
- **Cross-Request KV / Prefix-Cache Leak in `serve` Mode (`ffi/axm_ffi.c`, `src/prefix_cache.axm`, `src/scheduler.axm`, `src/server.axm`)**: Fixed inverted `axm_ffi_kv_block_load` return convention (`0` hit, `-1` miss/error), scoped hash chains and `.kvb` filenames to `(model_fp, kv_type)` (`%016llx_t%u_%016llx.kvb`), zeroed KV pages on allocation/eviction/disk-miss, and reset `BatchWorkspace` on entry/exit/error in both OpenAI and Anthropic handlers.
- **Strict HTTP JSON Request Validation (`src/server.axm`)**: Added `json_validate_request()` returning HTTP `400 Bad Request` JSON error payloads for malformed JSON, missing/non-array/empty `messages`, and invalid message elements across `/v1/chat/completions`, `/v1/messages`, and `/v1/completions`.
- **Standalone Zero-Arg `axmcpp test-dequant` (`src/main.axm`, `src/gguf.axm`, `ffi/axm_ffi.c`)**: Added `axm_ffi_test_dequant_all()` testing all 12 quant types (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`) for dequant exactness and fused int8 SIMD dot-product parity; `-m <model.gguf>` now defaults to the first quantized tensor when `--tensor` is omitted.
- **Optimal Auto-Thread Detection (`ffi/axm_ffi.c`, `src/main.axm`)**: `--threads 0` now resolves via Linux cgroup v2/v1, `sched_getaffinity`, `sysconf`, macOS `sysctlbyname`, or Windows `GetActiveProcessorCount`.

### Added
- **Runtime CPUID Int8 SIMD Dispatch (`ffi/axm_ffi.c`)**: Portable AVX-512 VNNI (`_mm512_dpbusd_epi32` / `_mm256_dpbusd_epi32`), AVX2+FMA+F16C, ARM64 NEON+DotProd, and scalar fallback across all 10 integer-quantized types plus F32/F16/BF16, pre-allocated 64-byte aligned activation scratch buffers, and 4-row unrolled GEMV / 4x4 batched GEMM.
- **Persistent Lock-Free C11 Threadpool (`ffi/axm_ffi.c`, `scripts/build.sh`)**: Replaced OpenMP (`-fopenmp` / `libgomp`) with a persistent spin-wait `pthread` + `stdatomic.h` threadpool.
- **Layer Fusion & Cached RoPE (`src/model.axm`, `src/scheduler.axm`, `src/quant.axm`, `src/sampler.axm`)**: Fused Q/K/V and Gate/Up activation-quant reuse, precomputed RoPE `cos`/`sin` tables, fast SwiGLU, and direct `axm_ffi_argmax_f32` greedy sampling.
- **v0.5.0 Regression Suite (`tests/test_v050.sh`)**: Covers `< 400 KB` & zero-`libgomp` gates, standalone 12-quant `test-dequant`, Bug #1 cross-request KV isolation (`q8_0` & `fp8`) + restart reload, Bug #2 HTTP `400` validation, OpenAI/Anthropic SSE, and auto-thread detection.

### Changed
- Stripped release binary (`build/axmcpp`, Linux x86_64) is `404,504 B` (`396 KB`, zero `libgomp`, zero compiler warnings under `-Wall -Wextra -Werror -DNDEBUG`).
- Updated `GET /health` to report `version: "0.5.0"` and detected `threads`.

## [0.4.0] — Real-World HF Compatibility, SIMD Turbo, Anthropic API & SSD Prefix Cache

### Added
- **GPT-2 Byte-Level BPE & Auto Chat Templates (`src/tokenizer.axm`, `src/gguf.axm`, `src/main.axm`)**: Exact 256-entry bijective `bytes_to_unicode` / `unicode_to_bytes` tables (`0x20 <-> U+0120 'Ġ'`, `0x0A <-> U+010A 'Ċ'`), atomic special token scanning, auto-detected `ChatML` / `Llama-3` / `Gemma` templates, `tokenizer.ggml.add_bos_token` parsing, `--chat` flag on `axmcpp run`, and standalone `axmcpp test-gpt2-bpe` self-test.
- **6 New GGML Quantization Types (`ffi/axm_ffi.c`, `src/quant.axm`, `src/tensor.axm`, `src/scheduler.axm`)**: Exact layouts, `dequant_row`, `vec_dot`, and `BF16` norm/bias handling for `Q5_0 (6)`, `Q5_1 (7)`, `Q2_K (10)`, `Q3_K (11)`, `Q5_K (13)`, and `BF16 (30)` — bringing total supported GGML types to 13 (`0` UNKNOWN tensors on unmodified `SmolLM2-135M-Instruct-Q4_K_M.gguf`).
- **Vectorized AVX-512F/AVX2/F16C/FMA & ARM NEON SIMD Kernels (`ffi/axm_ffi.c`)**: Quantize-once `Q8_0` / `Q8_K` integer dot kernels with stack buffers (`cols <= 32768`, zero malloc), OpenMP row parallelism, and 4-way weight-amortized batched GEMM (`axm_ffi_matmat_quant_batch`).
- **Anthropic Messages API (`src/server.axm`)**: `POST /v1/messages` supporting string or array-of-text-block `system` and `messages[].content`, non-streaming JSON, full 6-event SSE streaming (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`), and CORS headers (`x-api-key`, `anthropic-version`).
- **Persistent SSD Prefix KV-Cache (`src/prefix_cache.axm`, `ffi/axm_ffi.c`, `src/kv_paged.axm`, `src/main.axm`)**: `--kv-cache-dir <dir>` stores completed 16-token KV pages atomically as mode-`0600` `.kvb` files with magic `AXMKVB01`, model fingerprint, geometry checks, and 16-token equality verification; reloads cached prefixes across server restarts.
- **64-Agent Continuous Batching (`src/scheduler.axm`)**: Raised concurrent scheduler slot cap from `32` to `64` (`--agents 64`).
- **v0.4.0 Verification Suite (`tests/test_v040_real.sh`)**: Verifies GPT-2 BPE round-trip, all 6 new quant types vs Python reference, unmodified HF `SmolLM2-135M-Instruct-Q4_K_M.gguf` chat output, Anthropic JSON+SSE, `0600` SSD `.kvb` restart reload, and 64-agent zero-leak batching.

### Changed
- Expanded `rope_neox` detection to include `phi3`, `starcoder2`, `qwen2moe`, `olmo2`, and `falcon` while preserving interleaved RoPE for Llama/SmolLM2.
- Upgraded `GET /health` to expose `version: "0.4.0"`, `chat_template_family`, `simd_caps`, `kv_cache_dir_enabled`, `disk_prefix_hits`, and `disk_prefix_saves`.
- Stripped release binary (`build/axmcpp`, Linux x86_64) is `359,352 B` (`351 KB`) with zero C compiler warnings (`-Wall -Wextra -Werror`).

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
