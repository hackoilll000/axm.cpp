# AXM.cpp

Standalone, Apache-2.0 local LLM inference engine written in **AXM-LANG** (`axmc 0.3.0-beta`) with a minimal C11 OS/libm/socket shim, dynamic WebGPU bridge, and stable C-ABI library.

## Architecture & Capabilities

- **Phase 1 — Core Engine**
  - **Zero-Copy GGUF v2/v3 Loader (`src/gguf.axm`)**: 24-byte header validation, all 13 metadata types, tensor alignment, and read-only `mmap` streaming.
  - **Embedded Tokenizer (`src/tokenizer.axm`)**: BPE (`gpt2` / Llama-3 / Qwen) + SentencePiece/Unigram (DP Viterbi, `<0xNN>` byte fallback), split-safe streaming UTF-8 decode.
  - **Quantization Kernels (`src/quant.axm`)**: Byte-exact `F32`, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, and `Q6_K` with fused `vec_dot` and multi-core OpenMP `par for`.
  - **Multi-Arch Transformer & Sampler (`src/tensor.axm`, `src/model.axm`, `src/sampler.axm`)**: `llama`, `qwen2`/`qwen3`, and `gemma`/`gemma2`/`gemma3` with pre-allocated arena, zero per-token `malloc`/`free`, greedy/temperature/top-k/top-p/min-p/repetition-penalty, and deterministic `--seed`.
- **Phase 2 — Multi-Agent Memory & Attention**
  - **16-Token Paged KV-Cache (`src/kv_paged.axm`)**: O(1) free-list, `block_table`, `ref_count`, Copy-on-Write, and strict `--max-ram-mb` / `--max-blocks` budgeting.
  - **Automatic Prefix Caching (`src/prefix_cache.axm`)**: Chained 64-bit `XXH64` content hashing with full 16-token collision check, LRU eviction (`ref_count == 0` only), and hit/miss/reuse stats.
  - **Quantized KV-Cache (`--kv-type f16|q8_0|fp8`)**: `f16` (2 B/elem), `q8_0` (per-32 `f16` scale + 32×`i8`), and `fp8` E4M3 (1 B/elem + per-head `f16` scale) with quantize-on-write and fused dequantize-on-read.
  - **Tiled FlashAttention (`src/flash_attn.axm`)**: `Bc = 16` tiling over physical pages with online running-max softmax, GQA, softcapping, and sliding-window masking.
  - **Continuous Batching Scheduler (`src/scheduler.axm`)**: Up to 32 concurrent agents with single shared-prefix prefill, batched quantized matmuls, and dynamic slot release.
- **Phase 3 — Production & All-Device Layer**
  - **Speculative Decoding (`src/speculative.axm`)**: `--draft-model` and `--draft-k` with independent target/draft Paged KV-Caches, single batched target verification pass, exact Leviathan/Chen rejection sampling, and clean KV rollback. Greedy (`--temp 0`) is 100% bit-identical to target-only decoding.
  - **Structured JSON Grammar (`src/grammar.axm`)**: Deterministic RFC 8259 pushdown state-machine logit masker (`--json` and OpenAI `response_format: {"type": "json_object"}`).
  - **OpenAI-Compatible HTTP/SSE Server (`src/server.axm`)**: Zero-dependency native TCP server exposing `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions` (`stream: true|false`, `temperature`, `top_p`, `max_tokens`, `seed`, `response_format`) backed by Phase 2 Paged KV & Prefix Caching.
  - **Unified WebGPU Backend (`src/gpu_wgpu.axm`, `ffi/wgpu_bridge.c`, `shaders/*.wgsl`)**: Optional `--gpu-layers <N|all>` via runtime `dlopen`/`LoadLibraryA` loading of `libwgpu_native` (zero link-time GPU dependency), 5 WGSL shaders (`gemv_q4_0`, `gemv_q4_k`, `rmsnorm_rope`, `flash_attn`, `swiglu`) using 128-thread workgroups and shared-memory reductions, with automatic fallback to multi-core CPU SIMD.
  - **C-ABI Library (`include/axmcpp.h`, `ffi/axmcpp_capi.c`)**: Stable embedding API exporting `axmcpp_load`, `axmcpp_generate`, `axmcpp_free`, and `axmcpp_last_error`.

## CLI Usage

```bash
axmcpp info  -m model.gguf
axmcpp run   -m model.gguf -p "Hello" [--max-tokens N] [--temp F] [--seed N] \
             [--kv-type f16|q8_0|fp8] [--draft-model draft.gguf --draft-k 4] [--json] [--gpu-layers all]
axmcpp chat  -m model.gguf [--max-tokens N] [--temp F] [--seed N]
axmcpp batch -m model.gguf --system "<shared prefix>" --prompts-file prompts.txt --agents 16 [--kv-type f16|q8_0|fp8]
axmcpp serve -m model.gguf [--host 127.0.0.1] [--port 8080] [--agents 16] [--kv-type f16|q8_0|fp8] [--draft-model draft.gguf]
```

## C-ABI Embedding

```c
#include "axmcpp.h"

axmcpp_params_t params = { .max_tokens = 64, .temperature = 0.0f, .seed = 42 };
axmcpp_ctx_t *ctx = axmcpp_load("model.gguf", &params);
axmcpp_generate(ctx, "Hello world", my_token_callback, user_data);
axmcpp_free(ctx);
```

## Build & Verify

```bash
bash scripts/build.sh       # Native release CLI (build/axmcpp)
bash scripts/build_all.sh   # Native CLI + libaxmcpp.{so,a} + axmc cross-target emits
bash tests/run_tests.sh     # Phase 1 verification
bash tests/test_phase2.sh   # Phase 2 verification
bash tests/test_phase3.sh   # Phase 3 verification
```

## Verified Build Sizes

| Artifact | Size | Notes |
| --- | --- | --- |
| `build/axmcpp` (Linux x86_64, stripped) | `277,336 bytes` (271 KB) | Full Phase 1–3 CPU engine, zero GPU link deps |
| `build/libaxmcpp.so` (Linux x86_64) | `129,168 bytes` (127 KB) | Shared C-ABI library |
| `build/dist/libaxmcpp-android-arm64.so` | `8,888 bytes` | `axmc --target=android-arm64 --emit=so` probe (full engine link requires Android NDK) |
| `build/dist/axmcpp-win-x86_64.exe` | `2,048 bytes` | `axmc --target=win-x64 --emit=exe` probe (full engine link requires MinGW/MSVC) |
| `build/dist/libaxmcpp-macos-arm64.dylib` | `8,216 bytes` | `axmc --target=macos-arm64 --emit=dylib` probe (full engine link requires macOS SDK) |

## Benchmarks

*Pending external verified benchmarks (no synthetic timings included).*

## License

Apache-2.0 — see `LICENSE`.
