# AXM.cpp Architecture

**AXM.cpp** is a standalone Apache-2.0 local LLM inference engine written primarily in **Pure AXM-LANG** (`7,299` lines across `src/*.axm`), isolated from OS/platform details by a small C11 FFI layer (`774` lines across `ffi/` and `include/axmcpp.h`) and an optional WGSL compute shader suite (`453` lines across `shaders/*.wgsl`).

## Layered Design

1. **Interfaces (`src/main.axm`, `src/server.axm`, `include/axmcpp.h`)**
   - Unified CLI (`info`, `run`, `chat`, `batch`, `serve`, plus built-in self-tests).
   - Zero-dependency native TCP OpenAI-compatible HTTP/SSE server (`GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`).
   - Stable C-ABI shared/static library (`libaxmcpp.so` / `libaxmcpp.a`) forwarding directly to the compiled AXM-LANG engine with zero duplicated math.

2. **Decode & Orchestration (`src/scheduler.axm`, `src/speculative.axm`, `src/grammar.axm`)**
   - Continuous batching scheduler serving up to 32 concurrent sequences with shared-prefix prefill once and dynamic slot admission/release.
   - Exact Leviathan/Chen speculative decoding with independent target and draft Paged KV-Caches, single batched target verification pass, and clean KV rollback. Greedy (`--temp 0`) yields 100% bit-identical token IDs to target-only decoding; `SPEC_STATS:` prints to `stderr`.
   - Deterministic RFC 8259 JSON pushdown state-machine logit masker (`--json` and OpenAI `response_format: {"type":"json_object"}`).

3. **Memory & Attention (`src/kv_paged.axm`, `src/prefix_cache.axm`, `src/flash_attn.axm`)**
   - Fixed `BLOCK_SIZE = 16` physical KV page pool sized strictly from `--max-ram-mb` (or `--max-blocks`), O(1) free-list allocator, `ref_count` tracking, and Copy-on-Write isolation.
   - Automatic prefix caching using chained 64-bit `XXH64` hashes across completed 16-token blocks with full 16-token collision checking and LRU eviction of `ref_count == 0` pages only.
   - Selectable KV storage formats: `f16` (2 B/elem), `q8_0` (per-32 `f16` scale + 32×`i8`), and `fp8` E4M3 (1 B/elem + per-head `f16` scale) with quantize-on-write and fused dequantize-on-read.
   - Tiled FlashAttention (`Bc = 16`) over physical KV pages using online running-max softmax, GQA mapping, optional Gemma logit softcapping, and sliding-window masking.

4. **Model Loading, Tokenization & Kernels (`src/gguf.axm`, `src/tokenizer.axm`, `src/quant.axm`, `src/tensor.axm`, `src/model.axm`, `src/sampler.axm`)**
   - Strict GGUF v2/v3 parser validating the 24-byte header, all 13 metadata KV value types, and `general.alignment` offsets, backed by read-only `mmap` streaming.
   - Embedded BPE (`gpt2` / Llama-3 / Qwen) and SentencePiece/Unigram (DP Viterbi + `<0xNN>` byte fallback) tokenizers with split-safe streaming UTF-8 output.
   - Byte-exact GGML quantization kernels for `F32`, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, and `Q6_K`, plus multi-core OpenMP `par for` GEMV and batched `matmat_quant_batch`.
   - Multi-architecture dispatch for Llama 2/3.x, Qwen 2.5/3 (QKV bias + QK-Norm), and Gemma 2/3/4 (`sqrt(dim)` embedding scaling, `+1.0` RMSNorm offset, GeGLU, softcapping, post-norms, tied embeddings).

5. **Compute Backends (`src/gpu_wgpu.axm`, `ffi/wgpu_bridge.c`, `shaders/*.wgsl`)**
   - Default CPU SIMD/OpenMP path with zero link-time GPU dependencies.
   - Optional `--gpu-layers <N|all>` dynamically loads `libwgpu_native` via `dlopen`/`LoadLibraryA` and gracefully falls back to CPU SIMD when unavailable.
   - 5 WGSL compute shaders with `@workgroup_size(128)` and `var<workgroup>` shared-memory reductions: `gemv_q4_0.wgsl`, `gemv_q4_k.wgsl`, `rmsnorm_rope.wgsl`, `flash_attn.wgsl`, and `swiglu.wgsl`.
