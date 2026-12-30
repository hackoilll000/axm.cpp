# AXM.cpp

Standalone, Apache-2.0 local LLM inference engine written in **AXM-LANG** (`axmc 0.3.0-beta`) with a minimal C11 OS/libm FFI shim.

## Phase 1 Capabilities

- **Zero-Copy GGUF v2/v3 Loader (`src/gguf.axm`)**: Strict 24-byte header validation, all 13 metadata value types, tensor offset alignment, and read-only `mmap` weight streaming.
- **Embedded Tokenizer (`src/tokenizer.axm`)**: BPE (`gpt2` / Llama-3 / Qwen) with priority merge rules + SentencePiece/Unigram (`llama` / Gemma / Mistral) with exact DP Viterbi segmentation, `<0xNN>` byte fallback, special tokens, and split-safe streaming UTF-8 decode.
- **Byte-Exact Quantization Kernels (`src/quant.axm`)**: `F32`, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, and `Q6_K` exact GGML layouts, pure-AXM IEEE-754 `fp16 <-> f32`, fused `vec_dot`, native `dot_i4_q4_0` / `dot_i8` helpers, and OpenMP `par for` multi-core GEMV.
- **Multi-Architecture Transformer (`src/tensor.axm`, `src/model.axm`)**: Pre-allocated deterministic arena allocator, zero per-token `malloc`/`free` during decode, auto-dispatch for `llama`, `qwen2`, `qwen3` (QKV bias + QK-Norm), and `gemma`/`gemma2`/`gemma3` (`sqrt(dim)` embedding scaling, `+1.0` RMSNorm offset, GeGLU, softcapping, post-norms, tied embeddings), plus contiguous F32/F16 KV cache.
- **Deterministic Sampler & CLI (`src/sampler.axm`, `src/main.axm`)**: Greedy, Temperature, Top-K, Top-P, Min-P, Repetition Penalty, SplitMix64 `--seed`, streaming `run`, interactive multi-turn `chat`, and `info`.

## Phase 2 Capabilities

- **16-Token Paged KV-Cache (`src/kv_paged.axm`)**: Fixed `BLOCK_SIZE = 16` physical page pool sized from `--max-ram-mb` (or `--max-blocks`), O(1) free-list allocator, per-sequence `block_table`, `ref_count` sharing, and Copy-on-Write (CoW).
- **Automatic Prefix Caching (`src/prefix_cache.axm`)**: Chained 64-bit `XXH64` content hashes across completed 16-token blocks with exact 16-token collision verification, LRU eviction of `ref_count == 0` pages only, and hit/miss/reuse stats.
- **Quantized KV-Cache (`--kv-type f16|q8_0|fp8`)**: Selectable `f16` (2 B/elem), `q8_0` (per-32 `f16` scale + 32×`i8`), and `fp8` E4M3 (1 B/elem + per-head `f16` scale) with quantize-on-write and fused dequantize-on-read.
- **Tiled FlashAttention (`src/flash_attn.axm`)**: `Bc = 16` tiling directly over physical KV pages with online running-max softmax, GQA, softcapping, and sliding-window masking.
- **Continuous Batching Scheduler (`src/scheduler.axm`, `src/main.axm`)**: `axmcpp batch` serving up to 32 concurrent agents with single shared-prefix prefill, batched quantized matmuls, and dynamic slot release.

## Build & Verify

```bash
bash scripts/build.sh
bash tests/run_tests.sh
bash tests/test_phase2.sh
```

## License

Apache-2.0 — see `LICENSE`.
