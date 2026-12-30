# CLI Reference

## Commands

```text
axmcpp info         -m <model.gguf>
axmcpp run          -m <model.gguf> -p "<prompt>" [options]
axmcpp batch        -m <model.gguf> --system "<shared>" --prompts-file <file.txt> --agents N [options]
axmcpp serve        -m <model.gguf> [options]
axmcpp chat         -m <model.gguf> [options]
axmcpp test-tok     -m <model.gguf> -t "<text>" [--no-bos]
axmcpp test-dequant -m <model.gguf> --tensor <name> --out <path>
axmcpp test-flash
axmcpp test-kv-pool
```

## Common Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model <path>` | required | Path to GGUF v2/v3 model file |
| `-p`, `--prompt <text>` | `""` | Prompt text for `run` / fallback single prompt for `batch` |
| `-n`, `--max-tokens <N>` | `64` | Maximum tokens to generate |
| `--temp <F>` | `0.0` | Sampling temperature (`<= 0` selects deterministic greedy argmax) |
| `--top-k <N>` | `40` | Top-K candidate cutoff |
| `--top-p <F>` | `0.95` | Nucleus (Top-P) probability cutoff |
| `--min-p <F>` | `0.05` | Min-P relative threshold |
| `--repeat-penalty <F>` | `1.0` | Repetition penalty over recent window (64 tokens) |
| `--seed <N>` | `42` | Deterministic SplitMix64 PRNG seed |
| `--ctx-size <N>` | model default | Override context length |
| `--threads <N>` | auto | OpenMP thread count |
| `--max-ram-mb <N>` | `32` (`run`) / `64` (`batch`/`serve`) | Global paged KV pool RAM budget |
| `--max-blocks <N>` | auto | Override total physical 16-token KV pages |
| `--kv-f16` | off | Use F16 contiguous KV cache in legacy Phase 1 `run`/`chat` path |
| `--kv-type <fmt>` | `f16` | Paged KV format: `f16`, `q8_0`, or `fp8` (`E4M3`) |
| `--kv-stats` | off | Print paged KV-cache and prefix hit/miss stats |
| `--no-prefix-cache` | off | Disable automatic XXH64 prefix cache matching |
| `--no-bos` | off | Do not prepend model BOS token |
| `--print-ids` | off | Print comma-separated `GEN_IDS:...` instead of decoded text |
| `--dump-logits <path>` | none | Dump raw F32 logits after prompt prefill |

## Phase 3 Flags (`run` & `serve`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--draft-model <path>` | none | Draft GGUF model for Leviathan/Chen speculative decoding |
| `--draft-k <N>` | `4` | Candidate tokens drafted per verification round |
| `--spec-stats` | auto (on draft) | Print `SPEC_STATS:` acceptance metrics to **`stderr`** |
| `--json` | off | Enforce strict RFC 8259 JSON syntax via logit masking |
| `--gpu-layers <N\|all>` | `0` | Attempt dynamic `libwgpu_native` offload (auto CPU SIMD fallback) |
| `--host <addr>` | `127.0.0.1` | Bind address for `axmcpp serve` |
| `--port <N>` | `8080` | TCP port for `axmcpp serve` |
| `--system <text>` | `""` | Shared system prompt prefilled once for `axmcpp batch` |
| `--prompts-file <path>` | none | Newline-delimited user prompts for `axmcpp batch` |
| `--agents <N>` | `16` | Max concurrent batch slots / reported `agents_max` (up to `32`) |

## Stream Hygiene

- Generated tokens and `GEN_IDS:...` are written to **`stdout`**.
- `SPEC_STATS:` and error diagnostics are written to **`stderr`** so `axmcpp run ... | jq` or shell captures receive clean output.
