<div align="center">

<img src="assets/axmcpp-banner.svg" alt="AXM.cpp — 271 KB All-Device Local AI Inference Engine in Pure AXM-LANG" width="100%" />

<p>
  <a href="https://github.com/hackoilll000/axm.cpp/releases"><img src="https://img.shields.io/badge/version-v0.3.0-38BDF8?style=flat-square" alt="Version v0.3.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-34D399?style=flat-square" alt="License Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/stripped%20binary-271%20KB-34D399?style=flat-square" alt="Stripped Binary 271 KB" />
  <a href="https://github.com/hackoilll000/AXM-LANG"><img src="https://img.shields.io/badge/built%20with-AXM--LANG%200.3.0--beta-38BDF8?style=flat-square" alt="Built with AXM-LANG 0.3.0-beta" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/hackoilll000/axm.cpp/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status" /></a>
</p>

<p><strong>A standalone, zero-dependency local LLM inference engine in Pure AXM-LANG — zero-copy GGUF v2/v3 loading, 16-token paged prefix KV-caching for multi-agent workloads, speculative decoding, structured JSON grammar masking, and an OpenAI-compatible HTTP/SSE server in a 271 KB stripped binary.</strong></p>

<p>Created by <strong>Ayush Mondal</strong> · YouTube: <strong>TRB FireOps</strong> · Standalone open-source project under Apache-2.0.</p>

</div>

---

## Why AXM.cpp?

Honest feature comparison based on verified properties of each engine:

| Capability | **AXM.cpp** (`v0.3.0`) | **blood.cpp** | **llama.cpp** |
| :--- | :--- | :--- | :--- |
| **Stripped Binary Size** | **271 KB** (`277,336 B`, zero GPU deps) | ~491 KB | ~22 MB (typical full build) |
| **Platforms** | Linux x86_64 (verified); Android ARM64, Windows x86_64, macOS ARM64 (`axmc` emit ready) | macOS Apple Silicon only | Linux, macOS, Windows, Android, iOS, Web |
| **Model Architectures** | Llama 2/3.x, Qwen 2.5/3, Gemma 2/3/4 | Llama-3.2 1B / 3B | Broad / nearly all GGUF architectures |
| **Multi-Agent Prefix KV-Cache** | Yes (16-token paged, chained `XXH64`, CoW, LRU) | No | Prompt cache / slots |
| **KV Quantization** | `F16` / `Q8_0` / `FP8` (`E4M3`) | No | `F32` / `F16` / `Q8_0` / `Q4_0` / etc. |
| **Speculative Decoding** | Yes (`--draft-model`, `--draft-k`, Leviathan/Chen) | No | Yes |
| **Structured JSON Output** | Yes (`--json`, `response_format: json_object`) | No | Yes (GBNF grammars) |
| **OpenAI HTTP/SSE Server** | Yes (built-in native TCP, zero frameworks) | No | Yes (`llama-server`) |
| **GPU Backend** | Optional dynamic `libwgpu_native` bridge + 5 WGSL shaders (CPU SIMD fallback) | Metal | CUDA, Metal, Vulkan, ROCm, SYCL, WebGPU |
| **License** | Apache-2.0 | MIT / source-dependent | MIT |

---

## Install

### 1-Line Install (Linux / macOS)

```bash
curl -fsSL https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.sh | bash
```

### 1-Line Install (Windows PowerShell)

```powershell
irm https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.ps1 | iex
```

### Build from Source

Requires the `AXM-LANG 0.3.0-beta` compiler (`axmc`), `gcc`, and `python3` (for synthetic test fixtures).

```bash
git clone --depth 1 https://github.com/hackoilll000/AXM-LANG.git /tmp/AXM-LANG
bash scripts/build.sh       # Builds stripped build/axmcpp (271 KB)
bash scripts/build_all.sh   # Also builds build/libaxmcpp.{so,a} + axmc cross-target probes
```

See [docs/BUILDING.md](docs/BUILDING.md) for Android NDK, Windows MinGW/MSVC, macOS SDK, and optional `libwgpu_native` setup.

---

## 30-Second Quick Start

```bash
# 1. Inspect GGUF v2/v3 header, metadata, quantization breakdown, and mmap offsets
axmcpp info -m model.gguf

# 2. Single-prompt streaming inference (deterministic with --seed)
axmcpp run -m model.gguf -p "Explain paged attention in two sentences." --max-tokens 64 --temp 0 --seed 42

# 3. Interactive multi-turn chat REPL
axmcpp chat -m model.gguf --max-tokens 128 --temp 0.7 --seed 42

# 4. Multi-agent continuous batching with automatic prefix KV-cache + FP8 KV
axmcpp batch -m model.gguf --system "You are a precise code reviewer. " \
  --prompts-file prompts.txt --agents 16 --kv-type fp8 --max-tokens 64

# 5. Strictly valid RFC 8259 JSON output
axmcpp run -m model.gguf -p "Return a JSON status object." --max-tokens 32 --temp 0 --json

# 6. Speculative decoding (exact Leviathan/Chen rejection sampling; stats print to stderr)
axmcpp run -m model.gguf -p "Hello world" --draft-model draft.gguf --draft-k 4 --temp 0 --seed 42

# 7. Zero-dependency OpenAI-compatible HTTP/SSE server
axmcpp serve -m model.gguf --host 127.0.0.1 --port 8080 --agents 16 --kv-type fp8
```

Test the live OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Say hello in JSON."}],
    "temperature": 0,
    "max_tokens": 32,
    "response_format": {"type": "json_object"},
    "stream": false
  }'
```

Full flag reference: [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) · Server & C-ABI reference: [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

---

## Architecture Overview

<div align="center">
  <img src="assets/architecture.svg" alt="AXM.cpp Layered Architecture Diagram" width="100%" />
</div>

Read the full deep dive in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## C-ABI Embedding (`include/axmcpp.h`)

Embed `AXM.cpp` cleanly from C, C++, Rust, Python (`ctypes`), Go (`cgo`), or Android JNI:

```c
#include "axmcpp.h"
#include <stdio.h>

static int on_token(const char *text, int32_t token_id, void *user_data) {
    (void)token_id; (void)user_data;
    fputs(text, stdout);
    fflush(stdout);
    return 0; /* return non-zero to stop early */
}

int main(void) {
    axmcpp_params_t params = {
        .max_tokens  = 64,
        .temperature = 0.0f,
        .kv_type     = 2, /* 0=f16, 1=q8_0, 2=fp8 */
        .seed        = 42
    };
    axmcpp_ctx_t *ctx = axmcpp_load("model.gguf", &params);
    if (!ctx) {
        fprintf(stderr, "load failed: %s\n", axmcpp_last_error());
        return 1;
    }
    axmcpp_generate(ctx, "Hello world", on_token, NULL);
    axmcpp_free(ctx);
    return 0;
}
```

Compile and link:

```bash
cc -O2 app.c -Iinclude -Lbuild -Wl,-rpath,$PWD/build -laxmcpp -o app
```

---

## Verified Status & Codebase Stats

| Metric | Live-Verified Value |
| :--- | :--- |
| Stripped CLI Binary (`build/axmcpp`, Linux x86_64) | **`277,336 B` (`271 KB`)** — zero GPU link dependencies |
| Shared C-ABI Library (`build/libaxmcpp.so`, Linux x86_64) | **`129,168 B` (`127 KB`)** |
| Pure AXM-LANG Source (`src/*.axm`) | **`7,299 lines`** (`90.4%` of non-shader code) |
| Isolated C11 FFI + C-ABI Header (`ffi/*.c`, `ffi/*.h`, `include/axmcpp.h`) | **`774 lines`** (`9.6%` of non-shader code) |
| WGSL Compute Shaders (`shaders/*.wgsl`) | **`453 lines`** (5 shaders, 128-thread workgroups) |
| Compiler | `axmc 0.3.0-beta` (`hackoilll000/AXM-LANG`) |
| License | Apache-2.0 |

### Verification Suites

```bash
bash tests/run_tests.sh     # Phase 1: GGUF v3, 7 quant kernels, BPE/SPM, Llama/Qwen3/Gemma2 parity
bash tests/test_phase2.sh   # Phase 2: FlashAttention, CoW/LRU zero leaks, 16-agent prefix parity, Q8_0/FP8 KV
bash tests/test_phase3.sh   # Phase 3: Speculative decoding, --json validity, live OpenAI HTTP/SSE, WebGPU fallback, C-ABI
```

All three verification suites pass cleanly with zero C compiler warnings. `SPEC_STATS:` prints to `stderr` so piped `stdout` token streams remain clean.

### Reproducible Benchmarks

> *No fabricated or synthetic tok/s numbers are published here.* External real-GGUF benchmarks (with exact model hashes, CPU/GPU specs, flags, and reproducible commands) will be added once run on dedicated hardware.

---

## Contributing & Governance

- [AGENTS.md](AGENTS.md) · [llms.txt](llms.txt) · [CLAUDE.md](CLAUDE.md) · [GEMINI.md](GEMINI.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

## Author

<table>
  <tr>
    <td width="92" align="center">
      <img src="public/assets/aistudio/IMG_20260920_231703_8a7f52f4.png" alt="Ayush Mondal" width="76" height="76" />
    </td>
    <td>
      <strong>Ayush Mondal</strong><br />
      GitHub: <a href="https://github.com/hackoilll000/axm.cpp">hackoilll000/axm.cpp</a><br />
      YouTube: <strong>TRB FireOps</strong>
    </td>
  </tr>
</table>

## License

Copyright 2026 Ayush Mondal (TRB FireOps). Licensed under the [Apache License, Version 2.0](LICENSE).
