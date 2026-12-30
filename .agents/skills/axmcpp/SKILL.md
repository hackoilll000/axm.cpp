---
name: axmcpp
description: Run, batch, serve, and embed the AXM.cpp standalone local LLM inference engine (271 KB stripped binary in Pure AXM-LANG) via CLI, OpenAI HTTP/SSE, or C-ABI.
---

# AXM.cpp Agent Skill

Use this skill when running local GGUF inference, multi-agent prefix-cached batching, OpenAI-compatible serving, or C-ABI embedding with **AXM.cpp**.

## Build First (if `build/axmcpp` is missing)

```bash
bash scripts/build.sh       # Produces stripped build/axmcpp (271 KB)
bash scripts/build_all.sh   # Also produces build/libaxmcpp.so & build/libaxmcpp.a
```

## Common Workflows

1. **Inspect a GGUF model:**
   `./build/axmcpp info -m model.gguf`
2. **Deterministic single-prompt generation:**
   `./build/axmcpp run -m model.gguf -p "Hello" --max-tokens 64 --temp 0 --seed 42`
3. **Structured JSON output (tool calling):**
   `./build/axmcpp run -m model.gguf -p "Return status JSON" --max-tokens 32 --temp 0 --json`
4. **Speculative decoding (`SPEC_STATS:` emitted to `stderr`):**
   `./build/axmcpp run -m model.gguf -p "Hello" --draft-model draft.gguf --draft-k 4 --temp 0 --seed 42`
5. **16-agent continuous batching with shared prefix cache + FP8 KV:**
   `./build/axmcpp batch -m model.gguf --system "Shared system prompt. " --prompts-file prompts.txt --agents 16 --kv-type fp8`
6. **OpenAI-compatible HTTP/SSE server:**
   `./build/axmcpp serve -m model.gguf --host 127.0.0.1 --port 8080 --agents 16 --kv-type fp8`
   Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (`stream`, `response_format: {"type":"json_object"}`).
7. **Embed via C-ABI:**
   Include `include/axmcpp.h`, link `-Lbuild -laxmcpp`, and call `axmcpp_load` -> `axmcpp_generate` -> `axmcpp_free` (check `axmcpp_last_error()` on failure).

## Guardrails

- Keep `stdout` clean when piping generated tokens; speculative stats print to `stderr`.
- Pass `--gpu-layers all` only when you want dynamic `libwgpu_native` probing; missing GPU libraries automatically fall back to CPU SIMD.
- Do not fabricate tok/s benchmarks. Verify correctness with `tests/run_tests.sh`, `tests/test_phase2.sh`, and `tests/test_phase3.sh`.
