# CLAUDE.md

Read [AGENTS.md](AGENTS.md) before modifying this repository.

## Key Guardrails
- Keep `AXM.cpp` 100% standalone (Apache-2.0) and written in Pure AXM-LANG (`src/*.axm`), keeping OS/FFI glue minimal inside `ffi/`.
- Build with `bash scripts/build.sh` and enforce stripped `build/axmcpp` `< 500 KB` (currently `277,336 B / 271 KB`).
- Run `tests/run_tests.sh`, `tests/test_phase2.sh`, and `tests/test_phase3.sh` for functional changes.
- Keep `SPEC_STATS:` and diagnostic messages on `stderr` so `stdout` remains clean for piping.
- Never fabricate benchmark numbers or commit `build/` / `tests/tiny_refs.json`.
