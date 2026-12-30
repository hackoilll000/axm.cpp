# Contributing to AXM.cpp

Thank you for helping improve **AXM.cpp**. Contributions are welcome under the Apache-2.0 license.

## Development Workflow

1. Read [AGENTS.md](AGENTS.md) for the repository layout and compiler rules (`axmc 0.3.0-beta`).
2. Keep inference logic in Pure AXM-LANG (`src/*.axm`). Only add C11 code in `ffi/` for OS, libm, socket, or dynamic-loading primitives absent from `axmc`.
3. Build with zero compiler warnings:
   ```bash
   bash scripts/build.sh
   ```
4. Confirm stripped `build/axmcpp` remains strictly under **500 KB**.
5. Run the relevant verification suites (no fabricated benchmark numbers in PRs):
   ```bash
   bash tests/run_tests.sh
   bash tests/test_phase2.sh
   bash tests/test_phase3.sh
   ```
6. Keep `stdout` clean for token output and send diagnostics (e.g. `SPEC_STATS:`) to `stderr`.

## Pull Requests

- Keep PRs focused, modular, and standalone (no external app coupling or binary/fixture blobs like `tests/tiny_refs.json`).
- Update `docs/` and `CHANGELOG.md` when adding CLI flags, server endpoints, or C-ABI fields.
- Include exact build size and test pass output in your PR description.

By submitting a contribution, you agree that it is licensed under Apache-2.0.
