## Summary
Describe the change and why it is needed.

## Checklist
- [ ] Built cleanly with `bash scripts/build.sh` (zero warnings)
- [ ] Stripped `build/axmcpp` size is `< 500 KB` (exact bytes: `________`)
- [ ] Core inference logic stays in Pure AXM-LANG (`src/*.axm`), minimal C11 glue in `ffi/`
- [ ] Passed `bash tests/run_tests.sh`, `bash tests/test_phase2.sh`, and `bash tests/test_phase3.sh`
- [ ] No generated artifacts (`build/`, `tests/tiny_refs.json`, `*.gguf`, `*.so`) committed
- [ ] Updated relevant `docs/` / `CHANGELOG.md` entries (no fabricated benchmark claims)
