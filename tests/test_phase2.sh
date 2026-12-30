#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/5] Building release binary & verifying size (< 450 KB stripped) ==="
bash scripts/build.sh
BIN_BYTES=$(wc -c < build/axmcpp)
if [[ "$BIN_BYTES" -ge 460800 ]]; then
  echo "FAIL: stripped binary size ${BIN_BYTES} >= 460800 bytes (450 KB)" >&2
  exit 1
fi
echo "PASS: stripped binary size ${BIN_BYTES} bytes (< 450 KB target)"

if [[ ! -f tests/tiny_llama.gguf ]]; then
  echo "Generating deterministic synthetic GGUF v3 test models..."
  python3 tests/gen_tiny_gguf.py
fi

echo "=== [2/5] Verifying Tiled FlashAttention exactness (max_abs_err < 1e-4 vs F32 oracle) ==="
FLASH_OUT=$(./build/axmcpp test-flash)
echo "  $FLASH_OUT"
python3 - "$FLASH_OUT" <<'PY'
import sys
line = sys.argv[1]
err = float(line.split("max_abs_err=")[1].split()[0])
assert err < 1e-4, f"FlashAttention max_abs_err={err} >= 1e-4"
print(f"  PASS: FlashAttention max_abs_err={err:.3e} (< 1e-4)")
PY

echo "=== [3/5] Verifying Paged KV-Cache CoW, LRU eviction & zero page leaks (72 seqs / 12 blocks) ==="
POOL_OUT=$(./build/axmcpp test-kv-pool)
echo "  $POOL_OUT"
python3 - "$POOL_OUT" <<'PY'
import sys
kv = {}
for tok in sys.argv[1].split()[1:]:
    k, v = tok.split("=")
    kv[k] = int(v)
assert kv["active"] == 0, f"leaked active blocks: {kv['active']}"
assert kv["free"] + kv["evictable"] == kv["total"], f"block conservation failed: {kv}"
assert kv["evictions"] > 0, f"expected forced LRU evictions > 0: {kv}"
assert kv["cow_copies"] > 0, f"expected CoW copies > 0: {kv}"
assert kv["prefix_hits"] > 0, f"expected prefix hits > 0: {kv}"
print(f"  PASS: zero leaks ({kv['free']} free + {kv['evictable']} evictable == {kv['total']} total), evictions={kv['evictions']}, cow_copies={kv['cow_copies']}, prefix_hits={kv['prefix_hits']}")
PY

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [4/5] Verifying 16-agent shared-prefix continuous batching parity (48+ token prefix) ==="
# Trailing space avoids BPE merges crossing the system/user boundary.
SYS_PROMPT="System: You are a deterministic test agent running shared prefix verification. "
PROMPTS_FILE="$TMP_DIR/prompts16.txt"
cat > "$PROMPTS_FILE" <<'EOF'
alpha one
beta two
gamma three
delta four
epsilon five
zeta six
eta seven
theta eight
iota nine
kappa ten
lambda eleven
mu twelve
nu thirteen
xi fourteen
omicron fifteen
pi sixteen
EOF

# Confirm shared prefix tokenizes to >= 48 tokens (3+ full 16-token pages)
TOK_OUT=$(./build/axmcpp test-tok -m tests/tiny_llama.gguf -t "$SYS_PROMPT")
TOK_COUNT=$(python3 - "$TOK_OUT" <<'PY'
import sys
ids = sys.argv[1].split("IDS:")[1].splitlines()[0].strip()
print(len([x for x in ids.split(",") if x]))
PY
)
if [[ "$TOK_COUNT" -lt 48 ]]; then
  echo "FAIL: system prompt only has ${TOK_COUNT} tokens (< 48)" >&2
  exit 1
fi
echo "  Shared system prompt length: ${TOK_COUNT} tokens ($(( TOK_COUNT / 16 )) full 16-token prefix blocks)"

BATCH_OUT=$(./build/axmcpp batch -m tests/tiny_llama.gguf \
  --system "$SYS_PROMPT" \
  --prompts-file "$PROMPTS_FILE" \
  --agents 16 \
  --max-tokens 6 \
  --temp 0 \
  --seed 42 \
  --kv-type f16 \
  --ctx-size 128 \
  --max-blocks 64 \
  --print-ids)

echo "$BATCH_OUT" | grep -E "prefix_blocks_hit:|prefix_reuse_pct:|active_blocks:|free_blocks:|cached_evictable_blocks:|total_blocks:" | sed 's/^/  /'

python3 - "$BATCH_OUT" "$PROMPTS_FILE" "$SYS_PROMPT" <<'PY'
import subprocess, sys

batch_out, pfile, sys_prompt = sys.argv[1], sys.argv[2], sys.argv[3]
stats = {}
batch_ids = {}
for line in batch_out.splitlines():
    line = line.strip()
    if line.startswith("AGENT["):
        idx = int(line.split("AGENT[")[1].split("]")[0])
        ids = [int(x) for x in line.split("GEN_IDS:")[1].strip().split(",") if x]
        batch_ids[idx] = ids
    elif ":" in line:
        k, v = line.split(":", 1)
        stats[k.strip()] = v.strip()

assert int(stats["prefix_blocks_hit"]) > 0, f"expected prefix_blocks_hit > 0, got {stats}"
assert int(stats["active_blocks"]) == 0, f"active_blocks leak: {stats}"
assert int(stats["free_blocks"]) + int(stats["cached_evictable_blocks"]) == int(stats["total_blocks"]), f"conservation failed: {stats}"
assert len(batch_ids) == 16, f"expected 16 agent outputs, got {len(batch_ids)}"

prompts = [ln.rstrip("\r\n") for ln in open(pfile) if ln.strip()]
for i, up in enumerate(prompts):
    full_p = sys_prompt + up
    out = subprocess.check_output([
        "./build/axmcpp", "run",
        "-m", "tests/tiny_llama.gguf",
        "-p", full_p,
        "--max-tokens", "6",
        "--temp", "0",
        "--seed", "42",
        "--kv-type", "f16",
        "--no-prefix-cache",
        "--ctx-size", "128",
        "--max-blocks", "64",
        "--print-ids",
    ], text=True)
    ref_ids = [int(x) for x in out.split("GEN_IDS:")[1].strip().split(",") if x]
    assert batch_ids[i] == ref_ids, f"AGENT[{i}] mismatch: batch={batch_ids[i]} vs single={ref_ids}"

print(f"  PASS: 16/16 agents match individual non-cached runs exactly (prefix_blocks_hit={stats['prefix_blocks_hit']}, reuse={stats['prefix_reuse_pct']})")
PY

echo "=== [5/5] Verifying quantized KV-cache parity (q8_0 & fp8 vs f16) & byte footprint ==="
python3 - "$TMP_DIR" "$SYS_PROMPT" "$PROMPTS_FILE" <<'PY'
import math, os, struct, subprocess, sys

tmp_dir, sys_prompt, pfile = sys.argv[1], sys.argv[2], sys.argv[3]
prompt = sys_prompt + "alpha one"

def run_kv(kvt):
    lpath = os.path.join(tmp_dir, f"kv_{kvt}.logits")
    raw = subprocess.check_output([
        "./build/axmcpp", "run",
        "-m", "tests/tiny_llama.gguf",
        "-p", prompt,
        "--max-tokens", "1",
        "--temp", "0",
        "--seed", "42",
        "--kv-type", kvt,
        "--kv-stats",
        "--ctx-size", "128",
        "--max-blocks", "16",
        "--dump-logits", lpath,
    ], stderr=subprocess.STDOUT)
    text = raw.decode("utf-8", errors="replace")
    kv_bytes = None
    active = None
    free_b = None
    evict_b = None
    total_b = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("kv_pool_bytes:"):
            kv_bytes = int(s.split(":", 1)[1].strip())
        elif s.startswith("active_blocks:"):
            active = int(s.split(":", 1)[1].strip())
        elif s.startswith("free_blocks:"):
            free_b = int(s.split(":", 1)[1].strip())
        elif s.startswith("cached_evictable_blocks:"):
            evict_b = int(s.split(":", 1)[1].strip())
        elif s.startswith("total_blocks:"):
            total_b = int(s.split(":", 1)[1].strip())
    data = open(lpath, "rb").read()
    logits = struct.unpack(f"<{len(data)//4}f", data)
    assert active == 0 and free_b + evict_b == total_b, f"{kvt} leak: active={active} free={free_b} evict={evict_b} total={total_b}"
    return logits, kv_bytes

def cos_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0

lf16, bf16 = run_kv("f16")
lq8, bq8 = run_kv("q8_0")
lfp8, bfp8 = run_kv("fp8")

cos_q8 = cos_sim(lq8, lf16)
cos_fp8 = cos_sim(lfp8, lf16)
print(f"  f16:  kv_pool_bytes={bf16} (16 blocks)")
print(f"  q8_0: kv_pool_bytes={bq8} ({bf16/bq8:.2f}x smaller), cos_vs_f16={cos_q8:.8f}")
print(f"  fp8:  kv_pool_bytes={bfp8} ({bf16/bfp8:.2f}x smaller), cos_vs_f16={cos_fp8:.8f}")

assert bq8 < bf16, f"expected q8_0 bytes {bq8} < f16 bytes {bf16}"
assert bfp8 < bf16, f"expected fp8 bytes {bfp8} < f16 bytes {bf16}"
assert cos_q8 >= 0.995, f"q8_0 cosine_sim={cos_q8:.8f} < 0.995"
assert cos_fp8 >= 0.995, f"fp8 cosine_sim={cos_fp8:.8f} < 0.995"

# Smoke-test 16-agent continuous batching with q8_0 and fp8 KV
for kvt in ("q8_0", "fp8"):
    bout = subprocess.check_output([
        "./build/axmcpp", "batch",
        "-m", "tests/tiny_llama.gguf",
        "--system", sys_prompt,
        "--prompts-file", pfile,
        "--agents", "16",
        "--max-tokens", "4",
        "--temp", "0",
        "--seed", "42",
        "--kv-type", kvt,
        "--ctx-size", "128",
        "--max-blocks", "64",
        "--print-ids",
    ], text=True)
    assert "active_blocks:           0" in bout, f"batch {kvt} leaked active blocks"
    assert "prefix_blocks_hit:" in bout, f"batch {kvt} missing prefix stats"
    print(f"  PASS: 16-agent batch smoke check ({kvt}) clean with zero leaks")
PY

echo "ALL AXM.CPP PHASE 2 VERIFICATION GATES PASSED!"
