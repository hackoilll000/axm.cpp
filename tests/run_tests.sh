#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/6] Building release binary ==="
bash scripts/build.sh
BIN_BYTES=$(wc -c < build/axmcpp)
if [[ "$BIN_BYTES" -gt 524288 ]]; then
  echo "FAIL: stripped binary size ${BIN_BYTES} > 524288 bytes (512 KB)" >&2
  exit 1
fi
echo "PASS: stripped binary size ${BIN_BYTES} bytes (<= 512 KB target)"

echo "=== [2/6] Ensuring deterministic synthetic GGUF v3 test models ==="
if [[ ! -f tests/tiny_refs.json || ! -f tests/tiny_llama.gguf || ! -f tests/tiny_qwen3.gguf || ! -f tests/tiny_gemma2.gguf || ! -f tests/tiny_spm.gguf || ! -f tests/tiny_moe.gguf ]]; then
  python3 tests/gen_tiny_gguf.py
else
  echo "Using existing fixtures in tests/"
fi

echo "=== [3/6] Verifying axmcpp info (GGUF v3 header, metadata, quant breakdown, mmap offsets) ==="
INFO_OUT=$(./build/axmcpp info -m tests/tiny_llama.gguf)
echo "$INFO_OUT"
echo "$INFO_OUT" | grep -q "gguf_version:    3"
echo "$INFO_OUT" | grep -q "architecture:    llama"
echo "$INFO_OUT" | grep -q "block_count:     2"
echo "$INFO_OUT" | grep -q "mmap_offsets:    VERIFIED"
echo "$INFO_OUT" | grep -q "Q4_K:"
echo "$INFO_OUT" | grep -q "Q6_K:"
echo "$INFO_OUT" | grep -q "Q4_0:"
echo "$INFO_OUT" | grep -q "Q4_1:"
echo "$INFO_OUT" | grep -q "Q8_0:"
echo "$INFO_OUT" | grep -q "F16:"
echo "$INFO_OUT" | grep -q "F32:"
echo "PASS: axmcpp info verified"

echo "=== [4/6] Verifying ALL quantization kernels (F32, F16, Q4_0, Q4_1, Q8_0, Q4_K, Q6_K) ==="
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

for TNAME in token_embd.weight blk.0.attn_q.weight blk.0.attn_k.weight blk.0.attn_v.weight blk.0.attn_output.weight blk.0.ffn_gate.weight blk.0.ffn_up.weight blk.0.ffn_down.weight; do
  OUT_BIN="$TMP_DIR/${TNAME//./_}.f32"
  LINE=$(./build/axmcpp test-dequant -m tests/tiny_llama.gguf --tensor "$TNAME" --out "$OUT_BIN")
  echo "  $LINE"
  python3 - "$TNAME" "$OUT_BIN" "$LINE" <<'PY'
import json, struct, sys
tname, path, line = sys.argv[1], sys.argv[2], sys.argv[3]
ref = json.load(open("tests/tiny_refs.json"))["llama"]["dequant_refs"][tname]
raw = open(path, "rb").read()
got = struct.unpack("<" + "f" * (len(raw) // 4), raw)
assert len(got) == len(ref), f"len mismatch {len(got)} vs {len(ref)}"
max_err = max(abs(a - b) for a, b in zip(got, ref))
vd_err = float(line.split("vec_dot_max_err=")[1].split()[0])
assert max_err < 1e-4, f"{tname} dequant max_err={max_err} >= 1e-4"
assert vd_err < 1e-4, f"{tname} vec_dot max_err={vd_err} >= 1e-4"
print(f"    PASS: dequant_max_err={max_err:.3e} vec_dot_max_err={vd_err:.3e}")
PY
done

echo "=== [5/6] Verifying tokenizer round-trip parity (BPE + SentencePiece, ASCII + UTF-8) ==="
for TXT in "Hello world!" "café 中文 🚀" "hi"; do
  OUT=$(./build/axmcpp test-tok -m tests/tiny_llama.gguf -t "$TXT")
  GOT=$(echo "$OUT" | sed -n 's/^TEXT://p')
  IDS=$(echo "$OUT" | sed -n 's/^IDS://p')
  if [[ "$GOT" != "$TXT" ]]; then
    echo "FAIL BPE round-trip: expected '$TXT', got '$GOT' (ids=$IDS)" >&2
    exit 1
  fi
  echo "  PASS BPE: '$TXT' -> [$IDS] -> '$GOT'"
done

for TXT in "Hello world!" "café 中文!"; do
  OUT=$(./build/axmcpp test-tok -m tests/tiny_spm.gguf -t "$TXT")
  GOT=$(echo "$OUT" | sed -n 's/^TEXT://p')
  IDS=$(echo "$OUT" | sed -n 's/^IDS://p')
  if [[ "$GOT" != "$TXT" ]]; then
    echo "FAIL SPM round-trip: expected '$TXT', got '$GOT' (ids=$IDS)" >&2
    exit 1
  fi
  echo "  PASS SPM: '$TXT' -> [$IDS] -> '$GOT'"
done

echo "=== [6/6] Verifying end-to-end forward pass logits & greedy tokens (Llama, Qwen3, Gemma2, MoE) ==="
for ARCH in llama qwen3 gemma2 moe; do
  MODEL="tests/tiny_${ARCH}.gguf"
  LOGITS_BIN="$TMP_DIR/${ARCH}.logits"
  RUN_OUT=$(./build/axmcpp run -m "$MODEL" -p "hi" --max-tokens 6 --temp 0 --seed 42 --print-ids --dump-logits "$LOGITS_BIN")
  echo "  [$ARCH] $RUN_OUT"
  python3 - "$ARCH" "$LOGITS_BIN" "$RUN_OUT" <<'PY'
import json, math, struct, sys
arch, lpath, run_out = sys.argv[1], sys.argv[2], sys.argv[3]
ref = json.load(open("tests/tiny_refs.json"))[arch]
raw = open(lpath, "rb").read()
got_logits = list(struct.unpack("<" + "f" * (len(raw) // 4), raw))
ref_logits = ref["first_logits"]
assert len(got_logits) == len(ref_logits), f"logit len mismatch {len(got_logits)} vs {len(ref_logits)}"
dot = sum(a * b for a, b in zip(got_logits, ref_logits))
na = math.sqrt(sum(a * a for a in got_logits))
nb = math.sqrt(sum(b * b for b in ref_logits))
cos = dot / (na * nb) if na > 0 and nb > 0 else 0.0
max_err = max(abs(a - b) for a, b in zip(got_logits, ref_logits))
got_ids = [int(x) for x in run_out.split("GEN_IDS:")[1].strip().split(",") if x]
ref_ids = ref["gen_ids"]
assert cos >= 0.9999, f"{arch}: cosine_similarity={cos:.8f} < 0.9999"
assert got_ids == ref_ids, f"{arch}: token IDs mismatch got={got_ids} ref={ref_ids}"
print(f"    PASS [{arch}]: cosine_sim={cos:.8f} max_logit_err={max_err:.3e} gen_ids={got_ids}")
PY
done

# Verify deterministic --seed sampling repeatability
S1=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 6 --temp 0.8 --top-k 16 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.1 --seed 42 --print-ids)
S2=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 6 --temp 0.8 --top-k 16 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.1 --seed 42 --print-ids)
if [[ "$S1" != "$S2" ]]; then
  echo "FAIL: non-deterministic output for identical --seed 42: '$S1' vs '$S2'" >&2
  exit 1
fi
echo "  PASS: deterministic --seed 42 sampling ($S1)"

# Verify --kv-f16 mode runs cleanly with high cosine parity
./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 6 --temp 0 --seed 42 --kv-f16 --print-ids --dump-logits "$TMP_DIR/llama_f16.logits" >/dev/null
python3 - "$TMP_DIR/llama_f16.logits" <<'PY'
import json, math, struct, sys
ref = json.load(open("tests/tiny_refs.json"))["llama"]["first_logits"]
raw = open(sys.argv[1], "rb").read()
got = list(struct.unpack("<" + "f" * (len(raw) // 4), raw))
dot = sum(a * b for a, b in zip(got, ref))
cos = dot / (math.sqrt(sum(a*a for a in got)) * math.sqrt(sum(b*b for b in ref)))
assert cos >= 0.9999, f"kv-f16 cosine_sim={cos:.8f} < 0.9999"
print(f"  PASS: --kv-f16 mode cosine_sim={cos:.8f}")
PY

# Verify interactive chat REPL exits cleanly
printf "hi\nexit\n" | ./build/axmcpp chat -m tests/tiny_llama.gguf --max-tokens 2 --temp 0 >/dev/null
echo "  PASS: interactive chat REPL clean exit"

# Verify Q4_0 KV-cache parity and ~3.5x-4x footprint reduction vs f16
Q4_OUT=$(./build/axmcpp test-kv-q4)
echo "  $Q4_OUT"
echo "$Q4_OUT" | grep -q "status=PASS"

echo "ALL AXM.CPP PHASE 1 + v0.6.0 PARITY GATES PASSED!"
