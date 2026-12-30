#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BIN="./build/axmcpp"
if [[ ! -x "$BIN" ]]; then
  bash scripts/build.sh
fi

echo "=== [1/6] GPT-2 byte-level BPE bijection & round-trip ==="
OUT_BPE="$($BIN test-gpt2-bpe)"
echo "  $OUT_BPE"
echo "$OUT_BPE" | grep -q "GPT2_BIJECTION:true HAS_G_DOT:true HAS_C_DOT:true ROUNDTRIP:true"
echo "  PASS: GPT-2 byte-level BPE exact round-trip verified"

echo "=== [2/6] New GGML quant kernels (Q5_0, Q5_1, Q2_K, Q3_K, Q5_K, BF16) ==="
TMP_QUANT_GGUF="/tmp/axm_v040_quants.gguf"
TMP_QUANT_DIR="/tmp/axm_v040_qout"
rm -rf "$TMP_QUANT_DIR" "$TMP_QUANT_GGUF"
mkdir -p "$TMP_QUANT_DIR"

python3 - "$TMP_QUANT_GGUF" "$TMP_QUANT_DIR" <<'PY'
import json, math, os, random, struct, sys

out_gguf, out_dir = sys.argv[1], sys.argv[2]
rng = random.Random(20260400)

def f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", float(val))

def f16_bytes_to_f32(b: bytes) -> float:
    return float(struct.unpack("<e", b)[0])

def f32_to_bf16_bytes(val: float) -> bytes:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return struct.pack("<H", (u >> 16) & 0xFFFF)

def bf16_bytes_to_f32(b: bytes) -> float:
    h = struct.unpack("<H", b)[0]
    return float(struct.unpack("<f", struct.pack("<I", h << 16))[0])

def pack_q5_0_row(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    ref = []
    for off in range(0, len(vals), 32):
        blk = vals[off:off+32]
        amax = max(abs(v) for v in blk)
        d = amax / -16.0 if amax > 0 else 0.0
        # use positive scale for clean coverage
        d = amax / 15.0 if amax > 0 else 0.0
        db = f32_to_f16_bytes(d)
        df = f16_bytes_to_f32(db)
        inv = (1.0 / df) if df != 0 else 0.0
        qs = bytearray(16)
        qh = 0
        qvals = []
        for j in range(32):
            q = int(round(blk[j] * inv + 16.0))
            q = max(0, min(31, q))
            qvals.append(q)
        for j in range(16):
            lo = qvals[j]
            hi = qvals[j + 16]
            qs[j] = (lo & 0x0F) | ((hi & 0x0F) << 4)
            if lo & 0x10:
                qh |= (1 << j)
            if hi & 0x10:
                qh |= (1 << (j + 16))
        out += db + struct.pack("<I", qh) + qs
        for j in range(16):
            xh = ((qh >> j) & 1) << 4
            ref.append(((qs[j] & 0x0F) | xh) - 16)
        for j in range(16):
            xh = ((qh >> (j + 16)) & 1) << 4
            ref.append((((qs[j] >> 4) & 0x0F) | xh) - 16)
        for j in range(32):
            ref[off + j] = df * ref[off + j]
    return bytes(out), ref

def pack_q5_1_row(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    ref = []
    for off in range(0, len(vals), 32):
        blk = vals[off:off+32]
        vmin = min(blk)
        vmax = max(blk)
        d = (vmax - vmin) / 31.0 if vmax > vmin else 0.0
        db = f32_to_f16_bytes(d)
        mb = f32_to_f16_bytes(vmin)
        df = f16_bytes_to_f32(db)
        mf = f16_bytes_to_f32(mb)
        inv = (1.0 / df) if df != 0 else 0.0
        qs = bytearray(16)
        qh = 0
        qvals = [max(0, min(31, int(round((v - mf) * inv)))) for v in blk]
        for j in range(16):
            lo = qvals[j]
            hi = qvals[j + 16]
            qs[j] = (lo & 0x0F) | ((hi & 0x0F) << 4)
            if lo & 0x10:
                qh |= (1 << j)
            if hi & 0x10:
                qh |= (1 << (j + 16))
        out += db + mb + struct.pack("<I", qh) + qs
        sub = [0.0] * 32
        for j in range(16):
            xh0 = ((qh >> j) & 1) << 4
            xh1 = ((qh >> (j + 16)) & 1) << 4
            sub[j] = df * ((qs[j] & 0x0F) | xh0) + mf
            sub[j + 16] = df * (((qs[j] >> 4) & 0x0F) | xh1) + mf
        ref.extend(sub)
    return bytes(out), ref

def pack_q2_k_row(n_cols):
    assert n_cols % 256 == 0
    out = bytearray()
    ref = []
    for _ in range(n_cols // 256):
        scales = bytes([((rng.randint(1, 15)) | (rng.randint(0, 15) << 4)) for _ in range(16)])
        qs = bytes([rng.randint(0, 255) for _ in range(64)])
        d_val = rng.uniform(0.01, 0.2)
        dmin_val = rng.uniform(0.01, 0.15)
        db = f32_to_f16_bytes(d_val)
        dminb = f32_to_f16_bytes(dmin_val)
        d = f16_bytes_to_f32(db)
        dmin = f16_bytes_to_f32(dminb)
        out += scales + qs + db + dminb
        # Exact GGML dequantize_row_q2_K
        q_idx = 0
        is_idx = 0
        for _n in range(0, 256, 128):
            shift = 0
            for _j in range(4):
                sc = scales[is_idx]; is_idx += 1
                dl = d * (sc & 0x0F)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    ref.append(dl * ((qs[q_idx + l] >> shift) & 3) - ml)
                sc = scales[is_idx]; is_idx += 1
                dl = d * (sc & 0x0F)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    ref.append(dl * ((qs[q_idx + 16 + l] >> shift) & 3) - ml)
                shift += 2
            q_idx += 32
    return bytes(out), ref

def pack_q3_k_row(n_cols):
    assert n_cols % 256 == 0
    out = bytearray()
    ref = []
    for _ in range(n_cols // 256):
        hmask = bytes([rng.randint(0, 255) for _ in range(32)])
        qs = bytes([rng.randint(0, 255) for _ in range(64)])
        scales_raw = bytes([rng.randint(0, 255) for _ in range(12)])
        db = f32_to_f16_bytes(rng.uniform(0.01, 0.2))
        d_all = f16_bytes_to_f32(db)
        out += hmask + qs + scales_raw + db
        # Exact GGML scale unpacking
        aux = list(struct.unpack("<3I", scales_raw))
        kmask1, kmask2 = 0x03030303, 0x0f0f0f0f
        tmp = aux[2]
        aux2 = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
        aux3 = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
        aux0 = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4)
        aux1 = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4)
        sc_bytes = struct.pack("<4I", aux0, aux1, aux2, aux3)
        sc_i8 = [b - 256 if b >= 128 else b for b in sc_bytes]
        q_idx = 0
        is_idx = 0
        m = 1
        for _n in range(0, 256, 128):
            shift = 0
            for _j in range(4):
                dl = d_all * (sc_i8[is_idx] - 32); is_idx += 1
                for l in range(16):
                    q2 = (qs[q_idx + l] >> shift) & 3
                    sub = 0 if (hmask[l] & m) else 4
                    ref.append(dl * (q2 - sub))
                dl = d_all * (sc_i8[is_idx] - 32); is_idx += 1
                for l in range(16):
                    q2 = (qs[q_idx + 16 + l] >> shift) & 3
                    sub = 0 if (hmask[16 + l] & m) else 4
                    ref.append(dl * (q2 - sub))
                shift += 2
                m <<= 1
            q_idx += 32
    return bytes(out), ref

def pack_q5_k_row(n_cols):
    assert n_cols % 256 == 0
    out = bytearray()
    ref = []
    for _ in range(n_cols // 256):
        db = f32_to_f16_bytes(rng.uniform(0.02, 0.2))
        dminb = f32_to_f16_bytes(rng.uniform(0.01, 0.12))
        d = f16_bytes_to_f32(db)
        dmin = f16_bytes_to_f32(dminb)
        scales_raw = bytes([rng.randint(0, 255) for _ in range(12)])
        qh = bytes([rng.randint(0, 255) for _ in range(32)])
        qs = bytes([rng.randint(0, 255) for _ in range(128)])
        out += db + dminb + scales_raw + qh + qs
        def get_scale_min_k4(j, q):
            if j < 4:
                return q[j] & 63, q[j + 4] & 63
            return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
        is_idx = 0
        ql_idx = 0
        u1, u2 = 1, 2
        for _j in range(0, 256, 64):
            sc, m = get_scale_min_k4(is_idx, scales_raw)
            d1, m1 = d * sc, dmin * m
            sc, m = get_scale_min_k4(is_idx + 1, scales_raw)
            d2, m2 = d * sc, dmin * m
            for l in range(32):
                add = 16 if (qh[l] & u1) else 0
                ref.append(d1 * ((qs[ql_idx + l] & 0x0F) + add) - m1)
            for l in range(32):
                add = 16 if (qh[l] & u2) else 0
                ref.append(d2 * ((qs[ql_idx + l] >> 4) + add) - m2)
            ql_idx += 32
            is_idx += 2
            u1 <<= 2
            u2 <<= 2
    return bytes(out), ref

def pack_bf16_row(vals):
    out = bytearray()
    ref = []
    for v in vals:
        b = f32_to_bf16_bytes(v)
        out += b
        ref.append(bf16_bytes_to_f32(b))
    return bytes(out), ref

rows, cols = 4, 256
tensors = []
refs = {}

def add_tensor(name, tid, builder):
    raw = bytearray()
    ref_all = []
    for _ in range(rows):
        b, r = builder()
        raw += b
        ref_all.extend(r)
    tensors.append((name, tid, [cols, rows], bytes(raw)))
    refs[name] = ref_all

add_tensor("t_q5_0", 6, lambda: pack_q5_0_row([rng.uniform(-1.0, 1.0) for _ in range(cols)]))
add_tensor("t_q5_1", 7, lambda: pack_q5_1_row([rng.uniform(-1.0, 1.0) for _ in range(cols)]))
add_tensor("t_q2_k", 10, lambda: pack_q2_k_row(cols))
add_tensor("t_q3_k", 11, lambda: pack_q3_k_row(cols))
add_tensor("t_q5_k", 13, lambda: pack_q5_k_row(cols))
add_tensor("t_bf16", 30, lambda: pack_bf16_row([rng.uniform(-3.0, 3.0) for _ in range(cols)]))

# Write minimal valid GGUF v3
def gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

kvs = [
    ("general.architecture", 8, gstr("llama")),
    ("general.name", 8, gstr("axmcpp-v040-quants")),
]
buf = bytearray()
buf += b"GGUF"
buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
for k, vt, vbytes in kvs:
    buf += gstr(k) + struct.pack("<I", vt) + vbytes

offset = 0
data_blob = bytearray()
for name, tid, dims, raw in tensors:
    buf += gstr(name) + struct.pack("<I", len(dims))
    for d in dims:
        buf += struct.pack("<Q", d)
    buf += struct.pack("<IQ", tid, offset)
    data_blob += raw
    pad = (32 - (len(data_blob) % 32)) % 32
    data_blob += b"\x00" * pad
    offset += len(raw) + pad

pad_hdr = (32 - (len(buf) % 32)) % 32
buf += b"\x00" * pad_hdr
buf += data_blob

with open(out_gguf, "wb") as f:
    f.write(buf)
with open(os.path.join(out_dir, "refs.json"), "w") as f:
    json.dump(refs, f)
PY

python3 - "$BIN" "$TMP_QUANT_GGUF" "$TMP_QUANT_DIR" <<'PY'
import json, math, os, struct, subprocess, sys

bin_path, gguf_path, qdir = sys.argv[1], sys.argv[2], sys.argv[3]
with open(os.path.join(qdir, "refs.json")) as f:
    refs = json.load(f)

for name, ref_vals in refs.items():
    out_f32 = os.path.join(qdir, f"{name}.f32")
    res = subprocess.run(
        [bin_path, "test-dequant", "-m", gguf_path, "--tensor", name, "--out", out_f32],
        check=True, capture_output=True, text=True
    )
    line = res.stdout.strip()
    with open(out_f32, "rb") as f:
        got = struct.unpack(f"<{len(ref_vals)}f", f.read())
    max_err = max(abs(a - b) for a, b in zip(got, ref_vals))
    vec_err = float(line.split("vec_dot_max_err=")[1].split()[0])
    print(f"  {line}  py_dequant_max_err={max_err:.3e}")
    assert max_err < 1e-4, f"{name}: dequant err {max_err} >= 1e-4"
    assert vec_err < 1e-3, f"{name}: vec_dot err {vec_err} >= 1e-3"
print("  PASS: Q5_0, Q5_1, Q2_K, Q3_K, Q5_K, BF16 exactness verified (< 1e-4 dequant, < 1e-3 vec_dot)")
PY
rm -rf "$TMP_QUANT_DIR" "$TMP_QUANT_GGUF"

echo "=== [3/6] Real HuggingFace GGUF smoke test (SmolLM2-135M-Instruct-Q4_K_M) ==="
HF_DIR="/tmp/hf_models"
HF_MODEL="$HF_DIR/SmolLM2-135M-Instruct-Q4_K_M.gguf"
if [[ ! -f "$HF_MODEL" && "${AXM_FETCH_HF:-0}" == "1" ]]; then
  mkdir -p "$HF_DIR"
  HF_URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
  echo "  Checking/downloading SmolLM2-135M-Instruct-Q4_K_M.gguf into /tmp/hf_models/..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL --connect-timeout 10 --max-time 90 -o "$HF_MODEL.part" "$HF_URL" && mv "$HF_MODEL.part" "$HF_MODEL" || rm -f "$HF_MODEL.part"
  fi
fi

if [[ -f "$HF_MODEL" && $(wc -c < "$HF_MODEL") -gt 50000000 ]]; then
  INFO_OUT="$($BIN info -m "$HF_MODEL")"
  echo "$INFO_OUT" | sed 's/^/  /'
  if echo "$INFO_OUT" | grep -q "UNKNOWN"; then
    echo "FAIL: real Q4_K_M GGUF has UNKNOWN tensor types!" >&2
    exit 1
  fi
  echo "  PASS: 0 UNKNOWN tensors on real HuggingFace Q4_K_M GGUF"
  GEN_OUT="$($BIN run -m "$HF_MODEL" --chat -p "Name three rivers." --max-tokens 24 --temp 0 --ctx-size 256)"
  echo "  REAL_CHAT_OUTPUT: $GEN_OUT"
  python3 - "$GEN_OUT" <<'PY'
import sys
txt = sys.argv[1]
assert "Ġ" not in txt, f"Raw GPT-2 space glyph leaked: {txt!r}"
assert "Ċ" not in txt, f"Raw GPT-2 newline glyph leaked: {txt!r}"
assert len(txt.strip()) > 0, "Empty real-model generation"
print("  PASS: clean readable English with ZERO raw Ġ/Ċ glyphs")
PY
else
  echo "  SKIP: HF model not reachable/downloaded in this environment"
fi

echo "=== [4/6] Anthropic Messages API (POST /v1/messages JSON + SSE) ==="
bash tests/ensure_tiny.sh 2>/dev/null || python3 tests/gen_tiny_gguf.py >/dev/null
KV_DIR="/tmp/axm_kv_v040_test"
rm -rf "$KV_DIR"
PORT=18094
SRV_LOG="/tmp/axm_srv_v040.log"
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT" --agents 64 --kv-type f16 --kv-cache-dir "$KV_DIR" --max-tokens 8 >"$SRV_LOG" 2>&1 &
SRV_PID=$!

cleanup() {
  if kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

python3 - "$PORT" <<'PY'
import json, sys, time, urllib.request

port = int(sys.argv[1])
base = f"http://127.0.0.1:{port}"
for _ in range(50):
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
            h = json.loads(r.read())
            assert h["status"] == "ok"
            assert h["version"] == "0.5.0"
            assert h["agents_max"] == 64
            assert h["kv_cache_dir_enabled"] is True
            print("  PASS GET /health:", h)
            break
    except Exception:
        time.sleep(0.1)
else:
    raise RuntimeError("server failed to start")

# OPTIONS CORS check
req = urllib.request.Request(f"{base}/v1/messages", method="OPTIONS")
with urllib.request.urlopen(req, timeout=5) as r:
    hdrs = r.headers.get("Access-Control-Allow-Headers", "")
    assert "x-api-key" in hdrs and "anthropic-version" in hdrs, hdrs
    print("  PASS OPTIONS /v1/messages CORS:", hdrs)

# Non-streaming Anthropic POST /v1/messages with array-of-text-block system & content
long_sys = "You are a concise helpful assistant running locally. " * 6
payload = {
    "model": "axmcpp-tiny-llama",
    "max_tokens": 6,
    "temperature": 0,
    "system": [{"type": "text", "text": long_sys}],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Hello world!"}]}
    ],
}
req = urllib.request.Request(
    f"{base}/v1/messages",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    msg = json.loads(r.read())
assert msg["type"] == "message"
assert msg["role"] == "assistant"
assert msg["content"][0]["type"] == "text"
assert msg["usage"]["input_tokens"] > 16
assert msg["usage"]["output_tokens"] > 0
print(f"  PASS POST /v1/messages (JSON): input_tokens={msg['usage']['input_tokens']} output_tokens={msg['usage']['output_tokens']}")

# Streaming Anthropic SSE
payload["stream"] = True
req = urllib.request.Request(
    f"{base}/v1/messages",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    sse = r.read().decode("utf-8", errors="replace")
for ev in ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]:
    assert f"event: {ev}" in sse, f"Missing SSE event {ev} in:\n{sse}"
print("  PASS POST /v1/messages (SSE): all 6 Anthropic event types received")
PY

cleanup
trap - EXIT

echo "=== [5/6] Persistent SSD prefix KV-cache (.kvb 0600 + restart reload) ==="
KVB_COUNT="$(ls -1 "$KV_DIR"/*.kvb 2>/dev/null | wc -l)"
echo "  Saved .kvb blocks on disk: $KVB_COUNT"
test "$KVB_COUNT" -gt 0
python3 - "$KV_DIR" <<'PY'
import glob, os, stat, sys
files = glob.glob(os.path.join(sys.argv[1], "*.kvb"))
assert len(files) > 0
for p in files:
    mode = stat.S_IMODE(os.stat(p).st_mode)
    assert mode == 0o600, f"{p}: expected mode 0600, got {oct(mode)}"
print(f"  PASS: all {len(files)} .kvb files have strict mode 0600")
PY

# Restart fresh server process sharing ONLY the SSD --kv-cache-dir
PORT2=18095
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT2" --agents 64 --kv-type f16 --kv-cache-dir "$KV_DIR" --max-tokens 4 >/tmp/axm_srv_v040_2.log 2>&1 &
SRV_PID=$!
trap cleanup EXIT

python3 - "$PORT2" <<'PY'
import json, sys, time, urllib.request
port = int(sys.argv[1])
base = f"http://127.0.0.1:{port}"
for _ in range(50):
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
            json.loads(r.read())
            break
    except Exception:
        time.sleep(0.1)

long_sys = "You are a concise helpful assistant running locally. " * 6
payload = {
    "model": "axmcpp-tiny-llama",
    "max_tokens": 4,
    "temperature": 0,
    "system": [{"type": "text", "text": long_sys}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello world!"}]}],
}
req = urllib.request.Request(
    f"{base}/v1/messages",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    json.loads(r.read())
with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
    h = json.loads(r.read())
print("  PASS restart /health:", h)
assert h["disk_prefix_hits"] > 0, f"Expected disk_prefix_hits > 0 after restart, got {h}"
print(f"  PASS: SSD prefix cache reloaded across restart (disk_prefix_hits={h['disk_prefix_hits']})")
PY

cleanup
trap - EXIT
rm -rf "$KV_DIR"

echo "=== [6/6] 64-agent continuous batching smoke gate (--agents 64) ==="
TMP_P64="/tmp/axm_prompts_64.txt"
python3 - "$TMP_P64" <<'PY'
import sys
with open(sys.argv[1], "w") as f:
    for i in range(64):
        f.write(f"q{i}\n")
PY
B64_OUT="$($BIN batch -m tests/tiny_llama.gguf --system "Hello world! Hello world! Hello world! Hello world! Hello world! Hello world! " --prompts-file "$TMP_P64" --agents 64 --max-tokens 2 --temp 0 --print-ids)"
rm -f "$TMP_P64"
AGENT_LINES="$(echo "$B64_OUT" | grep -c '^AGENT\[' || true)"
ACTIVE_B="$(echo "$B64_OUT" | grep 'active_blocks:' | awk '{print $2}')"
HITS_B="$(echo "$B64_OUT" | grep 'prefix_blocks_hit:' | awk '{print $2}')"
echo "  64-agent batch: lines=$AGENT_LINES active_blocks=$ACTIVE_B prefix_blocks_hit=$HITS_B"
test "$AGENT_LINES" -eq 64
test "$ACTIVE_B" -eq 0
test "$HITS_B" -gt 0
echo "  PASS: 64 concurrent agents completed with 0 leaks and prefix reuse!"

echo "ALL AXM.CPP v0.4.0 REAL-WORLD VERIFICATION GATES PASSED!"
