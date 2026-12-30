#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BIN="./build/axmcpp"
if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN not found — run scripts/build.sh first" >&2
  exit 1
fi

bash tests/ensure_tiny.sh 2>/dev/null || python3 tests/gen_tiny_gguf.py >/dev/null

echo "=== [1/6] Binary size & zero-libgomp gate ==="
SIZE_BYTES=$(wc -c < "$BIN")
SIZE_KB=$(( (SIZE_BYTES + 1023) / 1024 ))
echo "  build/axmcpp: ${SIZE_BYTES} bytes (${SIZE_KB} KB stripped)"
if (( SIZE_BYTES >= 409600 )); then
  echo "FAIL: stripped binary ${SIZE_BYTES} >= 409600 bytes (400 KB)" >&2
  exit 1
fi
if ldd "$BIN" 2>/dev/null | grep -qi libgomp; then
  echo "FAIL: libgomp found in ldd output!" >&2
  ldd "$BIN" >&2
  exit 1
fi
echo "  PASS: stripped binary < 400 KB and zero libgomp dependency"

echo "=== [2/6] Standalone zero-arg test-dequant (all 12 quant types) ==="
TD_OUT="$($BIN test-dequant)"
echo "$TD_OUT" | sed 's/^/  /'
for Q in Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K F16 BF16; do
  if ! echo "$TD_OUT" | grep -qE "^${Q}[[:space:]].*PASS$"; then
    echo "FAIL: quant type ${Q} did not report PASS" >&2
    exit 1
  fi
done
echo "  PASS: all 12 quant types verified standalone"

echo "=== [3/6] test-dequant -m <model.gguf> default first tensor ==="
TM_OUT="$($BIN test-dequant -m tests/tiny_llama.gguf)"
echo "  $TM_OUT"
echo "  PASS: test-dequant -m works without --tensor"

echo "=== [4/6] Bug #1 regression: zero cross-request KV leak + disk prefix hit (q8_0 & fp8) ==="
TMP_DIR="$(mktemp -d /tmp/axm_v050_XXXXXX)"
cleanup() {
  if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

wait_health() {
  local port="$1"
  python3 - "$port" <<'PY'
import json, sys, time, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
for _ in range(60):
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
            h = json.loads(r.read())
            assert h["status"] == "ok", h
            assert h["version"] == "0.5.1", h
            assert isinstance(h.get("threads"), int) and h["threads"] >= 1, h
            print("  HEALTH:", h)
            break
    except Exception:
        time.sleep(0.1)
else:
    raise RuntimeError("server failed to start on " + base)
PY
}

# Run isolated baseline for Request 2 (q8_0)
KV_BASE="$TMP_DIR/kv_base_q8"
PORT_BASE=18150
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT_BASE" --threads 0 --kv-type q8_0 --kv-cache-dir "$KV_BASE" --max-tokens 12 >"$TMP_DIR/base.log" 2>&1 &
SRV_PID=$!
wait_health "$PORT_BASE"

python3 - "$PORT_BASE" "$TMP_DIR/base_r2.json" <<'PY'
import json, sys, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
req2 = {
    "model": "m",
    "system": "You are a concise geography assistant. Answer accurately. " * 4,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 12,
    "temperature": 0,
}
r = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(req2).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r, timeout=15) as resp:
    data = json.loads(resp.read())
with open(sys.argv[2], "w") as f:
    json.dump(data, f)
print("  BASELINE_R2:", data["content"][0]["text"])
PY
kill -TERM "$SRV_PID"; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""

# Now run Request 1 (OpenAI) -> Request 2 (Anthropic) on same server with q8_0
KV_Q8="$TMP_DIR/kv_q8"
PORT_Q8=18151
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT_Q8" --threads 0 --kv-type q8_0 --kv-cache-dir "$KV_Q8" --max-tokens 12 >"$TMP_DIR/q8.log" 2>&1 &
SRV_PID=$!
wait_health "$PORT_Q8"

python3 - "$PORT_Q8" "$TMP_DIR/base_r2.json" <<'PY'
import json, sys, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
with open(sys.argv[2]) as f:
    base_r2 = json.load(f)

req1 = {
    "model": "m",
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
    "max_tokens": 12,
    "temperature": 0,
}
r1 = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(req1).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r1, timeout=15) as resp:
    d1 = json.loads(resp.read())
t1 = d1["choices"][0]["message"]["content"]

req2 = {
    "model": "m",
    "system": "You are a concise geography assistant. Answer accurately. " * 4,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 12,
    "temperature": 0,
}
r2 = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(req2).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r2, timeout=15) as resp:
    d2 = json.loads(resp.read())
t2 = d2["content"][0]["text"]
t2_base = base_r2["content"][0]["text"]

print("  REQ1_OPENAI:", repr(t1))
print("  REQ2_ANTHROPIC:", repr(t2))
assert t2 == t2_base, f"KV leak mismatch! got={t2!r} expected={t2_base!r}"
assert t1 != t2, f"Cross-request identical leak! t1={t1!r} t2={t2!r}"

# Verify SSE streaming on both OpenAI and Anthropic
req1_sse = dict(req1, stream=True)
rs1 = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(req1_sse).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rs1, timeout=15) as resp:
    body1 = resp.read().decode("utf-8", errors="replace")
assert "data: [DONE]" in body1, body1

req2_sse = dict(req2, stream=True)
rs2 = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(req2_sse).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rs2, timeout=15) as resp:
    body2 = resp.read().decode("utf-8", errors="replace")
assert "event: message_stop" in body2, body2

print("  PASS: zero cross-request KV leak + OpenAI/Anthropic SSE verified (q8_0)")
PY

echo "=== [5/6] Bug #2 regression: strict HTTP 400 JSON validation ==="
python3 - "$PORT_Q8" <<'PY'
import json, sys, urllib.error, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"

bad_payloads = [
    b"{bad json",
    b"{}",
    b'{"messages":[]}',
    b'{"messages":"oops"}',
    b'{"messages":[123]}',
]
for ep in ("/v1/chat/completions", "/v1/messages"):
    for raw in bad_payloads:
        req = urllib.request.Request(f"{base}{ep}", data=raw, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raise AssertionError(f"Expected 400 for {ep} {raw!r}, got {resp.status}")
        except urllib.error.HTTPError as e:
            assert e.code == 400, f"Expected 400 for {ep} {raw!r}, got {e.code}"
            err = json.loads(e.read().decode())
            assert "error" in err and "message" in err["error"], err
            print(f"  PASS 400 {ep} {raw.decode()} -> {err['error']['message']}")

# Also test invalid JSON on /v1/completions
req = urllib.request.Request(f"{base}/v1/completions", data=b"{bad json", headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        raise AssertionError(f"Expected 400 for /v1/completions, got {resp.status}")
except urllib.error.HTTPError as e:
    assert e.code == 400, e.code
    err = json.loads(e.read().decode())
    assert "error" in err, err
    print(f"  PASS 400 /v1/completions {{bad json -> {err['error']['message']}")
PY

kill -TERM "$SRV_PID"; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""

echo "=== [6/6] Restart disk_prefix_hits > 0 + fp8 KV cache isolation ==="
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT_Q8" --threads 0 --kv-type q8_0 --kv-cache-dir "$KV_Q8" --max-tokens 12 >"$TMP_DIR/q8_restart.log" 2>&1 &
SRV_PID=$!
wait_health "$PORT_Q8"
python3 - "$PORT_Q8" "$TMP_DIR/base_r2.json" <<'PY'
import json, sys, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
with open(sys.argv[2]) as f:
    base_r2 = json.load(f)
req2 = {
    "model": "m",
    "system": "You are a concise geography assistant. Answer accurately. " * 4,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 12,
    "temperature": 0,
}
r2 = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(req2).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r2, timeout=15) as resp:
    d2 = json.loads(resp.read())
assert d2["content"][0]["text"] == base_r2["content"][0]["text"], (d2, base_r2)
with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
    h = json.loads(resp.read())
print("  RESTART_HEALTH:", h)
assert h.get("disk_prefix_hits", 0) > 0, f"Expected disk_prefix_hits > 0, got {h}"
print("  PASS: persistent q8_0 disk prefix cache reloaded accurately on restart")
PY
kill -TERM "$SRV_PID"; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""

# Verify fp8 mode also accepts requests cleanly and isolates from q8_0 files inside the same dir
PORT_FP8=18152
$BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT_FP8" --threads 0 --kv-type fp8 --kv-cache-dir "$KV_Q8" --max-tokens 12 >"$TMP_DIR/fp8.log" 2>&1 &
SRV_PID=$!
wait_health "$PORT_FP8"
python3 - "$PORT_FP8" <<'PY'
import json, sys, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}"
req1 = {"model": "m", "messages": [{"role": "user", "content": "Say hello in one short sentence."}], "max_tokens": 8, "temperature": 0}
r1 = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(req1).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r1, timeout=15) as resp:
    d1 = json.loads(resp.read())
assert "choices" in d1 and len(d1["choices"]) == 1
req2 = {"model": "m", "system": "You are a concise geography assistant. Answer accurately. " * 4, "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 8, "temperature": 0}
r2 = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(req2).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(r2, timeout=15) as resp:
    d2 = json.loads(resp.read())
assert "content" in d2 and len(d2["content"]) == 1
with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
    h = json.loads(resp.read())
# Because fp8 uses a different kv_type in filename & hash seed, it MUST NOT hit q8_0 disk blocks!
assert h.get("disk_prefix_hits", 0) == 0, f"fp8 erroneously hit q8_0 disk blocks! {h}"
print("  PASS: fp8 KV cache cleanly isolated from q8_0 blocks in shared --kv-cache-dir")
PY
kill -TERM "$SRV_PID"; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""

echo "=== [7/7] Threadpool lost-wakeup 50-iteration sleep/wake stress test (2 & 4 threads) ==="
for THR in 2 4; do
  PORT_STRESS=$((18160 + THR))
  $BIN serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port "$PORT_STRESS" --threads "$THR" --max-tokens 6 >"$TMP_DIR/stress_${THR}.log" 2>&1 &
  SRV_PID=$!
  wait_health "$PORT_STRESS"
  python3 - "$PORT_STRESS" "$THR" <<'PY'
import json, sys, time, urllib.request
port = int(sys.argv[1])
thr = int(sys.argv[2])
base = f"http://127.0.0.1:{port}"
with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
    h = json.loads(r.read())
    assert h["threads"] == thr, f"Expected threads={thr}, got {h}"
for i in range(50):
    time.sleep(0.004)  # Exceed AXM_SPIN_ITERS so workers enter pthread_cond_wait between every request
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": f"Stress iter {i}"}],
        "max_tokens": 4,
        "temperature": 0,
    }
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        d = json.loads(resp.read())
        assert "choices" in d and len(d["choices"]) == 1, d
print(f"  PASS: 50/50 sleep/wake iterations completed on {thr} threads with 0 deadlocks / 0 timeouts")
PY
  kill -TERM "$SRV_PID"; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""
done

echo "ALL v0.5.1 CHECKS PASSED!"
