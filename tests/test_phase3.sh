#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/6] Building release binary & verifying size (< 500 KB stripped) ==="
bash scripts/build.sh
BIN_BYTES=$(wc -c < build/axmcpp)
if [[ "$BIN_BYTES" -ge 512000 ]]; then
  echo "FAIL: stripped binary size ${BIN_BYTES} >= 512000 bytes (500 KB)" >&2
  exit 1
fi
echo "PASS: stripped binary size ${BIN_BYTES} bytes (< 500 KB target)"

if [[ ! -f tests/tiny_llama.gguf || ! -f tests/tiny_gemma2.gguf ]]; then
  echo "Generating deterministic synthetic GGUF v3 test models..."
  python3 tests/gen_tiny_gguf.py
fi

echo "=== [2/6] Verifying Speculative Decoding parity & rejection/rollback ==="
BASE_IDS=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 12 --temp 0 --seed 42 --print-ids)
SPEC_ERR=$(mktemp)
SPEC_IDS=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 12 --temp 0 --seed 42 --draft-model tests/tiny_llama.gguf --draft-k 4 --print-ids 2>"$SPEC_ERR")
if [[ "$BASE_IDS" != "$SPEC_IDS" ]]; then
  echo "FAIL: speculative greedy mismatch: base='$BASE_IDS' vs spec='$SPEC_IDS'" >&2
  rm -f "$SPEC_ERR"
  exit 1
fi
grep -q "SPEC_STATS:" "$SPEC_ERR"
grep -q "accept_rate_pct:  100.000000%" "$SPEC_ERR"
echo "  PASS (self-draft k=4): $SPEC_IDS ($(grep accept_rate_pct "$SPEC_ERR" | xargs))"

# Cross-model draft forces real rejections & KV rollback while preserving 100% target-only greedy parity
XSPEC_IDS=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 12 --temp 0 --seed 42 --draft-model tests/tiny_gemma2.gguf --draft-k 4 --print-ids 2>"$SPEC_ERR")
if [[ "$BASE_IDS" != "$XSPEC_IDS" ]]; then
  echo "FAIL: cross-model speculative greedy mismatch: base='$BASE_IDS' vs xspec='$XSPEC_IDS'" >&2
  rm -f "$SPEC_ERR"
  exit 1
fi
echo "  PASS (cross-model draft w/ rejections & rollback): exact target parity ($(grep accept_rate_pct "$SPEC_ERR" | xargs))"

# Stochastic Leviathan/Chen rejection sampling smoke check
./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 8 --temp 0.8 --seed 42 --draft-model tests/tiny_llama.gguf --draft-k 4 --print-ids 2>"$SPEC_ERR" >/dev/null
grep -q "SPEC_STATS:" "$SPEC_ERR"
rm -f "$SPEC_ERR"
echo "  PASS (stochastic rejection sampling smoke check)"

echo "=== [3/6] Verifying Structured JSON output constraints (--json) ==="
for NTOK in 16 24 32; do
  JOUT=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens "$NTOK" --temp 0 --seed 42 --json)
  printf "%s" "$JOUT" | python3 -m json.tool >/dev/null
  echo "  PASS (--json, max_tokens=$NTOK): $JOUT"
done

echo "=== [4/6] Verifying live OpenAI HTTP/SSE server (port 18089) ==="
SRV_LOG=$(mktemp)
TMP_DIR=$(mktemp -d)
SRV_PID=""
cleanup() {
  if [[ -n "$SRV_PID" ]]; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  rm -rf "$SRV_LOG" "$TMP_DIR"
}
trap cleanup EXIT

./build/axmcpp serve -m tests/tiny_llama.gguf --host 127.0.0.1 --port 18089 --agents 16 --max-tokens 8 --ctx-size 128 >"$SRV_LOG" 2>&1 &
SRV_PID=$!

# Wait for server socket readiness
for _ in $(seq 1 40); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18089/health', timeout=0.5).read()" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

python3 - <<'PY'
import json, urllib.request

BASE = "http://127.0.0.1:18089"

def get_json(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))

def post_json(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))

def post_sse(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200
        assert "text/event-stream" in r.headers.get("Content-Type", "")
        raw = r.read().decode("utf-8")
    return raw

# 1. GET /health
h = get_json("/health")
assert h["status"] == "ok", h
assert h["agents_max"] == 16, h
assert h["prefix_cache_enabled"] is True, h
print("  PASS GET /health:", h)

# 2. GET /v1/models
m = get_json("/v1/models")
assert m["object"] == "list" and len(m["data"]) >= 1, m
print("  PASS GET /v1/models:", m["data"][0]["id"])

# 3. POST /v1/completions (stream: false & true)
c = post_json("/v1/completions", {"prompt": "hi", "max_tokens": 6, "temperature": 0, "seed": 42, "stream": False})
assert c["object"] == "text_completion" and len(c["choices"]) == 1, c
c_sse = post_sse("/v1/completions", {"prompt": "hi", "max_tokens": 6, "temperature": 0, "seed": 42, "stream": True})
assert "data: [DONE]" in c_sse, c_sse
print("  PASS POST /v1/completions (JSON + SSE [DONE])")

# 4. POST /v1/chat/completions (stream: false, stream: true, and json_object)
ch = post_json("/v1/chat/completions", {
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 6, "temperature": 0, "top_p": 0.9, "seed": 42, "stream": False
})
assert ch["object"] == "chat.completion" and ch["choices"][0]["message"]["role"] == "assistant", ch
ch_sse = post_sse("/v1/chat/completions", {
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 6, "temperature": 0, "seed": 42, "stream": True
})
assert "chat.completion.chunk" in ch_sse and "data: [DONE]" in ch_sse, ch_sse
ch_json = post_json("/v1/chat/completions", {
    "messages": [{"role": "user", "content": "return json"}],
    "max_tokens": 20, "temperature": 0, "seed": 42, "stream": False,
    "response_format": {"type": "json_object"}
})
parsed_inner = json.loads(ch_json["choices"][0]["message"]["content"])
assert isinstance(parsed_inner, dict), parsed_inner
print("  PASS POST /v1/chat/completions (JSON + SSE [DONE] + response_format json_object:", parsed_inner, ")")
PY

kill -TERM "$SRV_PID"
wait "$SRV_PID"
SRV_PID=""
echo "  PASS: server shut down cleanly on SIGTERM"

echo "=== [5/6] Verifying WGSL shader suite & graceful --gpu-layers fallback ==="
python3 - <<'PY'
import pathlib
required = [
    "shaders/gemv_q4_0.wgsl",
    "shaders/gemv_q4_k.wgsl",
    "shaders/rmsnorm_rope.wgsl",
    "shaders/flash_attn.wgsl",
    "shaders/swiglu.wgsl",
]
for p in required:
    txt = pathlib.Path(p).read_text(encoding="utf-8")
    assert "@compute @workgroup_size(128)" in txt, f"{p}: missing @workgroup_size(128)"
    assert "var<workgroup>" in txt, f"{p}: missing shared-memory workgroup var"
    assert "fn main(" in txt, f"{p}: missing fn main"
    assert txt.count("{") == txt.count("}"), f"{p}: unbalanced braces"
    assert txt.count("(") == txt.count(")"), f"{p}: unbalanced parens"
print(f"  PASS: all {len(required)} WGSL shaders structurally valid (128-thread workgroups + shared memory)")
PY

GPU_OUT=$(./build/axmcpp run -m tests/tiny_llama.gguf -p "hi" --max-tokens 6 --temp 0 --seed 42 --gpu-layers all --print-ids)
echo "$GPU_OUT" | grep -q "falling back to multi-core CPU SIMD"
echo "$GPU_OUT" | grep -q "GEN_IDS:335,274,309,274,309,204"
if ldd build/axmcpp | grep -qiE "wgpu|vulkan|cuda|metal"; then
  echo "FAIL: CPU binary has link-time GPU library dependency!" >&2
  exit 1
fi
echo "  PASS: --gpu-layers all gracefully fell back to CPU SIMD with zero GPU link deps"

echo "=== [6/6] Verifying C-ABI library (include/axmcpp.h + build/libaxmcpp.so) ==="
if [[ ! -f build/libaxmcpp.so ]]; then
  bash scripts/build_all.sh >/dev/null
fi
cat > "$TMP_DIR/capi_test.c" <<'EOF'
#include "axmcpp.h"
#include <stdio.h>
#include <string.h>

static int g_tokens = 0;
static int on_tok(const char *txt, int32_t tid, void *ud) {
    (void)txt;
    int *cnt = (int *)ud;
    (*cnt)++;
    g_tokens++;
    if (tid < 0) return 1;
    return 0;
}

int main(void) {
    axmcpp_params_t p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = 6;
    p.temperature = 0.0f;
    p.seed = 42;
    p.kv_type = 0;

    axmcpp_ctx_t *ctx = axmcpp_load("tests/tiny_llama.gguf", &p);
    if (!ctx) {
        fprintf(stderr, "axmcpp_load failed: %s\n", axmcpp_last_error());
        return 1;
    }
    int count = 0;
    int rc = axmcpp_generate(ctx, "hi", on_tok, &count);
    axmcpp_free(ctx);
    if (rc != 0 || count <= 0) {
        fprintf(stderr, "axmcpp_generate failed: rc=%d count=%d err=%s\n", rc, count, axmcpp_last_error());
        return 2;
    }
    printf("  PASS C-ABI: axmcpp_load -> axmcpp_generate (%d tokens) -> axmcpp_free\n", count);
    return 0;
}
EOF
gcc -std=c11 -O2 -Iinclude "$TMP_DIR/capi_test.c" -Lbuild -Wl,-rpath,"$ROOT_DIR/build" -laxmcpp -o "$TMP_DIR/capi_test"
"$TMP_DIR/capi_test"

echo "ALL AXM.CPP PHASE 3 VERIFICATION GATES PASSED!"
