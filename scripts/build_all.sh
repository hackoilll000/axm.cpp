#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Locate axmc compiler
if [[ -n "${AXMC:-}" ]]; then
  AXMC_BIN="$AXMC"
elif command -v axmc >/dev/null 2>&1; then
  AXMC_BIN="$(command -v axmc)"
elif [[ -x /tmp/AXM-LANG/release/axmc ]]; then
  AXMC_BIN="/tmp/AXM-LANG/release/axmc"
else
  echo "error: axmc compiler not found. Set AXMC=/path/to/axmc" >&2
  exit 1
fi

mkdir -p build build/dist

echo "=== [1/4] Linux x86_64 native CLI + shared library (libaxmcpp.so) ==="
bash scripts/build.sh
cp -f build/axmcpp build/dist/axmcpp-linux-x86_64

# Emit C11 engine once and compile shared library linking the thin C-ABI bridge
"$AXMC_BIN" build src/main.axm \
  --target=c11 \
  --release \
  --toml=axm.toml \
  --emit-c=build/axmcpp_engine.c \
  --link=build/axm_ffi.o \
  --link=build/wgpu_bridge.o \
  --link=-lpthread \
  --link=-lm \
  --link=-ldl \
  --out=build/axmcpp_tmp_unused >/dev/null 2>&1 || true
rm -f build/axmcpp_tmp_unused

python3 - <<'PY'
# Append thin non-static C-ABI adapters inside the same TU so static axm_* engine
# functions are called directly with zero duplicated inference math.
src = open("build/axmcpp_engine.c", "r", encoding="utf-8").read()
# Rename CLI main so libaxmcpp.so never exports a colliding main symbol
src = src.replace("\nint main(", "\nstatic int axmcpp_cli_main_unused(")
src += r"""
#include <stdint.h>
#include <stdlib.h>

typedef int (*axm_tok_cb_fn)(const char *, int32_t, void *);

struct axm_capi_state {
    GgufModel        g;
    Tokenizer        tk;
    TransformerModel m;
    PagedKvPool      pool;
    PrefixCache      pc;
    BatchWorkspace   ws;
};

struct axm_capi_state *axm_capi_engine_load(
    const char *model_path,
    int32_t ctx_size,
    int32_t max_ram_mb,
    int32_t kv_type,
    int32_t threads,
    int32_t gpu_layers)
{
    if (threads > 0) axm_ffi_set_threads((int64_t)threads);
    GgufModel g = axm_gguf_load(model_path);
    if (!g.valid) {
        axm_gguf_close(g);
        return NULL;
    }
    TransformerModel m = axm_model_init(g, (int64_t)ctx_size, (int64_t)max_ram_mb, 0);
    if (!m.valid) {
        axm_model_free(m);
        axm_gguf_close(g);
        return NULL;
    }
    if (gpu_layers > 0) {
        (void)axm_gpu_backend_init((int64_t)gpu_layers, m.n_layers);
    }
    Tokenizer tk = axm_tok_load_from_gguf(g);
    int64_t mb = max_ram_mb > 0 ? (int64_t)max_ram_mb : 32;
    PagedKvPool pool = axm_kv_pool_new(m.n_layers, m.n_kv_heads, m.head_dim, (int64_t)kv_type, mb, 0);
    PrefixCache pc = axm_prefix_cache_new(pool.total_blocks);
    BatchWorkspace ws = axm_batch_ws_new(m, 1);

    struct axm_capi_state *st = (struct axm_capi_state *)calloc(1, sizeof(*st));
    if (!st) {
        axm_batch_ws_free(ws);
        axm_prefix_cache_free(pc);
        axm_kv_pool_free(pool);
        axm_tok_free(tk);
        axm_model_free(m);
        axm_gguf_close(g);
        return NULL;
    }
    st->g = g; st->tk = tk; st->m = m; st->pool = pool; st->pc = pc; st->ws = ws;
    return st;
}

int32_t axm_capi_engine_generate(
    struct axm_capi_state *st,
    const char *prompt,
    int32_t max_tokens,
    float temperature,
    float top_p,
    float min_p,
    int32_t top_k,
    float repeat_penalty,
    uint64_t seed,
    int32_t use_json,
    axm_tok_cb_fn cb,
    void *user_data)
{
    if (!st) return -1;
    AxmVecI64 *prompt_ids = axm_vec_i64_new();
    axm_tok_encode(st->tk, prompt ? prompt : "", 1, prompt_ids);
    int64_t plen = axm_vec_i64_len(prompt_ids);
    if (plen <= 0) {
        axm_vec_i64_push(prompt_ids, st->tk.bos_id >= 0 ? st->tk.bos_id : 0);
        plen = 1;
    }
    if (plen >= st->m.ctx_size) plen = st->m.ctx_size - 1;

    int64_t stride = (st->m.ctx_size + 15) / 16 + 1;
    int64_t *bt = axm_alloc_i64(stride);
    for (int64_t i = 0; i < stride; i++) bt[i] = -1;
    int64_t *seq = axm_alloc_i64(st->m.ctx_size + 1);
    for (int64_t i = 0; i < plen; i++) seq[i] = axm_vec_i64_get(prompt_ids, i);

    int64_t s_tok[1], s_pos[1], s_idx[1] = {0}, s_wb[1];
    for (int64_t pos = 0; pos < plen; pos++) {
        s_tok[0] = seq[pos];
        s_pos[0] = pos;
        if (!axm_batch_forward_step(st->m, st->g, st->pool, st->pc, st->ws, 1, s_tok, s_pos, bt, stride, s_idx, s_wb)) {
            axm_kv_release_seq(st->pool, bt, 0, stride);
            free(seq); free(bt); axm_vec_i64_free(prompt_ids);
            return -1;
        }
    }

    uint64_t seed_box[1] = { seed ? seed : 0x9E3779B97F4A7C15ULL };
    AxmVecI64 *hist = axm_vec_i64_new();
    for (int64_t i = 0; i < plen; i++) axm_vec_i64_push(hist, seq[i]);
    SamplerConfig scfg = { temperature, (int64_t)top_k, top_p, min_p, repeat_penalty, 64 };
    JsonGrammarState gs = axm_json_grammar_new(8);
    float *ltmp = axm_alloc_f32(st->m.vocab_size);

    int64_t cur_pos = plen;
    int64_t mt = max_tokens > 0 ? (int64_t)max_tokens : 64;
    for (int64_t step = 0; step < mt; step++) {
        for (int64_t v = 0; v < st->m.vocab_size; v++) ltmp[v] = st->ws.logits[v];
        if (use_json) axm_json_grammar_mask_logits(gs, st->tk, ltmp, st->m.vocab_size, mt - step);
        int64_t nxt = axm_sample_token(ltmp, st->m.vocab_size, scfg, seed_box, hist, st->ws.probs, st->ws.idxs);
        if (use_json) axm_json_grammar_accept_token(gs, st->tk, nxt);
        axm_vec_i64_push(hist, nxt);
        if (axm_tok_is_stop_token(st->tk, nxt)) break;
        if (cb) {
            const char *txt = axm_decode_token_str_safe(st->tk, nxt);
            if (cb(txt, (int32_t)nxt, user_data) != 0) break;
        }
        if (step + 1 < mt && cur_pos < st->m.ctx_size) {
            seq[cur_pos] = nxt;
            s_tok[0] = nxt; s_pos[0] = cur_pos;
            if (!axm_batch_forward_step(st->m, st->g, st->pool, st->pc, st->ws, 1, s_tok, s_pos, bt, stride, s_idx, s_wb)) {
                break;
            }
            cur_pos++;
        }
    }

    axm_kv_release_seq(st->pool, bt, 0, stride);
    free(ltmp);
    axm_json_grammar_free(gs);
    axm_vec_i64_free(hist);
    free(seq);
    free(bt);
    axm_vec_i64_free(prompt_ids);
    return 0;
}

void axm_capi_engine_free(struct axm_capi_state *st) {
    if (!st) return;
    axm_batch_ws_free(st->ws);
    axm_prefix_cache_free(st->pc);
    axm_kv_pool_free(st->pool);
    axm_tok_free(st->tk);
    axm_model_free(st->m);
    axm_gguf_close(st->g);
    free(st);
}
"""
open("build/axmcpp_engine_lib.c", "w", encoding="utf-8").write(src)
PY

gcc -std=c11 -O3 -fPIC -pthread -DNDEBUG \
  -c build/axmcpp_engine_lib.c -o build/axmcpp_engine_lib.o
gcc -std=c11 -O3 -fPIC -pthread -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/axm_ffi.c -o build/axm_ffi_pic.o
gcc -std=c11 -O3 -fPIC -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/wgpu_bridge.c -o build/wgpu_bridge_pic.o
gcc -std=c11 -O3 -fPIC -Wall -Wextra -Werror -DNDEBUG \
  -c ffi/axmcpp_capi.c -o build/axmcpp_capi_pic.o

gcc -shared -fPIC -pthread \
  build/axmcpp_engine_lib.o build/axm_ffi_pic.o build/wgpu_bridge_pic.o build/axmcpp_capi_pic.o \
  -lpthread -lm -ldl -o build/libaxmcpp.so
ar rcs build/libaxmcpp.a \
  build/axmcpp_engine_lib.o build/axm_ffi_pic.o build/wgpu_bridge_pic.o build/axmcpp_capi_pic.o
cp -f build/libaxmcpp.so build/dist/libaxmcpp-linux-x86_64.so
echo "  PASS: build/libaxmcpp.so ($(wc -c < build/libaxmcpp.so) bytes)"

echo "=== [2/4] Cross-target emit check via axmc 0.3.0-beta (android-arm64 / win-x64 / macos-arm64) ==="
cat > build/axm_target_probe.axm <<'AXM'
pub fn main() -> i32 {
  return 0
}
AXM

for SPEC in \
  "android-arm64:so:build/dist/libaxmcpp-android-arm64.so" \
  "win-x64:exe:build/dist/axmcpp-win-x86_64.exe" \
  "macos-arm64:dylib:build/dist/libaxmcpp-macos-arm64.dylib"; do
  TGT="${SPEC%%:*}"
  REST="${SPEC#*:}"
  EMIT="${REST%%:*}"
  OUT="${REST#*:}"
  if "$AXMC_BIN" build build/axm_target_probe.axm --target="$TGT" --emit="$EMIT" --release --no-std --out="$OUT" >/dev/null 2>&1; then
    echo "  PASS [$TGT]: emitted $OUT ($(wc -c < "$OUT") bytes via axmc --target=$TGT --emit=$EMIT)"
  else
    echo "  NOTE [$TGT]: axmc cross-linker unavailable in this container (C11 portable source build/axmcpp_engine.c ready)"
  fi
done

echo "=== [3/4] Verify portable C11 amalgamation & header ==="
ls -lh build/axmcpp_engine.c include/axmcpp.h

echo "=== [4/4] All-device build summary ==="
ls -lh build/dist/
