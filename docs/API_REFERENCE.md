# API Reference

## OpenAI-Compatible HTTP / SSE Server (`axmcpp serve`)

Start the native TCP server:

```bash
axmcpp serve -m model.gguf --host 127.0.0.1 --port 8080 --agents 16 --kv-type fp8
```

### `GET /health`

```json
{
  "status": "ok",
  "model": "axmcpp-tiny-llama",
  "agents_max": 16,
  "prefix_cache_enabled": true,
  "prefix_blocks_hit": 0
}
```

### `GET /v1/models`

```json
{
  "object": "list",
  "data": [
    { "id": "axmcpp-tiny-llama", "object": "model", "owned_by": "axmcpp" }
  ]
}
```

### `POST /v1/completions`

Request JSON fields: `prompt`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream` (`true|false`), `response_format` (`{"type":"json_object"}`).

- When `stream: false`: returns standard `text_completion` JSON with `choices[0].text` and `usage`.
- When `stream: true`: returns `Content-Type: text/event-stream` emitting `data: {...}\n\n` chunks and terminating with `data: [DONE]\n\n`.

### `POST /v1/chat/completions`

Request JSON fields: `messages` (`[{"role":"user","content":"..."}]`), `max_tokens`, `temperature`, `top_p`, `seed`, `stream` (`true|false`), `response_format` (`{"type":"json_object"}`).

- Formats messages according to the model architecture (`llama`, `qwen2`/`qwen3`, `gemma`).
- When `response_format.type == "json_object"`, applies the RFC 8259 JSON state-machine logit masker (`src/grammar.axm`).
- Reuses the persistent Paged KV-Cache and automatic `XXH64` Prefix Cache across requests.
- Supports `CORS` preflight (`OPTIONS`) and clean `SIGTERM` / `SIGINT` shutdown.

---

## Stable C-ABI (`include/axmcpp.h`)

### Types

```c
typedef struct axmcpp_ctx axmcpp_ctx_t;

typedef int (*axmcpp_token_cb)(const char *token_text, int32_t token_id, void *user_data);

typedef struct axmcpp_params {
    int32_t  ctx_size;       /* 0 = model metadata context_length */
    int32_t  max_tokens;     /* default 64 if <= 0 */
    int32_t  threads;        /* 0 = auto */
    int32_t  max_ram_mb;     /* 0 = default 32 MB KV pool */
    int32_t  kv_type;        /* 0 = f16, 1 = q8_0, 2 = fp8 */
    int32_t  top_k;          /* default 40 if <= 0 */
    float    temperature;    /* <= 0 = greedy deterministic */
    float    top_p;          /* default 0.95 if <= 0 */
    float    min_p;          /* default 0.05 if < 0 */
    float    repeat_penalty; /* default 1.0 if <= 0 */
    uint64_t seed;           /* deterministic SplitMix64 seed */
    int32_t  use_json;       /* 1 = enforce strict JSON grammar */
    int32_t  gpu_layers;     /* > 0 attempts dynamic WebGPU offload */
} axmcpp_params_t;
```

### Functions

| Function | Description |
| :--- | :--- |
| `axmcpp_ctx_t *axmcpp_load(const char *model_path, const axmcpp_params_t *params)` | Zero-copy `mmap` load and KV pool initialization. Returns `NULL` on failure. |
| `int axmcpp_generate(axmcpp_ctx_t *ctx, const char *prompt, axmcpp_token_cb cb, void *user_data)` | Generates tokens for `prompt`, invoking `cb` per emitted token. Return non-zero from `cb` to stop early. Returns `0` on success. |
| `void axmcpp_free(axmcpp_ctx_t *ctx)` | Frees model mapping, paged KV pool, prefix cache, and context state. |
| `const char *axmcpp_last_error(void)` | Returns last error string (never `NULL`). |
