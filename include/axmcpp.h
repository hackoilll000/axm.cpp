#ifndef AXMCPP_H
#define AXMCPP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(AXMCPP_BUILDING_DLL)
    #define AXMCPP_API __declspec(dllexport)
  #else
    #define AXMCPP_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define AXMCPP_API __attribute__((visibility("default")))
#else
  #define AXMCPP_API
#endif

/** Opaque inference engine context handle. */
typedef struct axmcpp_ctx axmcpp_ctx_t;

/** Streaming token callback. Return non-zero to stop generation early. */
typedef int (*axmcpp_token_cb)(const char *token_text, int32_t token_id, void *user_data);

/** Load and generation parameters (zero-initialized defaults are valid). */
typedef struct axmcpp_params {
    int32_t  ctx_size;       /* 0 = use model metadata context_length */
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
    int32_t  gpu_layers;     /* > 0 attempts dynamic WebGPU offload (auto fallback) */
} axmcpp_params_t;

/** Load a GGUF v2/v3 model via zero-copy mmap and initialize the paged KV cache. */
AXMCPP_API axmcpp_ctx_t *axmcpp_load(const char *model_path, const axmcpp_params_t *params);

/** Generate tokens for `prompt`, invoking `cb` for each emitted token. Returns 0 on success. */
AXMCPP_API int axmcpp_generate(axmcpp_ctx_t *ctx, const char *prompt, axmcpp_token_cb cb, void *user_data);

/** Release all model mappings, KV cache pools, and context memory. */
AXMCPP_API void axmcpp_free(axmcpp_ctx_t *ctx);

/** Return the last error message on the current thread (never NULL). */
AXMCPP_API const char *axmcpp_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* AXMCPP_H */
