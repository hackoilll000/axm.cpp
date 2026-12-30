/*
 * AXM.cpp Production C-ABI Bridge (Apache-2.0)
 * Wraps the compiled Pure AXM-LANG engine (src/ modules) behind include/axmcpp.h
 * with zero duplicated inference math.
 */
#define AXMCPP_BUILDING_DLL 1
#define _POSIX_C_SOURCE 200809L

#include "../include/axmcpp.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Implemented by AXM.cpp's pure-AXM engine translation unit compiled with -DAXMCPP_AS_LIB */
typedef struct axm_capi_state axm_capi_state_t;
extern axm_capi_state_t *axm_capi_engine_load(
    const char *model_path,
    int32_t ctx_size,
    int32_t max_ram_mb,
    int32_t kv_type,
    int32_t threads,
    int32_t gpu_layers);
extern int32_t axm_capi_engine_generate(
    axm_capi_state_t *state,
    const char *prompt,
    int32_t max_tokens,
    float temperature,
    float top_p,
    float min_p,
    int32_t top_k,
    float repeat_penalty,
    uint64_t seed,
    int32_t use_json,
    axmcpp_token_cb cb,
    void *user_data);
extern void axm_capi_engine_free(axm_capi_state_t *state);

struct axmcpp_ctx {
    axm_capi_state_t *engine;
    axmcpp_params_t   params;
};

static char g_last_err[512] = "";

static void set_err(const char *msg) {
    if (!msg) {
        g_last_err[0] = '\0';
        return;
    }
    snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
}

AXMCPP_API const char *axmcpp_last_error(void) {
    return g_last_err;
}

AXMCPP_API axmcpp_ctx_t *axmcpp_load(const char *model_path, const axmcpp_params_t *params) {
    if (!model_path || !model_path[0]) {
        set_err("axmcpp_load: model_path is NULL or empty");
        return NULL;
    }

    axmcpp_params_t p;
    memset(&p, 0, sizeof(p));
    if (params) {
        p = *params;
    }
    if (p.max_tokens <= 0) p.max_tokens = 64;
    if (p.max_ram_mb <= 0) p.max_ram_mb = 32;
    if (p.top_k <= 0) p.top_k = 40;
    if (p.top_p <= 0.0f) p.top_p = 0.95f;
    if (p.min_p < 0.0f) p.min_p = 0.05f;
    if (p.repeat_penalty <= 0.0f) p.repeat_penalty = 1.0f;
    if (p.seed == 0) p.seed = 42ULL;

    axm_capi_state_t *eng = axm_capi_engine_load(
        model_path, p.ctx_size, p.max_ram_mb, p.kv_type, p.threads, p.gpu_layers);
    if (!eng) {
        set_err("axmcpp_load: failed to open or initialize GGUF model");
        return NULL;
    }

    axmcpp_ctx_t *ctx = (axmcpp_ctx_t *)calloc(1, sizeof(axmcpp_ctx_t));
    if (!ctx) {
        axm_capi_engine_free(eng);
        set_err("axmcpp_load: out of memory");
        return NULL;
    }
    ctx->engine = eng;
    ctx->params = p;
    set_err("");
    return ctx;
}

AXMCPP_API int axmcpp_generate(axmcpp_ctx_t *ctx, const char *prompt, axmcpp_token_cb cb, void *user_data) {
    if (!ctx || !ctx->engine) {
        set_err("axmcpp_generate: invalid context");
        return -1;
    }
    if (!prompt) prompt = "";

    int32_t rc = axm_capi_engine_generate(
        ctx->engine,
        prompt,
        ctx->params.max_tokens,
        ctx->params.temperature,
        ctx->params.top_p,
        ctx->params.min_p,
        ctx->params.top_k,
        ctx->params.repeat_penalty,
        ctx->params.seed,
        ctx->params.use_json,
        cb,
        user_data);
    if (rc != 0) {
        set_err("axmcpp_generate: inference failed");
        return (int)rc;
    }
    set_err("");
    return 0;
}

AXMCPP_API void axmcpp_free(axmcpp_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->engine) {
        axm_capi_engine_free(ctx->engine);
        ctx->engine = NULL;
    }
    free(ctx);
}
