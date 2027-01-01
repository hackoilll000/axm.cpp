#ifndef AXM_FFI_H
#define AXM_FFI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal OS mmap shim (fstat + MAP_PRIVATE + PROT_READ + MAP_FAILED check) */
uint8_t *axm_ffi_mmap_ro(const char *path);
int64_t  axm_ffi_file_size(const char *path);
int64_t  axm_ffi_munmap(uint8_t *ptr, int64_t len);

/* libm transcendentals absent from axmc 0.3.0-beta builtins */
float axm_ffi_expf(float x);
float axm_ffi_logf(float x);
float axm_ffi_sinf(float x);
float axm_ffi_cosf(float x);
float axm_ffi_tanhf(float x);
float axm_ffi_powf(float a, float b);
float axm_ffi_sqrtf(float x);

/* Exact IEEE-754 bit reinterpretation absent from axmc 0.3.0-beta */
float    axm_ffi_bits_to_f32(uint64_t bits);
uint64_t axm_ffi_f32_to_bits(float x);
double   axm_ffi_bits_to_f64(uint64_t bits);

/* Byte-level buffer/string glue absent from axmc 0.3.0-beta */
const char *axm_ffi_bytes_to_str(const uint8_t *buf, int64_t off, int64_t len);
int64_t     axm_ffi_bytes_eq_str(const uint8_t *buf, int64_t off, int64_t len, const char *s);
int64_t     axm_ffi_str_byte_at(const char *s, int64_t idx);
const char *axm_ffi_byte_to_str(int64_t b);
double      axm_ffi_str_to_f64(const char *s);
const char *axm_ffi_f64_to_str(double v);
const char *axm_ffi_f64_to_sci(double v);

/* Raw unbuffered stdout/stdin, buffer zeroing, & thread control */
void        axm_ffi_stdout_byte(int64_t b);
void        axm_ffi_stdout_bytes(const char *s, int64_t len);
void        axm_ffi_stdout_flush(void);
const char *axm_ffi_stdin_line(void);
int64_t     axm_ffi_write_f32_file(const char *path, const float *data, int64_t count);
void        axm_ffi_zero_u8(uint8_t *buf, int64_t off, int64_t len);
void        axm_ffi_zero_f32(float *buf, int64_t len);
int64_t     axm_ffi_detect_threads(void);
int64_t     axm_ffi_thread_count(void);
void        axm_ffi_set_threads(int64_t n);

/* Hardware-accelerated GGML quantization, dequant, GEMV & batched GEMM kernels (v0.5.0) */
void  axm_ffi_dequant_row(const uint8_t *buf, int64_t off, int64_t tid, float *out, int64_t n);
float axm_ffi_vec_dot_quant_f32(const uint8_t *buf, int64_t off, int64_t tid, const float *x, int64_t x_off, int64_t n);
void  axm_ffi_matvec_quant(float *out, const uint8_t *w_buf, int64_t w_off, int64_t tid, int64_t rows, int64_t cols, const float *x);
void  axm_ffi_matmat_quant_batch(float *out_batch, const uint8_t *w_buf, int64_t w_off, int64_t tid, int64_t rows, int64_t cols, const float *x_batch, int64_t n_batch);
void  axm_ffi_matvec_qkv_fused(
    float *q_out, const uint8_t *wq, int64_t wq_off, int64_t tq, int64_t rq,
    float *k_out, const uint8_t *wk, int64_t wk_off, int64_t tk, int64_t rk,
    float *v_out, const uint8_t *wv, int64_t wv_off, int64_t tv, int64_t rv,
    int64_t cols, const float *x
);
void  axm_ffi_matvec_gate_up_fused(
    float *g_out, const uint8_t *wg, int64_t wg_off, int64_t tg,
    float *u_out, const uint8_t *wu, int64_t wu_off, int64_t tu,
    int64_t rows, int64_t cols, const float *x
);
void    axm_ffi_swiglu_fast(float *out, const float *gate, const float *up, int64_t n);
int64_t axm_ffi_argmax_f32(const float *logits, int64_t n);
void    axm_ffi_rope_apply_table(
    float *x, int64_t x_off, int64_t n_heads, int64_t head_dim, int64_t rope_dim,
    const float *cos_tab, const float *sin_tab, int64_t neox_mode
);
int64_t     axm_ffi_test_dequant_all(void);
const char *axm_ffi_simd_caps(void);

/* Persistent SSD Prefix KV-Cache (atomic write-rename, mode 0600, model_fp + kv_type validation) */
uint64_t axm_ffi_model_fingerprint(const uint8_t *buf, int64_t file_size, int64_t data_offset);
int64_t  axm_ffi_mkdir_p(const char *path);
int64_t  axm_ffi_kv_block_save(
    const char *dir,
    uint64_t hash,
    uint64_t model_fp,
    int64_t kv_type,
    int64_t n_layers,
    int64_t n_kv_heads,
    int64_t head_dim,
    const int64_t *tokens16,
    const uint8_t *pool_k,
    const uint8_t *pool_v,
    int64_t bid,
    int64_t half_page_bytes
);
/* Returns 0 on verified HIT, -1 on miss/error (and zeroes destination page on failure). */
int64_t  axm_ffi_kv_block_load(
    const char *dir,
    uint64_t hash,
    uint64_t model_fp,
    int64_t kv_type,
    int64_t n_layers,
    int64_t n_kv_heads,
    int64_t head_dim,
    const int64_t *expected_tokens16,
    uint8_t *pool_k,
    uint8_t *pool_v,
    int64_t bid,
    int64_t half_page_bytes
);

/* Minimal POSIX TCP socket & signal shim for zero-dependency HTTP/SSE server */
void        axm_ffi_signal_setup(void);
int64_t     axm_ffi_should_stop(void);
int64_t     axm_ffi_tcp_listen(const char *host, int64_t port);
int64_t     axm_ffi_tcp_accept(int64_t listen_fd);
const char *axm_ffi_tcp_read_http(int64_t fd);
int64_t     axm_ffi_tcp_write_str(int64_t fd, const char *s, int64_t len);
void        axm_ffi_tcp_close(int64_t fd);

/* Decoupled dynamic WebGPU bridge (ffi/wgpu_bridge.c) */
int64_t     axm_ffi_wgpu_init(int64_t requested_layers, int64_t total_layers);
int64_t     axm_ffi_wgpu_is_ready(void);
int64_t     axm_ffi_wgpu_active_layers(void);
const char *axm_ffi_wgpu_status(void);
int64_t     axm_ffi_wgpu_dispatch_layer(int64_t layer_idx, int64_t dim, int64_t hidden_dim);
void        axm_ffi_wgpu_shutdown(void);

/* v0.6.0: Q4_0 KV-cache kernels, low-RAM madvise streaming, & audit-grade bench helpers */
void    axm_ffi_kv_q4_0_quant(uint8_t *dst, int64_t dst_off, const float *src, int64_t src_off, int64_t head_dim);
float   axm_ffi_kv_q4_0_dot(const uint8_t *src_buf, int64_t src_off, const float *q_vec, int64_t q_off, int64_t head_dim);
void    axm_ffi_kv_q4_0_accum(const uint8_t *src_buf, int64_t src_off, float weight, float *out_vec, int64_t head_dim);
int64_t axm_ffi_test_kv_q4_0(void);

void    axm_ffi_madvise_range(const uint8_t *buf, int64_t off, int64_t len, int64_t mode);

int64_t     axm_ffi_now_ns(void);
double      axm_ffi_peak_rss_mb(void);
const char *axm_ffi_cpu_name(void);
const char *axm_ffi_sha256_prefix(const char *path);
const char *axm_ffi_version_str(void);
const char *axm_ffi_git_sha(void);
int64_t     axm_ffi_self_size_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* AXM_FFI_H */
