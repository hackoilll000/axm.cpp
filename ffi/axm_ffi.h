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

/* Raw unbuffered stdout/stdin & file write for streaming CLI, REPL, and logit dump */
void        axm_ffi_stdout_byte(int64_t b);
void        axm_ffi_stdout_bytes(const char *s, int64_t len);
void        axm_ffi_stdout_flush(void);
const char *axm_ffi_stdin_line(void);
int64_t     axm_ffi_write_f32_file(const char *path, const float *data, int64_t count);
void        axm_ffi_set_threads(int64_t n);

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

#ifdef __cplusplus
}
#endif

#endif /* AXM_FFI_H */
