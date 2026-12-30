/*
 * AXM.cpp v0.4.0 C11 FFI Shim (Apache-2.0)
 * - Minimal OS mmap, libm transcendentals, IEEE-754 bit casts, streaming stdio, TCP
 * - Hardware-accelerated AVX-512 / AVX2 / F16C / FMA / ARM NEON GGML kernels
 *   (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, BF16)
 * - Quantize-once Q8_0/Q8_K activation + OpenMP row-parallel GEMV + 4x weight-amortized batched GEMM
 * - Persistent SSD prefix KV-cache (.kvb, mode 0600, atomic write-rename, fingerprint check)
 */
#define _POSIX_C_SOURCE 200809L
#include "axm_ffi.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__) || defined(__AVX512F__) || defined(__F16C__) || defined(__FMA__)
#include <immintrin.h>
#endif
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* --- OS mmap / libm / bit-cast / stdio helpers --- */

int64_t axm_ffi_file_size(const char *path) {
    if (!path || !path[0]) return -1;
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    if (!S_ISREG(st.st_mode)) return -1;
    return (int64_t)st.st_size;
}

uint8_t *axm_ffi_mmap_ro(const char *path) {
    if (!path || !path[0]) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
#ifdef MADV_SEQUENTIAL
    madvise(p, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
    return (uint8_t *)p;
}

int64_t axm_ffi_munmap(uint8_t *ptr, int64_t len) {
    if (!ptr || len <= 0) return 0;
    return (int64_t)munmap((void *)ptr, (size_t)len);
}

float axm_ffi_expf(float x) { return expf(x); }
float axm_ffi_logf(float x) { return logf(x); }
float axm_ffi_sinf(float x) { return sinf(x); }
float axm_ffi_cosf(float x) { return cosf(x); }
float axm_ffi_tanhf(float x) { return tanhf(x); }
float axm_ffi_powf(float a, float b) { return powf(a, b); }
float axm_ffi_sqrtf(float x) { return sqrtf(x); }

float axm_ffi_bits_to_f32(uint64_t bits) {
    uint32_t u = (uint32_t)(bits & 0xFFFFFFFFULL);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint64_t axm_ffi_f32_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return (uint64_t)u;
}

double axm_ffi_bits_to_f64(uint64_t bits) {
    double d = 0.0;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

const char *axm_ffi_bytes_to_str(const uint8_t *buf, int64_t off, int64_t len) {
    if (!buf || off < 0 || len < 0) return "";
    if (len == 0) return "";
    char *out = (char *)malloc((size_t)len + 1);
    if (!out) return "";
    memcpy(out, buf + off, (size_t)len);
    out[len] = '\0';
    return out;
}

int64_t axm_ffi_bytes_eq_str(const uint8_t *buf, int64_t off, int64_t len, const char *s) {
    if (!buf || !s || off < 0 || len < 0) return 0;
    size_t slen = strlen(s);
    if ((size_t)len != slen) return 0;
    if (len == 0) return 1;
    return memcmp(buf + off, s, slen) == 0 ? 1 : 0;
}

int64_t axm_ffi_str_byte_at(const char *s, int64_t idx) {
    if (!s || idx < 0) return 0;
    return (int64_t)(unsigned char)s[idx];
}

const char *axm_ffi_byte_to_str(int64_t b) {
    char *out = (char *)malloc(2);
    if (!out) return "";
    out[0] = (char)(unsigned char)(b & 0xFF);
    out[1] = '\0';
    return out;
}

double axm_ffi_str_to_f64(const char *s) {
    if (!s || !s[0]) return 0.0;
    return strtod(s, NULL);
}

const char *axm_ffi_f64_to_str(double v) {
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.6f", v);
    if (n < 0) return "0";
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) return "0";
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

const char *axm_ffi_f64_to_sci(double v) {
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.6e", v);
    if (n < 0) return "0";
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) return "0";
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

void axm_ffi_stdout_byte(int64_t b) {
    unsigned char ch = (unsigned char)(b & 0xFF);
    (void)fwrite(&ch, 1, 1, stdout);
}

void axm_ffi_stdout_bytes(const char *s, int64_t len) {
    if (!s || len <= 0) return;
    (void)fwrite(s, 1, (size_t)len, stdout);
}

void axm_ffi_stdout_flush(void) {
    (void)fflush(stdout);
}

const char *axm_ffi_stdin_line(void) {
    static char line[16384];
    if (!fgets(line, (int)sizeof(line), stdin)) {
        return NULL;
    }
    size_t n = strlen(line);
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) {
        line[--n] = '\0';
    }
    char *out = (char *)malloc(n + 1);
    if (!out) return "";
    memcpy(out, line, n + 1);
    return out;
}

int64_t axm_ffi_write_f32_file(const char *path, const float *data, int64_t count) {
    if (!path || !data || count <= 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(data, sizeof(float), (size_t)count, f);
    fclose(f);
    return (w == (size_t)count) ? 0 : -1;
}

void axm_ffi_set_threads(int64_t n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads((int)n);
#else
    (void)n;
#endif
}

const char *axm_ffi_simd_caps(void) {
#if defined(__AVX512F__) && defined(__AVX2__)
    return "AVX-512F+AVX2+FMA+F16C";
#elif defined(__AVX2__)
    return "AVX2+FMA+F16C";
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "NEON+DOTPROD";
#elif defined(__ARM_NEON)
    return "NEON";
#else
    return "SCALAR-C11";
#endif
}

/* ============================================================================
 * GGML Block Layouts, FP16/BF16, Quantize-Once & AVX2/AVX-512/NEON Kernels
 * ============================================================================ */

static inline uint16_t ld_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t ld_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline float ld_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFU;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xFFU << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

static inline uint16_t f32_to_fp16(float x) {
#if defined(__F16C__)
    return (uint16_t)_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000U;
    int32_t fexp = (int32_t)((f >> 23) & 0xFFU);
    uint32_t fmant = f & 0x7FFFFFU;
    if (fexp == 255) return (uint16_t)(sign | (fmant ? 0x7E00U : 0x7C00U));
    int32_t exp16 = fexp - 112;
    if (exp16 >= 31) return (uint16_t)(sign | 0x7C00U);
    if (exp16 <= 0) {
        if (exp16 < -10) return (uint16_t)sign;
        uint32_t m = fmant | 0x800000U;
        uint32_t shift = (uint32_t)(14 - exp16);
        return (uint16_t)(sign | ((m + (1U << (shift - 1U))) >> shift));
    }
    uint32_t h = sign | ((uint32_t)exp16 << 10) | (fmant >> 13);
    uint32_t rem = fmant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) h++;
    return (uint16_t)(h & 0xFFFFU);
#endif
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63);
        *m = (uint8_t)(q[j + 4] & 63);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

static inline void unpack_q3k_scales(const uint8_t *raw12, int8_t out16[16]) {
    uint32_t aux[4];
    aux[0] = ld_u32(raw12 + 0);
    aux[1] = ld_u32(raw12 + 4);
    aux[2] = ld_u32(raw12 + 8);
    aux[3] = 0;
    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0f0f0f0fU;
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(out16, aux, 16);
}

static inline int64_t c_quant_row_bytes(int64_t tid, int64_t cols) {
    switch (tid) {
        case 0:  return cols * 4;           /* F32  */
        case 1:  return cols * 2;           /* F16  */
        case 2:  return (cols / 32) * 18;   /* Q4_0 */
        case 3:  return (cols / 32) * 20;   /* Q4_1 */
        case 6:  return (cols / 32) * 22;   /* Q5_0 */
        case 7:  return (cols / 32) * 24;   /* Q5_1 */
        case 8:  return (cols / 32) * 34;   /* Q8_0 */
        case 10: return (cols / 256) * 84;  /* Q2_K */
        case 11: return (cols / 256) * 110; /* Q3_K */
        case 12: return (cols / 256) * 144; /* Q4_K */
        case 13: return (cols / 256) * 176; /* Q5_K */
        case 14: return (cols / 256) * 210; /* Q6_K */
        case 30: return cols * 2;           /* BF16 */
        default: return 0;
    }
}

/* Exact dequantization of one row for all 13 supported GGML types */
void axm_ffi_dequant_row(const uint8_t *buf, int64_t off, int64_t tid, float *out, int64_t n) {
    const uint8_t *src = buf + off;
    if (tid == 0) {
        memcpy(out, src, (size_t)n * 4);
        return;
    }
    if (tid == 1) {
        for (int64_t i = 0; i < n; i++) out[i] = fp16_to_f32(ld_u16(src + i * 2));
        return;
    }
    if (tid == 30) {
        for (int64_t i = 0; i < n; i++) out[i] = bf16_to_f32(ld_u16(src + i * 2));
        return;
    }
    if (tid == 2) {
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 18;
            float d = fp16_to_f32(ld_u16(bp));
            const uint8_t *qs = bp + 2;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
            }
        }
        return;
    }
    if (tid == 3) {
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 20;
            float d = fp16_to_f32(ld_u16(bp));
            float m = fp16_to_f32(ld_u16(bp + 2));
            const uint8_t *qs = bp + 4;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j]      = d * (float)(qs[j] & 0x0F) + m;
                y[j + 16] = d * (float)(qs[j] >> 4)   + m;
            }
        }
        return;
    }
    if (tid == 6) { /* Q5_0: 22B / 32 elems */
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 22;
            float d = fp16_to_f32(ld_u16(bp));
            uint32_t qh = ld_u32(bp + 2);
            const uint8_t *qs = bp + 6;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10U;
                uint32_t xh_1 = ((qh >> (j + 12)))     & 0x10U;
                int q0 = (int)((qs[j] & 0x0FU) | xh_0) - 16;
                int q1 = (int)((qs[j] >> 4)    | xh_1) - 16;
                y[j]      = d * (float)q0;
                y[j + 16] = d * (float)q1;
            }
        }
        return;
    }
    if (tid == 7) { /* Q5_1: 24B / 32 elems */
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 24;
            float d = fp16_to_f32(ld_u16(bp));
            float m = fp16_to_f32(ld_u16(bp + 2));
            uint32_t qh = ld_u32(bp + 4);
            const uint8_t *qs = bp + 8;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10U;
                uint32_t xh_1 = ((qh >> (j + 12)))     & 0x10U;
                int q0 = (int)((qs[j] & 0x0FU) | xh_0);
                int q1 = (int)((qs[j] >> 4)    | xh_1);
                y[j]      = d * (float)q0 + m;
                y[j + 16] = d * (float)q1 + m;
            }
        }
        return;
    }
    if (tid == 8) { /* Q8_0: 34B / 32 elems */
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 34;
            float d = fp16_to_f32(ld_u16(bp));
            const int8_t *qs = (const int8_t *)(bp + 2);
            float *y = out + b * 32;
            for (int j = 0; j < 32; j++) y[j] = d * (float)qs[j];
        }
        return;
    }
    if (tid == 10) { /* Q2_K: 84B / 256 elems */
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 84;
            const uint8_t *scales = bp;
            const uint8_t *qs = bp + 16;
            float d = fp16_to_f32(ld_u16(bp + 80));
            float dmin = fp16_to_f32(ld_u16(bp + 82));
            float *y = out + b * 256;
            int is = 0;
            for (int k = 0; k < 256; k += 128) {
                const uint8_t *q = qs + (k / 4);
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0F);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0F);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
            }
        }
        return;
    }
    if (tid == 11) { /* Q3_K: 110B / 256 elems */
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 110;
            const uint8_t *hm = bp;
            const uint8_t *qs = bp + 32;
            int8_t sc[16];
            unpack_q3k_scales(bp + 96, sc);
            float d_all = fp16_to_f32(ld_u16(bp + 108));
            float *y = out + b * 256;
            int is = 0;
            uint8_t m = 1;
            for (int k = 0; k < 256; k += 128) {
                const uint8_t *q = qs + (k / 4);
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl = d_all * (float)((int)sc[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int qv = (int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                        *y++ = dl * (float)qv;
                    }
                    dl = d_all * (float)((int)sc[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int qv = (int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                        *y++ = dl * (float)qv;
                    }
                    shift += 2;
                    m = (uint8_t)(m << 1);
                }
            }
        }
        return;
    }
    if (tid == 12) { /* Q4_K: 144B / 256 elems */
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 144;
            float d = fp16_to_f32(ld_u16(bp));
            float dmin = fp16_to_f32(ld_u16(bp + 2));
            const uint8_t *scales = bp + 4;
            const uint8_t *qs = bp + 16;
            float *y = out + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, mn;
                get_scale_min_k4(is + 0, scales, &sc, &mn);
                float d1 = d * (float)sc, m1 = dmin * (float)mn;
                get_scale_min_k4(is + 1, scales, &sc, &mn);
                float d2 = d * (float)sc, m2 = dmin * (float)mn;
                const uint8_t *q = qs + (j / 2);
                for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4)   - m2;
                is += 2;
            }
        }
        return;
    }
    if (tid == 13) { /* Q5_K: 176B / 256 elems */
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 176;
            float d = fp16_to_f32(ld_u16(bp));
            float dmin = fp16_to_f32(ld_u16(bp + 2));
            const uint8_t *scales = bp + 4;
            const uint8_t *qh = bp + 16;
            const uint8_t *qs = bp + 48;
            float *y = out + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, mn;
                get_scale_min_k4(is + 0, scales, &sc, &mn);
                float d1 = d * (float)sc, m1 = dmin * (float)mn;
                get_scale_min_k4(is + 1, scales, &sc, &mn);
                float d2 = d * (float)sc, m2 = dmin * (float)mn;
                const uint8_t *ql = qs + (j / 2);
                for (int l = 0; l < 32; l++)
                    *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++)
                    *y++ = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                is += 2;
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
        }
        return;
    }
    if (tid == 14) { /* Q6_K: 210B / 256 elems */
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 210;
            const uint8_t *ql_base = bp;
            const uint8_t *qh_base = bp + 128;
            const int8_t *sc_base = (const int8_t *)(bp + 192);
            float d = fp16_to_f32(ld_u16(bp + 208));
            float *y = out + b * 256;
            for (int chunk = 0; chunk < 2; chunk++) {
                float *yo = y + chunk * 128;
                const uint8_t *ql = ql_base + chunk * 64;
                const uint8_t *qh = qh_base + chunk * 32;
                const int8_t *sc = sc_base + chunk * 8;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    yo[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                    yo[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    yo[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    yo[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
            }
        }
        return;
    }
}

/* Quantized activation blocks for zero-malloc quantize-once SIMD dot products */
typedef struct {
    float d;
    int16_t sum;
    int8_t qs[32];
} axm_q8_0_blk;

typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
} axm_q8_K_blk;

static inline void quantize_row_q8_0(const float *x, axm_q8_0_blk *y, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        int16_t s = 0;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] * id;
            int q = (int)lrintf(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[b].qs[j] = (int8_t)q;
            s = (int16_t)(s + q);
        }
        y[b].sum = s;
    }
}

static inline void quantize_row_q8_K(const float *x, axm_q8_K_blk *y, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float v = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (v > amax) amax = v;
        }
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            memset(y[b].qs, 0, 256);
            memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        float d = amax / 127.0f;
        float id = 127.0f / amax;
        y[b].d = d;
        for (int g = 0; g < 16; g++) {
            int16_t s = 0;
            for (int l = 0; l < 16; l++) {
                int idx = g * 16 + l;
                int q = (int)lrintf(xb[idx] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                y[b].qs[idx] = (int8_t)q;
                s = (int16_t)(s + q);
            }
            y[b].bsums[g] = s;
        }
    }
}

#if defined(__AVX2__)
static inline float hsum_f32_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

static inline int32_t hsum_i32_8(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

static inline int32_t dot_u8_s8_32_avx2(__m256i u, __m256i s) {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum_i32_8(p32);
}

static inline int32_t dot_u8_s8_16_avx2(__m128i u, __m128i s) {
    __m128i p16 = _mm_maddubs_epi16(u, s);
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(1, 0, 3, 2)));
    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(p32);
}
#endif

static inline float vec_dot_f32_f32_fast(const float *w, const float *x, int64_t n) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i),      _mm512_loadu_ps(x + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), _mm512_loadu_ps(x + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum_f32_8(acc0);
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) acc = vfmaq_f32(acc, vld1q_f32(w + i), vld1q_f32(x + i));
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
#else
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += (double)w[i] * (double)x[i];
    return (float)sum;
#endif
}

static inline float vec_dot_f16_f32_fast(const uint8_t *w_raw, const float *x, int64_t n) {
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 acc = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i h16 = _mm256_loadu_si256((const __m256i *)(w_raw + i * 2));
        __m512 wf = _mm512_cvtph_ps(h16);
        acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += fp16_to_f32(ld_u16(w_raw + i * 2)) * x[i];
    return sum;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h8 = _mm_loadu_si128((const __m128i *)(w_raw + i * 2));
        __m256 wf = _mm256_cvtph_ps(h8);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float sum = hsum_f32_8(acc);
    for (; i < n; i++) sum += fp16_to_f32(ld_u16(w_raw + i * 2)) * x[i];
    return sum;
#else
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += (double)fp16_to_f32(ld_u16(w_raw + i * 2)) * (double)x[i];
    return (float)sum;
#endif
}

static inline float vec_dot_bf16_f32_fast(const uint8_t *w_raw, const float *x, int64_t n) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i b16 = _mm256_loadu_si256((const __m256i *)(w_raw + i * 2));
        __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16);
        __m512 wf = _mm512_castsi512_ps(u32);
        acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += bf16_to_f32(ld_u16(w_raw + i * 2)) * x[i];
    return sum;
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i b8 = _mm_loadu_si128((const __m128i *)(w_raw + i * 2));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        __m256 wf = _mm256_castsi256_ps(u32);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float sum = hsum_f32_8(acc);
    for (; i < n; i++) sum += bf16_to_f32(ld_u16(w_raw + i * 2)) * x[i];
    return sum;
#else
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += (double)bf16_to_f32(ld_u16(w_raw + i * 2)) * (double)x[i];
    return (float)sum;
#endif
}

/* Quantized integer SIMD dot products: Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 vs Q8_0 */

static inline float vec_dot_q8_0_q8_0(const uint8_t *w, const axm_q8_0_blk *x, int64_t n) {
    int64_t nb = n / 32;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 34;
        float dw = fp16_to_f32(ld_u16(bp));
        const int8_t *wq = (const int8_t *)(bp + 2);
        int32_t isum = 0;
#if defined(__AVX2__)
        __m256i vw = _mm256_loadu_si256((const __m256i *)wq);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i aw = _mm256_sign_epi8(vw, vw);
        __m256i sx = _mm256_sign_epi8(vx, vw);
        isum = dot_u8_s8_32_avx2(aw, sx);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t vsum = vdupq_n_s32(0);
        vsum = vdotq_s32(vsum, vld1q_s8(wq),      vld1q_s8(x[b].qs));
        vsum = vdotq_s32(vsum, vld1q_s8(wq + 16), vld1q_s8(x[b].qs + 16));
        isum = vaddvq_s32(vsum);
#else
        for (int j = 0; j < 32; j++) isum += (int32_t)wq[j] * (int32_t)x[b].qs[j];
#endif
        acc += dw * x[b].d * (float)isum;
    }
    return acc;
}

static inline float vec_dot_q4_0_q8_0(const uint8_t *w, const axm_q8_0_blk *x, int64_t n) {
    int64_t nb = n / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 18;
        float dw = fp16_to_f32(ld_u16(bp));
        const uint8_t *qs = bp + 2;
        int32_t isum = 0;
#if defined(__AVX2__)
        __m128i qraw = _mm_loadu_si128((const __m128i *)qs);
        __m128i qlo = _mm_and_si128(qraw, m0f);
        __m128i qhi = _mm_and_si128(_mm_srli_epi16(qraw, 4), m0f);
        __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        isum = dot_u8_s8_32_avx2(q32, vx) - 8 * (int32_t)x[b].sum;
#else
        for (int j = 0; j < 16; j++) {
            isum += ((int32_t)(qs[j] & 0x0F) - 8) * (int32_t)x[b].qs[j];
            isum += ((int32_t)(qs[j] >> 4)   - 8) * (int32_t)x[b].qs[j + 16];
        }
#endif
        acc += dw * x[b].d * (float)isum;
    }
    return acc;
}

static inline float vec_dot_q4_1_q8_0(const uint8_t *w, const axm_q8_0_blk *x, int64_t n) {
    int64_t nb = n / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 20;
        float dw = fp16_to_f32(ld_u16(bp));
        float mw = fp16_to_f32(ld_u16(bp + 2));
        const uint8_t *qs = bp + 4;
        int32_t isum = 0;
#if defined(__AVX2__)
        __m128i qraw = _mm_loadu_si128((const __m128i *)qs);
        __m128i qlo = _mm_and_si128(qraw, m0f);
        __m128i qhi = _mm_and_si128(_mm_srli_epi16(qraw, 4), m0f);
        __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        isum = dot_u8_s8_32_avx2(q32, vx);
#else
        for (int j = 0; j < 16; j++) {
            isum += (int32_t)(qs[j] & 0x0F) * (int32_t)x[b].qs[j];
            isum += (int32_t)(qs[j] >> 4)   * (int32_t)x[b].qs[j + 16];
        }
#endif
        acc += (dw * (float)isum + mw * (float)x[b].sum) * x[b].d;
    }
    return acc;
}

static inline float vec_dot_q5_0_q8_0(const uint8_t *w, const axm_q8_0_blk *x, int64_t n) {
    int64_t nb = n / 32;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 22;
        float dw = fp16_to_f32(ld_u16(bp));
        uint32_t qh = ld_u32(bp + 2);
        const uint8_t *qs = bp + 6;
        int32_t isum = 0;
        for (int j = 0; j < 16; j++) {
            uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10U;
            uint32_t xh_1 = ((qh >> (j + 12)))     & 0x10U;
            int q0 = (int)((qs[j] & 0x0FU) | xh_0) - 16;
            int q1 = (int)((qs[j] >> 4)    | xh_1) - 16;
            isum += q0 * (int32_t)x[b].qs[j] + q1 * (int32_t)x[b].qs[j + 16];
        }
        acc += dw * x[b].d * (float)isum;
    }
    return acc;
}

static inline float vec_dot_q5_1_q8_0(const uint8_t *w, const axm_q8_0_blk *x, int64_t n) {
    int64_t nb = n / 32;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 24;
        float dw = fp16_to_f32(ld_u16(bp));
        float mw = fp16_to_f32(ld_u16(bp + 2));
        uint32_t qh = ld_u32(bp + 4);
        const uint8_t *qs = bp + 8;
        int32_t isum = 0;
        for (int j = 0; j < 16; j++) {
            uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10U;
            uint32_t xh_1 = ((qh >> (j + 12)))     & 0x10U;
            int q0 = (int)((qs[j] & 0x0FU) | xh_0);
            int q1 = (int)((qs[j] >> 4)    | xh_1);
            isum += q0 * (int32_t)x[b].qs[j] + q1 * (int32_t)x[b].qs[j + 16];
        }
        acc += (dw * (float)isum + mw * (float)x[b].sum) * x[b].d;
    }
    return acc;
}

/* K-quant SIMD dot products: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K vs Q8_K */

static inline float vec_dot_q2_K_q8_K(const uint8_t *w, const axm_q8_K_blk *x, int64_t n) {
    int64_t nb = n / 256;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 84;
        const uint8_t *scales = bp;
        const uint8_t *qs = bp + 16;
        float d = fp16_to_f32(ld_u16(bp + 80));
        float dmin = fp16_to_f32(ld_u16(bp + 82));
        float xd = x[b].d;
        int32_t sum_ms = 0;
        int32_t sum_qs = 0;
        int is = 0;
        const int8_t *xq = x[b].qs;
        for (int k = 0; k < 256; k += 128) {
            const uint8_t *q = qs + (k / 4);
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = scales[is];
                int32_t s0 = sc & 0x0F, m0 = sc >> 4;
                int32_t d0 = 0;
                for (int l = 0; l < 16; l++) d0 += (int32_t)((q[l] >> shift) & 3) * (int32_t)xq[l];
                sum_qs += s0 * d0;
                sum_ms += m0 * (int32_t)x[b].bsums[is];
                is++; xq += 16;

                sc = scales[is];
                int32_t s1 = sc & 0x0F, m1 = sc >> 4;
                int32_t d1 = 0;
                for (int l = 0; l < 16; l++) d1 += (int32_t)((q[l + 16] >> shift) & 3) * (int32_t)xq[l];
                sum_qs += s1 * d1;
                sum_ms += m1 * (int32_t)x[b].bsums[is];
                is++; xq += 16;
                shift += 2;
            }
        }
        acc += xd * (d * (float)sum_qs - dmin * (float)sum_ms);
    }
    return acc;
}

static inline float vec_dot_q3_K_q8_K(const uint8_t *w, const axm_q8_K_blk *x, int64_t n) {
    int64_t nb = n / 256;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 110;
        const uint8_t *hm = bp;
        const uint8_t *qs = bp + 32;
        int8_t sc[16];
        unpack_q3k_scales(bp + 96, sc);
        float d_all = fp16_to_f32(ld_u16(bp + 108));
        float xd = x[b].d;
        int32_t sum = 0;
        int is = 0;
        uint8_t m = 1;
        const int8_t *xq = x[b].qs;
        for (int k = 0; k < 256; k += 128) {
            const uint8_t *q = qs + (k / 4);
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int32_t ds0 = (int32_t)sc[is++] - 32;
                int32_t d0 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    d0 += qv * (int32_t)xq[l];
                }
                sum += ds0 * d0;
                xq += 16;

                int32_t ds1 = (int32_t)sc[is++] - 32;
                int32_t d1 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = (int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    d1 += qv * (int32_t)xq[l];
                }
                sum += ds1 * d1;
                xq += 16;
                shift += 2;
                m = (uint8_t)(m << 1);
            }
        }
        acc += d_all * xd * (float)sum;
    }
    return acc;
}

static inline float vec_dot_q4_K_q8_K(const uint8_t *w, const axm_q8_K_blk *x, int64_t n) {
    int64_t nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i m0f = _mm256_set1_epi8(0x0F);
#endif
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 144;
        float d = fp16_to_f32(ld_u16(bp));
        float dmin = fp16_to_f32(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qs = bp + 16;
        int32_t sum_q = 0;
        int32_t sum_m = 0;
        for (int g = 0; g < 4; g++) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(2 * g + 0, scales, &sc0, &mn0);
            get_scale_min_k4(2 * g + 1, scales, &sc1, &mn1);
            const uint8_t *qg = qs + g * 32;
            const int8_t *x0 = x[b].qs + g * 64;
            const int8_t *x1 = x0 + 32;
            int32_t p0 = 0, p1 = 0;
#if defined(__AVX2__)
            __m256i vq = _mm256_loadu_si256((const __m256i *)qg);
            __m256i ql = _mm256_and_si256(vq, m0f);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 4), m0f);
            p0 = dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)x0));
            p1 = dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)x1));
#else
            for (int l = 0; l < 32; l++) {
                p0 += (int32_t)(qg[l] & 0x0F) * (int32_t)x0[l];
                p1 += (int32_t)(qg[l] >> 4)   * (int32_t)x1[l];
            }
#endif
            int32_t sx0 = (int32_t)x[b].bsums[4 * g + 0] + (int32_t)x[b].bsums[4 * g + 1];
            int32_t sx1 = (int32_t)x[b].bsums[4 * g + 2] + (int32_t)x[b].bsums[4 * g + 3];
            sum_q += (int32_t)sc0 * p0 + (int32_t)sc1 * p1;
            sum_m += (int32_t)mn0 * sx0 + (int32_t)mn1 * sx1;
        }
        acc += x[b].d * (d * (float)sum_q - dmin * (float)sum_m);
    }
    return acc;
}

static inline float vec_dot_q5_K_q8_K(const uint8_t *w, const axm_q8_K_blk *x, int64_t n) {
    int64_t nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i zero = _mm256_setzero_si256();
#endif
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 176;
        float d = fp16_to_f32(ld_u16(bp));
        float dmin = fp16_to_f32(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qh = bp + 16;
        const uint8_t *qs = bp + 48;
        int32_t sum_q = 0;
        int32_t sum_m = 0;
        uint8_t u1 = 1, u2 = 2;
#if defined(__AVX2__)
        __m256i vqh = _mm256_loadu_si256((const __m256i *)qh);
#endif
        for (int g = 0; g < 4; g++) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(2 * g + 0, scales, &sc0, &mn0);
            get_scale_min_k4(2 * g + 1, scales, &sc1, &mn1);
            const uint8_t *qg = qs + g * 32;
            const int8_t *x0 = x[b].qs + g * 64;
            const int8_t *x1 = x0 + 32;
            int32_t p0 = 0, p1 = 0;
#if defined(__AVX2__)
            __m256i vq = _mm256_loadu_si256((const __m256i *)qg);
            __m256i ql = _mm256_and_si256(vq, m0f);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(vq, 4), m0f);
            __m256i h1 = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8((char)u1)), zero), bit16);
            __m256i h2 = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8((char)u2)), zero), bit16);
            ql  = _mm256_or_si256(ql, h1);
            qhi = _mm256_or_si256(qhi, h2);
            p0 = dot_u8_s8_32_avx2(ql,  _mm256_loadu_si256((const __m256i *)x0));
            p1 = dot_u8_s8_32_avx2(qhi, _mm256_loadu_si256((const __m256i *)x1));
#else
            for (int l = 0; l < 32; l++) {
                int v0 = (int)(qg[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int v1 = (int)(qg[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                p0 += v0 * (int32_t)x0[l];
                p1 += v1 * (int32_t)x1[l];
            }
#endif
            int32_t sx0 = (int32_t)x[b].bsums[4 * g + 0] + (int32_t)x[b].bsums[4 * g + 1];
            int32_t sx1 = (int32_t)x[b].bsums[4 * g + 2] + (int32_t)x[b].bsums[4 * g + 3];
            sum_q += (int32_t)sc0 * p0 + (int32_t)sc1 * p1;
            sum_m += (int32_t)mn0 * sx0 + (int32_t)mn1 * sx1;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
        acc += x[b].d * (d * (float)sum_q - dmin * (float)sum_m);
    }
    return acc;
}

static inline float vec_dot_q6_K_q8_K(const uint8_t *w, const axm_q8_K_blk *x, int64_t n) {
    int64_t nb = n / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
#endif
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 210;
        const uint8_t *ql_base = bp;
        const uint8_t *qh_base = bp + 128;
        const int8_t *sc_base = (const int8_t *)(bp + 192);
        float d = fp16_to_f32(ld_u16(bp + 208));
        int32_t blk_sum = 0;
        for (int chunk = 0; chunk < 2; chunk++) {
            const uint8_t *ql = ql_base + chunk * 64;
            const uint8_t *qh = qh_base + chunk * 32;
            const int8_t *sc = sc_base + chunk * 8;
            const int8_t *xc = x[b].qs + chunk * 128;
            const int16_t *bs = x[b].bsums + chunk * 8;
#if defined(__AVX2__)
            for (int half = 0; half < 2; half++) {
                int loff = half * 16;
                __m128i vql0 = _mm_loadu_si128((const __m128i *)(ql + loff));
                __m128i vql1 = _mm_loadu_si128((const __m128i *)(ql + loff + 32));
                __m128i vqh  = _mm_loadu_si128((const __m128i *)(qh + loff));
                __m128i q1 = _mm_or_si128(_mm_and_si128(vql0, m0f), _mm_slli_epi16(_mm_and_si128(vqh, m03), 4));
                __m128i q2 = _mm_or_si128(_mm_and_si128(vql1, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 2), m03), 4));
                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql0, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 4), m03), 4));
                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql1, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 6), m03), 4));
                int32_t d1 = dot_u8_s8_16_avx2(q1, _mm_loadu_si128((const __m128i *)(xc + loff)))      - 32 * (int32_t)bs[half + 0];
                int32_t d2 = dot_u8_s8_16_avx2(q2, _mm_loadu_si128((const __m128i *)(xc + loff + 32))) - 32 * (int32_t)bs[half + 2];
                int32_t d3 = dot_u8_s8_16_avx2(q3, _mm_loadu_si128((const __m128i *)(xc + loff + 64))) - 32 * (int32_t)bs[half + 4];
                int32_t d4 = dot_u8_s8_16_avx2(q4, _mm_loadu_si128((const __m128i *)(xc + loff + 96))) - 32 * (int32_t)bs[half + 6];
                blk_sum += (int32_t)sc[half + 0] * d1
                         + (int32_t)sc[half + 2] * d2
                         + (int32_t)sc[half + 4] * d3
                         + (int32_t)sc[half + 6] * d4;
            }
#else
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                blk_sum += (int32_t)sc[is + 0] * q1 * (int32_t)xc[l + 0]
                         + (int32_t)sc[is + 2] * q2 * (int32_t)xc[l + 32]
                         + (int32_t)sc[is + 4] * q3 * (int32_t)xc[l + 64]
                         + (int32_t)sc[is + 6] * q4 * (int32_t)xc[l + 96];
            }
#endif
        }
        acc += d * x[b].d * (float)blk_sum;
    }
    return acc;
}

/* Exact F32 dot product for single-row verification (test-dequant max_abs_err < 1e-4) */
float axm_ffi_vec_dot_quant_f32(const uint8_t *buf, int64_t off, int64_t tid, const float *x, int64_t x_off, int64_t n) {
    const uint8_t *src = buf + off;
    const float *xp = x + x_off;
    if (tid == 0)  return vec_dot_f32_f32_fast((const float *)src, xp, n);
    if (tid == 1)  return vec_dot_f16_f32_fast(src, xp, n);
    if (tid == 30) return vec_dot_bf16_f32_fast(src, xp, n);
    /* Exact dequantized F64 accumulation for all quantized formats in unit parity tests */
    double acc = 0.0;
    float tmp[256];
    int64_t bs = (tid >= 10 && tid <= 14) ? 256 : 32;
    int64_t tb = c_quant_row_bytes(tid, bs);
    if (tb <= 0) return 0.0f;
    int64_t nb = n / bs;
    for (int64_t b = 0; b < nb; b++) {
        axm_ffi_dequant_row(src, b * tb, tid, tmp, bs);
        const float *xb = xp + b * bs;
        for (int64_t i = 0; i < bs; i++) {
            acc += (double)tmp[i] * (double)xb[i];
        }
    }
    return (float)acc;
}

/* Quantize-once OpenMP parallel GEMV: zero heap allocation for cols <= 32768 */
void axm_ffi_matvec_quant(
    float *out,
    const uint8_t *w_buf,
    int64_t w_off,
    int64_t tid,
    int64_t rows,
    int64_t cols,
    const float *x
) {
    int64_t rb = c_quant_row_bytes(tid, cols);
    if (rb <= 0 || rows <= 0 || cols <= 0) return;
    const uint8_t *wb = w_buf + w_off;

    if (tid == 0 || tid == 1 || tid == 30) {
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            if (tid == 0)      out[r] = vec_dot_f32_f32_fast((const float *)rp, x, cols);
            else if (tid == 1) out[r] = vec_dot_f16_f32_fast(rp, x, cols);
            else               out[r] = vec_dot_bf16_f32_fast(rp, x, cols);
        }
        return;
    }

    if (tid == 2 || tid == 3 || tid == 6 || tid == 7 || tid == 8) {
        int64_t nb = cols / 32;
        axm_q8_0_blk qstack[1024]; /* up to cols = 32768 on stack with zero malloc */
        axm_q8_0_blk *qx = (nb <= 1024) ? qstack : (axm_q8_0_blk *)malloc((size_t)nb * sizeof(axm_q8_0_blk));
        if (!qx) return;
        quantize_row_q8_0(x, qx, cols);
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            if (tid == 2)      out[r] = vec_dot_q4_0_q8_0(rp, qx, cols);
            else if (tid == 3) out[r] = vec_dot_q4_1_q8_0(rp, qx, cols);
            else if (tid == 6) out[r] = vec_dot_q5_0_q8_0(rp, qx, cols);
            else if (tid == 7) out[r] = vec_dot_q5_1_q8_0(rp, qx, cols);
            else               out[r] = vec_dot_q8_0_q8_0(rp, qx, cols);
        }
        if (qx != qstack) free(qx);
        return;
    }

    if (tid >= 10 && tid <= 14) {
        int64_t nb = cols / 256;
        axm_q8_K_blk qstack[128]; /* up to cols = 32768 on stack with zero malloc */
        axm_q8_K_blk *qx = (nb <= 128) ? qstack : (axm_q8_K_blk *)malloc((size_t)nb * sizeof(axm_q8_K_blk));
        if (!qx) return;
        quantize_row_q8_K(x, qx, cols);
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            if (tid == 10)      out[r] = vec_dot_q2_K_q8_K(rp, qx, cols);
            else if (tid == 11) out[r] = vec_dot_q3_K_q8_K(rp, qx, cols);
            else if (tid == 12) out[r] = vec_dot_q4_K_q8_K(rp, qx, cols);
            else if (tid == 13) out[r] = vec_dot_q5_K_q8_K(rp, qx, cols);
            else                out[r] = vec_dot_q6_K_q8_K(rp, qx, cols);
        }
        if (qx != qstack) free(qx);
        return;
    }
}

/* Weight-amortized batched GEMM: reads each weight row ONCE across 4 agents in registers */
void axm_ffi_matmat_quant_batch(
    float *out_batch,
    const uint8_t *w_buf,
    int64_t w_off,
    int64_t tid,
    int64_t rows,
    int64_t cols,
    const float *x_batch,
    int64_t n_batch
) {
    if (n_batch <= 0 || rows <= 0 || cols <= 0) return;
    if (n_batch == 1) {
        axm_ffi_matvec_quant(out_batch, w_buf, w_off, tid, rows, cols, x_batch);
        return;
    }
    int64_t rb = c_quant_row_bytes(tid, cols);
    if (rb <= 0) return;
    const uint8_t *wb = w_buf + w_off;

    /* Float/F16/BF16 weight-amortized 4-agent batched GEMM */
    if (tid == 0 || tid == 1 || tid == 30) {
        #pragma omp parallel for schedule(static) if(rows >= 32)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            int64_t s = 0;
            for (; s + 4 <= n_batch; s += 4) {
                const float *x0 = x_batch + (s + 0) * cols;
                const float *x1 = x_batch + (s + 1) * cols;
                const float *x2 = x_batch + (s + 2) * cols;
                const float *x3 = x_batch + (s + 3) * cols;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int64_t c = 0; c < cols; c++) {
                    float wv;
                    if (tid == 0)      wv = ld_f32(rp + c * 4);
                    else if (tid == 1) wv = fp16_to_f32(ld_u16(rp + c * 2));
                    else               wv = bf16_to_f32(ld_u16(rp + c * 2));
                    a0 += wv * x0[c];
                    a1 += wv * x1[c];
                    a2 += wv * x2[c];
                    a3 += wv * x3[c];
                }
                out_batch[(s + 0) * rows + r] = a0;
                out_batch[(s + 1) * rows + r] = a1;
                out_batch[(s + 2) * rows + r] = a2;
                out_batch[(s + 3) * rows + r] = a3;
            }
            for (; s < n_batch; s++) {
                const float *xs = x_batch + s * cols;
                if (tid == 0)      out_batch[s * rows + r] = vec_dot_f32_f32_fast((const float *)rp, xs, cols);
                else if (tid == 1) out_batch[s * rows + r] = vec_dot_f16_f32_fast(rp, xs, cols);
                else               out_batch[s * rows + r] = vec_dot_bf16_f32_fast(rp, xs, cols);
            }
        }
        return;
    }

    /* Q8_0-activation batched GEMM (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) */
    if (tid == 2 || tid == 3 || tid == 6 || tid == 7 || tid == 8) {
        int64_t nb = cols / 32;
        axm_q8_0_blk *qx_all = (axm_q8_0_blk *)malloc((size_t)(n_batch * nb) * sizeof(axm_q8_0_blk));
        if (!qx_all) return;
        for (int64_t s = 0; s < n_batch; s++) {
            quantize_row_q8_0(x_batch + s * cols, qx_all + s * nb, cols);
        }
        #pragma omp parallel for schedule(static) if(rows >= 32)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            int64_t s = 0;
            for (; s + 4 <= n_batch; s += 4) {
                const axm_q8_0_blk *q0 = qx_all + (s + 0) * nb;
                const axm_q8_0_blk *q1 = qx_all + (s + 1) * nb;
                const axm_q8_0_blk *q2 = qx_all + (s + 2) * nb;
                const axm_q8_0_blk *q3 = qx_all + (s + 3) * nb;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int64_t b = 0; b < nb; b++) {
                    if (tid == 8) {
                        const uint8_t *bp = rp + b * 34;
                        float dw = fp16_to_f32(ld_u16(bp));
                        const int8_t *wq = (const int8_t *)(bp + 2);
#if defined(__AVX2__)
                        __m256i vw = _mm256_loadu_si256((const __m256i *)wq);
                        __m256i aw = _mm256_sign_epi8(vw, vw);
                        int32_t i0 = dot_u8_s8_32_avx2(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q0[b].qs), vw));
                        int32_t i1 = dot_u8_s8_32_avx2(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q1[b].qs), vw));
                        int32_t i2 = dot_u8_s8_32_avx2(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q2[b].qs), vw));
                        int32_t i3 = dot_u8_s8_32_avx2(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q3[b].qs), vw));
                        a0 += dw * q0[b].d * (float)i0;
                        a1 += dw * q1[b].d * (float)i1;
                        a2 += dw * q2[b].d * (float)i2;
                        a3 += dw * q3[b].d * (float)i3;
#else
                        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                        for (int j = 0; j < 32; j++) {
                            int32_t wv = (int32_t)wq[j];
                            i0 += wv * q0[b].qs[j]; i1 += wv * q1[b].qs[j];
                            i2 += wv * q2[b].qs[j]; i3 += wv * q3[b].qs[j];
                        }
                        a0 += dw * q0[b].d * (float)i0;
                        a1 += dw * q1[b].d * (float)i1;
                        a2 += dw * q2[b].d * (float)i2;
                        a3 += dw * q3[b].d * (float)i3;
#endif
                    } else if (tid == 2) {
                        const uint8_t *bp = rp + b * 18;
                        float dw = fp16_to_f32(ld_u16(bp));
                        const uint8_t *qs = bp + 2;
#if defined(__AVX2__)
                        const __m128i m0f = _mm_set1_epi8(0x0F);
                        __m128i qr = _mm_loadu_si128((const __m128i *)qs);
                        __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(qr, m0f)), _mm_and_si128(_mm_srli_epi16(qr, 4), m0f), 1);
                        a0 += dw * q0[b].d * (float)(dot_u8_s8_32_avx2(q32, _mm256_loadu_si256((const __m256i *)q0[b].qs)) - 8 * (int32_t)q0[b].sum);
                        a1 += dw * q1[b].d * (float)(dot_u8_s8_32_avx2(q32, _mm256_loadu_si256((const __m256i *)q1[b].qs)) - 8 * (int32_t)q1[b].sum);
                        a2 += dw * q2[b].d * (float)(dot_u8_s8_32_avx2(q32, _mm256_loadu_si256((const __m256i *)q2[b].qs)) - 8 * (int32_t)q2[b].sum);
                        a3 += dw * q3[b].d * (float)(dot_u8_s8_32_avx2(q32, _mm256_loadu_si256((const __m256i *)q3[b].qs)) - 8 * (int32_t)q3[b].sum);
#else
                        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                        for (int j = 0; j < 16; j++) {
                            int32_t wl = (int32_t)(qs[j] & 0x0F) - 8;
                            int32_t wh = (int32_t)(qs[j] >> 4) - 8;
                            i0 += wl * q0[b].qs[j] + wh * q0[b].qs[j + 16];
                            i1 += wl * q1[b].qs[j] + wh * q1[b].qs[j + 16];
                            i2 += wl * q2[b].qs[j] + wh * q2[b].qs[j + 16];
                            i3 += wl * q3[b].qs[j] + wh * q3[b].qs[j + 16];
                        }
                        a0 += dw * q0[b].d * (float)i0; a1 += dw * q1[b].d * (float)i1;
                        a2 += dw * q2[b].d * (float)i2; a3 += dw * q3[b].d * (float)i3;
#endif
                    } else if (tid == 3) {
                        a0 += vec_dot_q4_1_q8_0(rp + b * 20, q0 + b, 32);
                        a1 += vec_dot_q4_1_q8_0(rp + b * 20, q1 + b, 32);
                        a2 += vec_dot_q4_1_q8_0(rp + b * 20, q2 + b, 32);
                        a3 += vec_dot_q4_1_q8_0(rp + b * 20, q3 + b, 32);
                    } else if (tid == 6) {
                        a0 += vec_dot_q5_0_q8_0(rp + b * 22, q0 + b, 32);
                        a1 += vec_dot_q5_0_q8_0(rp + b * 22, q1 + b, 32);
                        a2 += vec_dot_q5_0_q8_0(rp + b * 22, q2 + b, 32);
                        a3 += vec_dot_q5_0_q8_0(rp + b * 22, q3 + b, 32);
                    } else {
                        a0 += vec_dot_q5_1_q8_0(rp + b * 24, q0 + b, 32);
                        a1 += vec_dot_q5_1_q8_0(rp + b * 24, q1 + b, 32);
                        a2 += vec_dot_q5_1_q8_0(rp + b * 24, q2 + b, 32);
                        a3 += vec_dot_q5_1_q8_0(rp + b * 24, q3 + b, 32);
                    }
                }
                out_batch[(s + 0) * rows + r] = a0;
                out_batch[(s + 1) * rows + r] = a1;
                out_batch[(s + 2) * rows + r] = a2;
                out_batch[(s + 3) * rows + r] = a3;
            }
            for (; s < n_batch; s++) {
                const axm_q8_0_blk *qs = qx_all + s * nb;
                if (tid == 2)      out_batch[s * rows + r] = vec_dot_q4_0_q8_0(rp, qs, cols);
                else if (tid == 3) out_batch[s * rows + r] = vec_dot_q4_1_q8_0(rp, qs, cols);
                else if (tid == 6) out_batch[s * rows + r] = vec_dot_q5_0_q8_0(rp, qs, cols);
                else if (tid == 7) out_batch[s * rows + r] = vec_dot_q5_1_q8_0(rp, qs, cols);
                else               out_batch[s * rows + r] = vec_dot_q8_0_q8_0(rp, qs, cols);
            }
        }
        free(qx_all);
        return;
    }

    /* Q8_K-activation weight-amortized batched GEMM (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) */
    if (tid >= 10 && tid <= 14) {
        int64_t nb = cols / 256;
        axm_q8_K_blk *qx_all = (axm_q8_K_blk *)malloc((size_t)(n_batch * nb) * sizeof(axm_q8_K_blk));
        if (!qx_all) return;
        for (int64_t s = 0; s < n_batch; s++) {
            quantize_row_q8_K(x_batch + s * cols, qx_all + s * nb, cols);
        }
        #pragma omp parallel for schedule(static) if(rows >= 32)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = wb + r * rb;
            int64_t s = 0;
            for (; s + 4 <= n_batch; s += 4) {
                const axm_q8_K_blk *q0 = qx_all + (s + 0) * nb;
                const axm_q8_K_blk *q1 = qx_all + (s + 1) * nb;
                const axm_q8_K_blk *q2 = qx_all + (s + 2) * nb;
                const axm_q8_K_blk *q3 = qx_all + (s + 3) * nb;
                if (tid == 12) {
                    /* Weight-amortized Q4_K: unpack scales & nibbles ONCE for 4 agents */
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int64_t b = 0; b < nb; b++) {
                        const uint8_t *bp = rp + b * 144;
                        float d = fp16_to_f32(ld_u16(bp));
                        float dmin = fp16_to_f32(ld_u16(bp + 2));
                        const uint8_t *scales = bp + 4;
                        const uint8_t *qs = bp + 16;
                        int32_t sq0 = 0, sm0 = 0, sq1 = 0, sm1 = 0;
                        int32_t sq2 = 0, sm2 = 0, sq3 = 0, sm3 = 0;
                        for (int g = 0; g < 4; g++) {
                            uint8_t sc0, mn0, sc1, mn1;
                            get_scale_min_k4(2 * g + 0, scales, &sc0, &mn0);
                            get_scale_min_k4(2 * g + 1, scales, &sc1, &mn1);
                            const uint8_t *qg = qs + g * 32;
#if defined(__AVX2__)
                            const __m256i m0f = _mm256_set1_epi8(0x0F);
                            __m256i vq = _mm256_loadu_si256((const __m256i *)qg);
                            __m256i ql = _mm256_and_si256(vq, m0f);
                            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 4), m0f);
                            sq0 += sc0 * dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)(q0[b].qs + g * 64)))
                                 + sc1 * dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)(q0[b].qs + g * 64 + 32)));
                            sq1 += sc0 * dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)(q1[b].qs + g * 64)))
                                 + sc1 * dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)(q1[b].qs + g * 64 + 32)));
                            sq2 += sc0 * dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)(q2[b].qs + g * 64)))
                                 + sc1 * dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)(q2[b].qs + g * 64 + 32)));
                            sq3 += sc0 * dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)(q3[b].qs + g * 64)))
                                 + sc1 * dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)(q3[b].qs + g * 64 + 32)));
#else
                            for (int l = 0; l < 32; l++) {
                                int32_t wl = qg[l] & 0x0F, wh = qg[l] >> 4;
                                sq0 += sc0 * wl * q0[b].qs[g * 64 + l] + sc1 * wh * q0[b].qs[g * 64 + 32 + l];
                                sq1 += sc0 * wl * q1[b].qs[g * 64 + l] + sc1 * wh * q1[b].qs[g * 64 + 32 + l];
                                sq2 += sc0 * wl * q2[b].qs[g * 64 + l] + sc1 * wh * q2[b].qs[g * 64 + 32 + l];
                                sq3 += sc0 * wl * q3[b].qs[g * 64 + l] + sc1 * wh * q3[b].qs[g * 64 + 32 + l];
                            }
#endif
                            sm0 += mn0 * (q0[b].bsums[4 * g] + q0[b].bsums[4 * g + 1]) + mn1 * (q0[b].bsums[4 * g + 2] + q0[b].bsums[4 * g + 3]);
                            sm1 += mn0 * (q1[b].bsums[4 * g] + q1[b].bsums[4 * g + 1]) + mn1 * (q1[b].bsums[4 * g + 2] + q1[b].bsums[4 * g + 3]);
                            sm2 += mn0 * (q2[b].bsums[4 * g] + q2[b].bsums[4 * g + 1]) + mn1 * (q2[b].bsums[4 * g + 2] + q2[b].bsums[4 * g + 3]);
                            sm3 += mn0 * (q3[b].bsums[4 * g] + q3[b].bsums[4 * g + 1]) + mn1 * (q3[b].bsums[4 * g + 2] + q3[b].bsums[4 * g + 3]);
                        }
                        a0 += q0[b].d * (d * (float)sq0 - dmin * (float)sm0);
                        a1 += q1[b].d * (d * (float)sq1 - dmin * (float)sm1);
                        a2 += q2[b].d * (d * (float)sq2 - dmin * (float)sm2);
                        a3 += q3[b].d * (d * (float)sq3 - dmin * (float)sm3);
                    }
                    out_batch[(s + 0) * rows + r] = a0;
                    out_batch[(s + 1) * rows + r] = a1;
                    out_batch[(s + 2) * rows + r] = a2;
                    out_batch[(s + 3) * rows + r] = a3;
                } else {
                    for (int k = 0; k < 4; k++) {
                        const axm_q8_K_blk *qk = qx_all + (s + k) * nb;
                        if (tid == 10)      out_batch[(s + k) * rows + r] = vec_dot_q2_K_q8_K(rp, qk, cols);
                        else if (tid == 11) out_batch[(s + k) * rows + r] = vec_dot_q3_K_q8_K(rp, qk, cols);
                        else if (tid == 13) out_batch[(s + k) * rows + r] = vec_dot_q5_K_q8_K(rp, qk, cols);
                        else                out_batch[(s + k) * rows + r] = vec_dot_q6_K_q8_K(rp, qk, cols);
                    }
                }
            }
            for (; s < n_batch; s++) {
                const axm_q8_K_blk *qk = qx_all + s * nb;
                if (tid == 10)      out_batch[s * rows + r] = vec_dot_q2_K_q8_K(rp, qk, cols);
                else if (tid == 11) out_batch[s * rows + r] = vec_dot_q3_K_q8_K(rp, qk, cols);
                else if (tid == 12) out_batch[s * rows + r] = vec_dot_q4_K_q8_K(rp, qk, cols);
                else if (tid == 13) out_batch[s * rows + r] = vec_dot_q5_K_q8_K(rp, qk, cols);
                else                out_batch[s * rows + r] = vec_dot_q6_K_q8_K(rp, qk, cols);
            }
        }
        free(qx_all);
        return;
    }
}

/* ============================================================================
 * Persistent SSD Prefix KV-Cache (.kvb, mode 0600, atomic write-rename)
 * ============================================================================ */

static const char KVB_MAGIC[8] = { 'A', 'X', 'M', 'K', 'V', 'B', '0', '1' };

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t kv_type;
    uint64_t model_fp;
    uint64_t block_hash;
    int64_t  n_layers;
    int64_t  n_kv_heads;
    int64_t  head_dim;
    int64_t  half_page_bytes;
    int64_t  tokens[16];
} axm_kvb_header;

static inline uint64_t fnv_mix(uint64_t h, const uint8_t *p, int64_t len) {
    for (int64_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t axm_ffi_model_fingerprint(const uint8_t *buf, int64_t file_size, int64_t data_offset) {
    if (!buf || file_size <= 0) return 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    uint64_t sz = (uint64_t)file_size;
    uint64_t dof = (uint64_t)(data_offset > 0 ? data_offset : 0);
    h = fnv_mix(h, (const uint8_t *)&sz, 8);
    h = fnv_mix(h, (const uint8_t *)&dof, 8);
    /* Sample header + start/middle/end of tensor data for fast collision-resistant ID */
    int64_t head_n = file_size < 4096 ? file_size : 4096;
    h = fnv_mix(h, buf, head_n);
    if (data_offset > 0 && data_offset < file_size) {
        int64_t tail_n = (file_size - data_offset) < 1024 ? (file_size - data_offset) : 1024;
        h = fnv_mix(h, buf + data_offset, tail_n);
        int64_t mid = data_offset + (file_size - data_offset) / 2;
        int64_t mid_n = (file_size - mid) < 512 ? (file_size - mid) : 512;
        h = fnv_mix(h, buf + mid, mid_n);
    }
    return h == 0 ? 1ULL : h;
}

int64_t axm_ffi_mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[1024];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int64_t write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

static int64_t read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)n;
    }
    return 0;
}

int64_t axm_ffi_kv_block_save(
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
) {
    if (!dir || !dir[0] || hash == 0 || !tokens16 || !pool_k || !pool_v || bid < 0 || half_page_bytes <= 0) {
        return -1;
    }
    if (axm_ffi_mkdir_p(dir) != 0) return -1;
    char final_path[1280];
    char tmp_path[1320];
    int nf = snprintf(final_path, sizeof(final_path), "%s/%016llx.kvb", dir, (unsigned long long)hash);
    int nt = snprintf(tmp_path, sizeof(tmp_path), "%s/%016llx.kvb.tmp.%ld", dir, (unsigned long long)hash, (long)getpid());
    if (nf <= 0 || (size_t)nf >= sizeof(final_path) || nt <= 0 || (size_t)nt >= sizeof(tmp_path)) return -1;

    int fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -1;
    (void)fchmod(fd, 0600);

    axm_kvb_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, KVB_MAGIC, 8);
    hdr.version = 1U;
    hdr.kv_type = (uint32_t)kv_type;
    hdr.model_fp = model_fp;
    hdr.block_hash = hash;
    hdr.n_layers = n_layers;
    hdr.n_kv_heads = n_kv_heads;
    hdr.head_dim = head_dim;
    hdr.half_page_bytes = half_page_bytes;
    memcpy(hdr.tokens, tokens16, 16 * sizeof(int64_t));

    int64_t off = bid * half_page_bytes;
    int64_t ok = 0;
    if (write_all_fd(fd, &hdr, sizeof(hdr)) != 0 ||
        write_all_fd(fd, pool_k + off, (size_t)half_page_bytes) != 0 ||
        write_all_fd(fd, pool_v + off, (size_t)half_page_bytes) != 0) {
        ok = -1;
    }
    if (ok == 0) (void)fsync(fd);
    close(fd);
    if (ok != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, final_path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

int64_t axm_ffi_kv_block_load(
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
) {
    if (!dir || !dir[0] || hash == 0 || !expected_tokens16 || !pool_k || !pool_v || bid < 0 || half_page_bytes <= 0) {
        return 0;
    }
    char path[1280];
    int np = snprintf(path, sizeof(path), "%s/%016llx.kvb", dir, (unsigned long long)hash);
    if (np <= 0 || (size_t)np >= sizeof(path)) return 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;

    struct stat st;
    int64_t expected_sz = (int64_t)sizeof(axm_kvb_header) + half_page_bytes * 2;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (int64_t)st.st_size != expected_sz) {
        close(fd);
        return 0;
    }

    axm_kvb_header hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return 0;
    }
    if (memcmp(hdr.magic, KVB_MAGIC, 8) != 0 ||
        hdr.version != 1U ||
        hdr.kv_type != (uint32_t)kv_type ||
        hdr.model_fp != model_fp ||
        hdr.block_hash != hash ||
        hdr.n_layers != n_layers ||
        hdr.n_kv_heads != n_kv_heads ||
        hdr.head_dim != head_dim ||
        hdr.half_page_bytes != half_page_bytes ||
        memcmp(hdr.tokens, expected_tokens16, 16 * sizeof(int64_t)) != 0) {
        close(fd);
        return 0;
    }

    int64_t off = bid * half_page_bytes;
    int64_t rc = 1;
    if (read_all_fd(fd, pool_k + off, (size_t)half_page_bytes) != 0 ||
        read_all_fd(fd, pool_v + off, (size_t)half_page_bytes) != 0) {
        rc = 0;
    }
    close(fd);
    return rc;
}

/* --- Minimal POSIX TCP socket & signal shim (zero external web frameworks) --- */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <strings.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>

static volatile sig_atomic_t g_axm_stop = 0;

static void axm_handle_sig(int sig) {
    (void)sig;
    g_axm_stop = 1;
}

void axm_ffi_signal_setup(void) {
    g_axm_stop = 0;
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = axm_handle_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

int64_t axm_ffi_should_stop(void) {
    return (int64_t)(g_axm_stop != 0 ? 1 : 0);
}

int64_t axm_ffi_tcp_listen(const char *host, int64_t port) {
    if (port <= 0 || port > 65535) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(fd);
        return -1;
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
}

int64_t axm_ffi_tcp_accept(int64_t listen_fd) {
    if (listen_fd < 0) return -1;
    while (!g_axm_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET((int)listen_fd, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 200000; /* 200 ms poll for clean SIGTERM shutdown */
        int sel = select((int)listen_fd + 1, &rfds, NULL, NULL, &tv);
        if (sel < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (sel == 0) continue;
        int cfd = accept((int)listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        return (int64_t)cfd;
    }
    return -1;
}

static int64_t parse_content_length(const char *hdr, size_t hdr_len) {
    const char *key = "content-length:";
    size_t klen = strlen(key);
    for (size_t i = 0; i + klen < hdr_len; i++) {
        if ((i == 0 || hdr[i - 1] == '\n') && strncasecmp(hdr + i, key, klen) == 0) {
            size_t p = i + klen;
            while (p < hdr_len && (hdr[p] == ' ' || hdr[p] == '\t')) p++;
            int64_t val = strtoll(hdr + p, NULL, 10);
            return val < 0 ? 0 : val;
        }
    }
    return 0;
}

const char *axm_ffi_tcp_read_http(int64_t fd) {
    if (fd < 0) return "";
    size_t cap = 65536;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return "";
    int64_t need_total = -1;
    size_t max_req = 4 * 1024 * 1024;

    while (len < max_req) {
        if (len + 4096 >= cap) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) break;
            buf = nb;
            cap = ncap;
        }
        ssize_t n = recv((int)fd, buf + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';

        if (need_total < 0) {
            char *sep = strstr(buf, "\r\n\r\n");
            size_t sep_sz = 4;
            if (!sep) {
                sep = strstr(buf, "\n\n");
                sep_sz = 2;
            }
            if (sep) {
                size_t hdr_len = (size_t)(sep - buf) + sep_sz;
                int64_t cl = parse_content_length(buf, hdr_len);
                need_total = (int64_t)hdr_len + cl;
            }
        }
        if (need_total >= 0 && (int64_t)len >= need_total) {
            break;
        }
    }
    buf[len] = '\0';
    return buf;
}

int64_t axm_ffi_tcp_write_str(int64_t fd, const char *s, int64_t len) {
    if (fd < 0 || !s || len <= 0) return 0;
    int64_t sent = 0;
    while (sent < len) {
        ssize_t n = send((int)fd, s + sent, (size_t)(len - sent), 0);
        if (n <= 0) return -1;
        sent += (int64_t)n;
    }
    return sent;
}

void axm_ffi_tcp_close(int64_t fd) {
    if (fd >= 0) close((int)fd);
}
