/*
 * AXM.cpp Minimal C11 FFI Shim (Apache-2.0)
 * Isolated OS mmap, libm transcendentals, IEEE-754 bit casts, and streaming stdio
 * verified missing from axmc 0.3.0-beta. All inference logic lives in src/ modules.
 */
#define _POSIX_C_SOURCE 200809L
#include "axm_ffi.h"

#include <fcntl.h>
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
