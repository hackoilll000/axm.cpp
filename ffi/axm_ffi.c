/*
 * AXM.cpp v0.5.1 C11 FFI Shim (Apache-2.0)
 * - Minimal OS mmap, libm transcendentals, IEEE-754 bit casts, streaming stdio, TCP
 * - Runtime CPUID dispatch: AVX-512 VNNI (_mm512_dpbusd_epi32), AVX2+FMA+F16C,
 *   ARM64 NEON+DotProd+I8MM, and exact C11 scalar fallback
 * - Full int8xint8 activation-quantized SIMD kernels for ALL quantized GGML types
 *   (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, F16, BF16, F32)
 * - Persistent lock-free spin-wait C11 pthread + stdatomic threadpool (no libgomp)
 * - 4-row register-blocked GEMV + 4x4 weight-amortized batched GEMM + fused QKV/GateUp
 * - Pre-allocated 64-byte aligned scratch buffers (zero malloc/free per token)
 * - Persistent SSD prefix KV-cache (.kvb, mode 0600, model_fp + kv_type validated)
 */
#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "axm_ffi.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define AXM_X86_DISPATCH 1
#define AXM_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#define AXM_TARGET_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
#endif
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* ============================================================================
 * OS mmap / libm / bit-cast / stdio / zeroing helpers
 * ============================================================================ */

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

void axm_ffi_zero_u8(uint8_t *buf, int64_t off, int64_t len) {
    if (!buf || off < 0 || len <= 0) return;
    memset(buf + off, 0, (size_t)len);
}

void axm_ffi_zero_f32(float *buf, int64_t len) {
    if (!buf || len <= 0) return;
    memset(buf, 0, (size_t)len * sizeof(float));
}

/* ============================================================================
 * Runtime CPUID ISA Detection (prevents SIGILL on portable builds)
 * ============================================================================ */

enum {
    AXM_ISA_SCALAR = 0,
    AXM_ISA_AVX2   = 1,
    AXM_ISA_VNNI   = 2
};

static _Atomic int g_isa_level = -1;

static int detect_isa_level(void) {
    int cur = atomic_load_explicit(&g_isa_level, memory_order_relaxed);
    if (cur >= 0) return cur;
    int lvl = AXM_ISA_SCALAR;
#if defined(AXM_X86_DISPATCH)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni") &&
        __builtin_cpu_supports("f16c")) {
        lvl = AXM_ISA_VNNI;
    } else if (__builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c")) {
        lvl = AXM_ISA_AVX2;
    }
#endif
    atomic_store_explicit(&g_isa_level, lvl, memory_order_relaxed);
    return lvl;
}

const char *axm_ffi_simd_caps(void) {
#if defined(AXM_X86_DISPATCH)
    int lvl = detect_isa_level();
    if (lvl == AXM_ISA_VNNI) return "AVX-512-VNNI+AVX2+FMA+F16C";
    if (lvl == AXM_ISA_AVX2) return "AVX2+FMA+F16C";
    return "SCALAR-C11";
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
    return "NEON+DOTPROD+I8MM";
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "NEON+DOTPROD";
#elif defined(__ARM_NEON)
    return "NEON";
#else
    return "SCALAR-C11";
#endif
}

/* ============================================================================
 * Optimal Auto-Thread Detection & Persistent Lock-Free Spin-Wait Threadpool
 * ============================================================================ */

#define AXM_MAX_THREADS 64
#define AXM_SPIN_ITERS  2000

int64_t axm_ffi_detect_threads(void) {
    int64_t best = 0;

#if defined(__linux__)
    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0) best = (int64_t)onln;

    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int64_t aff = (int64_t)CPU_COUNT(&set);
        if (aff > 0 && (best <= 0 || aff < best)) best = aff;
    }

    /* cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota|max> <period>" */
    FILE *f2 = fopen("/sys/fs/cgroup/cpu.max", "r");
    if (f2) {
        char qbuf[64] = {0};
        long long period = 0;
        if (fscanf(f2, "%63s %lld", qbuf, &period) == 2 && period > 0 && strcmp(qbuf, "max") != 0) {
            long long quota = strtoll(qbuf, NULL, 10);
            if (quota > 0) {
                int64_t cg2 = (int64_t)((quota + period - 1) / period);
                if (cg2 < 1) cg2 = 1;
                if (best <= 0 || cg2 < best) best = cg2;
            }
        }
        fclose(f2);
    }

    /* cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us */
    FILE *fq = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
    FILE *fp = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
    if (fq && fp) {
        long long quota = -1, period = 0;
        if (fscanf(fq, "%lld", &quota) == 1 && fscanf(fp, "%lld", &period) == 1 && quota > 0 && period > 0) {
            int64_t cg1 = (int64_t)((quota + period - 1) / period);
            if (cg1 < 1) cg1 = 1;
            if (best <= 0 || cg1 < best) best = cg1;
        }
    }
    if (fq) fclose(fq);
    if (fp) fclose(fp);
#elif defined(__APPLE__)
    int pcpu = 0;
    size_t sz = sizeof(pcpu);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcpu, &sz, NULL, 0) == 0 && pcpu > 0) {
        best = (int64_t)pcpu;
    } else if (sysctlbyname("hw.physicalcpu", &pcpu, &sz, NULL, 0) == 0 && pcpu > 0) {
        best = (int64_t)pcpu;
    } else {
        long onln = sysconf(_SC_NPROCESSORS_ONLN);
        if (onln > 0) best = (int64_t)onln;
    }
#elif defined(_WIN32)
    DWORD wc = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (wc > 0) best = (int64_t)wc;
#else
    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0) best = (int64_t)onln;
#endif

    if (best < 1) best = 1;
    if (best > AXM_MAX_THREADS) best = AXM_MAX_THREADS;
    return best;
}

typedef void (*axm_task_fn)(int tid, int nthreads, void *ctx);

typedef struct {
    _Alignas(64) _Atomic uint64_t epoch;
    _Alignas(64) _Atomic int      remaining;
    _Alignas(64) _Atomic int      stop;
    _Alignas(64) atomic_int       sleeping_count;
    _Alignas(64) axm_task_fn      fn;
    void                         *ctx;
    int                           n_threads;
    int                           n_workers;
    int                           atexit_reg;
    pthread_t                     threads[AXM_MAX_THREADS];
    pthread_mutex_t               mu;
    pthread_cond_t                cv;
} axm_pool_t;

static axm_pool_t g_pool = {
    .epoch          = 0,
    .remaining      = 0,
    .stop           = 0,
    .sleeping_count = 0,
    .fn             = NULL,
    .ctx            = NULL,
    .n_threads      = 0,
    .n_workers      = 0,
    .atexit_reg     = 0,
    .mu             = PTHREAD_MUTEX_INITIALIZER,
    .cv             = PTHREAD_COND_INITIALIZER,
};

typedef struct {
    int      id;
    uint64_t init_epoch;
} axm_worker_arg_t;

static axm_worker_arg_t g_worker_args[AXM_MAX_THREADS];

static inline void axm_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static void *axm_worker_main(void *arg) {
    axm_worker_arg_t *wa = (axm_worker_arg_t *)arg;
    int tid = wa->id;
    uint64_t seen = wa->init_epoch;

    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        if (cur == seen) {
            int spun = 0;
            while (spun < AXM_SPIN_ITERS) {
                cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
                if (cur != seen || atomic_load_explicit(&g_pool.stop, memory_order_acquire)) break;
                axm_cpu_relax();
                spun++;
            }
            if (cur == seen && !atomic_load_explicit(&g_pool.stop, memory_order_acquire)) {
                pthread_mutex_lock(&g_pool.mu);
                atomic_fetch_add_explicit(&g_pool.sleeping_count, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst) == seen &&
                       !atomic_load_explicit(&g_pool.stop, memory_order_seq_cst)) {
                    pthread_cond_wait(&g_pool.cv, &g_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_pool.sleeping_count, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_pool.mu);
                cur = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
            }
        }
        if (atomic_load_explicit(&g_pool.stop, memory_order_acquire)) break;
        if (cur != seen) {
            seen = cur;
            int nt = g_pool.n_threads;
            if (tid < nt && g_pool.fn) {
                g_pool.fn(tid, nt, g_pool.ctx);
            }
            atomic_fetch_sub_explicit(&g_pool.remaining, 1, memory_order_acq_rel);
        }
    }
    return NULL;
}

static void axm_pool_shutdown(void) {
    if (g_pool.n_workers <= 0) return;
    pthread_mutex_lock(&g_pool.mu);
    atomic_store_explicit(&g_pool.stop, 1, memory_order_seq_cst);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&g_pool.cv);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 1; i <= g_pool.n_workers; i++) {
        (void)pthread_join(g_pool.threads[i], NULL);
    }
    g_pool.n_workers = 0;
    g_pool.n_threads = 1;
    atomic_store_explicit(&g_pool.sleeping_count, 0, memory_order_seq_cst);
    atomic_store_explicit(&g_pool.stop, 0, memory_order_seq_cst);
}

static void axm_pool_ensure(int requested) {
    if (requested <= 0) requested = (int)axm_ffi_detect_threads();
    if (requested < 1) requested = 1;
    if (requested > AXM_MAX_THREADS) requested = AXM_MAX_THREADS;

    if (g_pool.n_threads == requested) return;

    int need_workers = requested - 1;
    if (need_workers > g_pool.n_workers) {
        if (!g_pool.atexit_reg) {
            atexit(axm_pool_shutdown);
            g_pool.atexit_reg = 1;
        }
        atomic_store_explicit(&g_pool.stop, 0, memory_order_seq_cst);
        uint64_t cur_epoch = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
        for (int i = g_pool.n_workers + 1; i <= need_workers; i++) {
            g_worker_args[i].id = i;
            g_worker_args[i].init_epoch = cur_epoch;
            if (pthread_create(&g_pool.threads[i], NULL, axm_worker_main, &g_worker_args[i]) != 0) {
                requested = i;
                break;
            }
            g_pool.n_workers = i;
        }
    }
    g_pool.n_threads = requested;
}

void axm_ffi_set_threads(int64_t n) {
    if (n <= 0) {
        axm_pool_ensure((int)axm_ffi_detect_threads());
    } else {
        axm_pool_ensure((int)n);
    }
}

int64_t axm_ffi_thread_count(void) {
    if (g_pool.n_threads <= 0) {
        axm_pool_ensure((int)axm_ffi_detect_threads());
    }
    return (int64_t)g_pool.n_threads;
}

static void axm_pool_dispatch(axm_task_fn fn, void *ctx, int64_t total_work) {
    if (g_pool.n_threads <= 0) {
        axm_pool_ensure((int)axm_ffi_detect_threads());
    }
    int nt = g_pool.n_threads;
    if (nt <= 1 || total_work < 8 || g_pool.n_workers < 1) {
        fn(0, 1, ctx);
        return;
    }
    if (nt > g_pool.n_workers + 1) nt = g_pool.n_workers + 1;

    g_pool.fn = fn;
    g_pool.ctx = ctx;
    atomic_store_explicit(&g_pool.remaining, g_pool.n_workers, memory_order_release);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&g_pool.sleeping_count, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mu);
    }

    fn(0, nt, ctx);

    while (atomic_load_explicit(&g_pool.remaining, memory_order_acquire) != 0) {
        axm_cpu_relax();
    }
}

/* Partition rows in cache-line-aligned multiples of 4 rows with zero overlap */
static inline void partition_rows_4(int tid, int nt, int64_t rows, int64_t *r0, int64_t *r1) {
    int64_t blocks = (rows + 3) / 4;
    int64_t per = (blocks + nt - 1) / nt;
    int64_t start = (int64_t)tid * per * 4;
    int64_t end = start + per * 4;
    if (start > rows) start = rows;
    if (end > rows) end = rows;
    *r0 = start;
    *r1 = end;
}

/* ============================================================================
 * Pre-allocated 64-byte aligned activation scratch buffers (zero malloc/token)
 * ============================================================================ */

static void *axm_aligned_alloc64(size_t bytes) {
    size_t aligned = ((bytes + 63U) / 64U) * 64U;
    if (aligned == 0) aligned = 64U;
    void *p = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign(&p, 64, aligned) != 0) return NULL;
#else
    p = malloc(aligned);
#endif
    return p;
}

typedef struct {
    float  d;
    int32_t bsum; /* sum of qs[0..31] for exact zero-point offset math */
    int8_t qs[32];
} axm_q8_0_blk;

typedef struct {
    float   d;
    int16_t bsums[16]; /* sum of each 16-element sub-block */
    int8_t  qs[256];
} axm_q8_K_blk;

static uint8_t *g_scratch_q8 = NULL;
static size_t   g_scratch_q8_cap = 0;

static void *ensure_scratch_q8(size_t bytes) {
    if (bytes <= g_scratch_q8_cap && g_scratch_q8) return g_scratch_q8;
    size_t new_cap = bytes < 65536U ? 65536U : ((bytes + 65535U) / 65536U) * 65536U;
    void *np = axm_aligned_alloc64(new_cap);
    if (!np) return NULL;
    free(g_scratch_q8);
    g_scratch_q8 = (uint8_t *)np;
    g_scratch_q8_cap = new_cap;
    return g_scratch_q8;
}

/* ============================================================================
 * Scalar Load / FP16 / BF16 Helpers & GGML Reference Dequantization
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

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static inline float fp16_to_f32_scalar(uint16_t h) {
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
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32_scalar(h);
#endif
}

static inline uint16_t f32_to_fp16_scalar(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000U;
    int32_t  fexp = (int32_t)((f >> 23) & 0xFFU);
    uint32_t fmant = f & 0x7FFFFFU;
    if (fexp == 255) return (uint16_t)(sign | (fmant ? 0x7E00U : 0x7C00U));
    int32_t exp16 = fexp - 112;
    if (exp16 >= 31) return (uint16_t)(sign | 0x7C00U);
    if (exp16 <= 0) {
        if (exp16 < -10) return (uint16_t)sign;
        uint32_t m = fmant | 0x800000U;
        uint32_t shift = (uint32_t)(14 - exp16);
        uint32_t round_bit = 1U << (shift - 1U);
        return (uint16_t)(sign | ((m + round_bit) >> shift));
    }
    uint32_t h = sign | ((uint32_t)exp16 << 10) | (fmant >> 13);
    uint32_t rem = fmant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) h++;
    return (uint16_t)(h & 0xFFFFU);
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63U;
        *m = q[j + 4] & 63U;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static inline int64_t quant_row_bytes_c(int64_t tid, int64_t cols) {
    switch (tid) {
        case 0:  return cols * 4;
        case 1:  return cols * 2;
        case 2:  return (cols / 32) * 18;
        case 3:  return (cols / 32) * 20;
        case 6:  return (cols / 32) * 22;
        case 7:  return (cols / 32) * 24;
        case 8:  return (cols / 32) * 34;
        case 10: return (cols / 256) * 84;
        case 11: return (cols / 256) * 110;
        case 12: return (cols / 256) * 144;
        case 13: return (cols / 256) * 176;
        case 14: return (cols / 256) * 210;
        case 30: return cols * 2;
        default: return 0;
    }
}

static inline void unpack_q3_scales(const uint8_t *scales_raw, int8_t sc_i8[16]) {
    uint32_t aux[4];
    memcpy(aux, scales_raw, 12);
    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0f0f0f0fU;
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);
    memcpy(sc_i8, aux, 16);
}

void axm_ffi_dequant_row(const uint8_t *buf, int64_t off, int64_t tid, float *out, int64_t n) {
    if (!buf || !out || n <= 0) return;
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
    if (tid == 6) {
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 22;
            float d = fp16_to_f32(ld_u16(bp));
            uint32_t qh = ld_u32(bp + 2);
            const uint8_t *qs = bp + 6;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t xh0 = (uint8_t)(((qh >> j)        & 1U) << 4);
                uint8_t xh1 = (uint8_t)(((qh >> (j + 16)) & 1U) << 4);
                y[j]      = d * (float)((int)((qs[j] & 0x0F) | xh0) - 16);
                y[j + 16] = d * (float)((int)((qs[j] >> 4)   | xh1) - 16);
            }
        }
        return;
    }
    if (tid == 7) {
        int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 24;
            float d = fp16_to_f32(ld_u16(bp));
            float m = fp16_to_f32(ld_u16(bp + 2));
            uint32_t qh = ld_u32(bp + 4);
            const uint8_t *qs = bp + 8;
            float *y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t xh0 = (uint8_t)(((qh >> j)        & 1U) << 4);
                uint8_t xh1 = (uint8_t)(((qh >> (j + 16)) & 1U) << 4);
                y[j]      = d * (float)((qs[j] & 0x0F) | xh0) + m;
                y[j + 16] = d * (float)((qs[j] >> 4)   | xh1) + m;
            }
        }
        return;
    }
    if (tid == 8) {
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
    if (tid == 10) {
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 84;
            const uint8_t *scales = bp;
            const uint8_t *qs = bp + 16;
            float d = fp16_to_f32(ld_u16(bp + 80));
            float dmin = fp16_to_f32(ld_u16(bp + 82));
            float *y = out + b * 256;
            int is = 0;
            for (int half = 0; half < 2; half++) {
                const uint8_t *q = qs + half * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0F);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0F);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[16 + l] >> shift) & 3) - ml;
                    shift += 2;
                }
            }
        }
        return;
    }
    if (tid == 11) {
        int64_t nb = n / 256;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = src + b * 110;
            const uint8_t *hmask = bp;
            const uint8_t *qs = bp + 32;
            int8_t sc_i8[16];
            unpack_q3_scales(bp + 96, sc_i8);
            float d_all = fp16_to_f32(ld_u16(bp + 108));
            float *y = out + b * 256;
            int is = 0;
            uint8_t m = 1;
            for (int half = 0; half < 2; half++) {
                const uint8_t *q = qs + half * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl = d_all * (float)((int)sc_i8[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int q2 = (q[l] >> shift) & 3;
                        int sub = (hmask[l] & m) ? 0 : 4;
                        *y++ = dl * (float)(q2 - sub);
                    }
                    dl = d_all * (float)((int)sc_i8[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int q2 = (q[16 + l] >> shift) & 3;
                        int sub = (hmask[16 + l] & m) ? 0 : 4;
                        *y++ = dl * (float)(q2 - sub);
                    }
                    shift += 2;
                    m = (uint8_t)(m << 1);
                }
            }
        }
        return;
    }
    if (tid == 12) {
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
    if (tid == 13) {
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
    if (tid == 14) {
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
                const int8_t  *sc = sc_base + chunk * 8;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                    yo[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    yo[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    yo[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    yo[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
            }
        }
        return;
    }
    memset(out, 0, (size_t)n * sizeof(float));
}

/* Exact F64 reference dot product used by Phase 1 parity unit tests (`test-dequant`). */
float axm_ffi_vec_dot_quant_f32(const uint8_t *buf, int64_t off, int64_t tid, const float *x, int64_t x_off, int64_t n) {
    if (!buf || !x || n <= 0) return 0.0f;
    const float *xp = x + x_off;
    float stack_w[2048];
    float *w = (n <= 2048) ? stack_w : (float *)malloc((size_t)n * sizeof(float));
    if (!w) return 0.0f;
    axm_ffi_dequant_row(buf, off, tid, w, n);
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) acc += (double)w[i] * (double)xp[i];
    if (w != stack_w) free(w);
    return (float)acc;
}

/* ============================================================================
 * Activation Quantization (quantize x ONCE per group: Q8_0 or Q8_K)
 * ============================================================================ */

static void quantize_row_q8_0(const float *x, axm_q8_0_blk *y, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? (127.0f / amax) : 0.0f;
        y[b].d = d;
        int32_t bsum = 0;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[b].qs[j] = (int8_t)q;
            bsum += q;
        }
        y[b].bsum = bsum;
    }
}

static void quantize_row_q8_K(const float *x, axm_q8_K_blk *y, int64_t n) {
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 256;
        float max_abs = 0.0f;
        float signed_max = 0.0f;
        for (int j = 0; j < 256; j++) {
            float ax = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (ax > max_abs) {
                max_abs = ax;
                signed_max = xb[j];
            }
        }
        if (max_abs == 0.0f) {
            y[b].d = 0.0f;
            memset(y[b].bsums, 0, sizeof(y[b].bsums));
            memset(y[b].qs, 0, sizeof(y[b].qs));
            continue;
        }
        float iscale = -127.0f / signed_max;
        y[b].d = 1.0f / iscale;
        for (int j = 0; j < 256; j++) {
            int q = (int)lrintf(xb[j] * iscale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[b].qs[j] = (int8_t)q;
        }
        for (int s = 0; s < 16; s++) {
            int sum = 0;
            const int8_t *qp = y[b].qs + s * 16;
            for (int l = 0; l < 16; l++) sum += qp[l];
            y[b].bsums[s] = (int16_t)sum;
        }
    }
}

/* ============================================================================
 * Scalar Reference Int8 Dot Products (portable fallback for ALL 12 types)
 * ============================================================================ */

static float dot_f32_scalar(const float *w, const float *x, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static float dot_f16_scalar(const uint8_t *w, const float *x, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++) sum += fp16_to_f32_scalar(ld_u16(w + i * 2)) * x[i];
    return sum;
}

static float dot_bf16_scalar(const uint8_t *w, const float *x, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++) sum += bf16_to_f32(ld_u16(w + i * 2)) * x[i];
    return sum;
}

static float dot_q8_0_scalar(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 34;
        const int8_t *wq = (const int8_t *)(bp + 2);
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)wq[j] * (int32_t)x[b].qs[j];
        acc += fp16_to_f32_scalar(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

static float dot_q4_0_scalar(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 18;
        const uint8_t *qs = bp + 2;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int32_t)(qs[j] & 0x0F) * (int32_t)x[b].qs[j];
            s += (int32_t)(qs[j] >> 4)   * (int32_t)x[b].qs[j + 16];
        }
        s -= 8 * x[b].bsum;
        acc += fp16_to_f32_scalar(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

static float dot_q4_1_scalar(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 20;
        float dw = fp16_to_f32_scalar(ld_u16(bp));
        float mw = fp16_to_f32_scalar(ld_u16(bp + 2));
        const uint8_t *qs = bp + 4;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int32_t)(qs[j] & 0x0F) * (int32_t)x[b].qs[j];
            s += (int32_t)(qs[j] >> 4)   * (int32_t)x[b].qs[j + 16];
        }
        acc += x[b].d * (dw * (float)s + mw * (float)x[b].bsum);
    }
    return acc;
}

static float dot_q5_0_scalar(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 22;
        uint32_t qh = ld_u32(bp + 2);
        const uint8_t *qs = bp + 6;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            int x0 = (int)((qs[j] & 0x0F) | (((qh >> j) & 1U) << 4));
            int x1 = (int)((qs[j] >> 4)   | (((qh >> (j + 16)) & 1U) << 4));
            s += x0 * (int32_t)x[b].qs[j] + x1 * (int32_t)x[b].qs[j + 16];
        }
        s -= 16 * x[b].bsum;
        acc += fp16_to_f32_scalar(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

static float dot_q5_1_scalar(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 24;
        float dw = fp16_to_f32_scalar(ld_u16(bp));
        float mw = fp16_to_f32_scalar(ld_u16(bp + 2));
        uint32_t qh = ld_u32(bp + 4);
        const uint8_t *qs = bp + 8;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            int x0 = (int)((qs[j] & 0x0F) | (((qh >> j) & 1U) << 4));
            int x1 = (int)((qs[j] >> 4)   | (((qh >> (j + 16)) & 1U) << 4));
            s += x0 * (int32_t)x[b].qs[j] + x1 * (int32_t)x[b].qs[j + 16];
        }
        acc += x[b].d * (dw * (float)s + mw * (float)x[b].bsum);
    }
    return acc;
}

static float dot_q2_K_scalar(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 84;
        const uint8_t *scales = bp;
        const uint8_t *qs = bp + 16;
        float d = fp16_to_f32_scalar(ld_u16(bp + 80));
        float dmin = fp16_to_f32_scalar(ld_u16(bp + 82));
        const int8_t *xq = x[b].qs;
        int32_t summs = 0, isum = 0, is = 0;
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + half * 32;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = scales[is];
                summs += (int32_t)(sc0 >> 4) * (int32_t)x[b].bsums[is];
                int32_t s0 = 0;
                for (int l = 0; l < 16; l++) s0 += (int32_t)((q[l] >> shift) & 3) * (int32_t)xq[l];
                isum += (int32_t)(sc0 & 0x0F) * s0;
                is++;
                xq += 16;

                uint8_t sc1 = scales[is];
                summs += (int32_t)(sc1 >> 4) * (int32_t)x[b].bsums[is];
                int32_t s1 = 0;
                for (int l = 0; l < 16; l++) s1 += (int32_t)((q[16 + l] >> shift) & 3) * (int32_t)xq[l];
                isum += (int32_t)(sc1 & 0x0F) * s1;
                is++;
                xq += 16;
                shift += 2;
            }
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

static float dot_q3_K_scalar(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 110;
        const uint8_t *hmask = bp;
        const uint8_t *qs = bp + 32;
        int8_t sc_i8[16];
        unpack_q3_scales(bp + 96, sc_i8);
        float d_all = fp16_to_f32_scalar(ld_u16(bp + 108));
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, is = 0;
        uint8_t m = 1;
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + half * 32;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int32_t s0 = 0, s1 = 0;
                for (int l = 0; l < 16; l++) {
                    int w0 = ((q[l] >> shift) & 3) - ((hmask[l] & m) ? 0 : 4);
                    s0 += w0 * (int32_t)xq[l];
                }
                isum += (int32_t)((int)sc_i8[is++] - 32) * s0;
                xq += 16;
                for (int l = 0; l < 16; l++) {
                    int w1 = ((q[16 + l] >> shift) & 3) - ((hmask[16 + l] & m) ? 0 : 4);
                    s1 += w1 * (int32_t)xq[l];
                }
                isum += (int32_t)((int)sc_i8[is++] - 32) * s1;
                xq += 16;
                shift += 2;
                m = (uint8_t)(m << 1);
            }
        }
        sumf += d_all * x[b].d * (float)isum;
    }
    return sumf;
}

static float dot_q4_K_scalar(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 144;
        float d = fp16_to_f32_scalar(ld_u16(bp));
        float dmin = fp16_to_f32_scalar(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qs = bp + 16;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            int32_t s0 = 0, s1 = 0;
            const uint8_t *q = qs + j * 32;
            for (int l = 0; l < 32; l++) {
                s0 += (int32_t)(q[l] & 0x0F) * (int32_t)xq[l];
                s1 += (int32_t)(q[l] >> 4)   * (int32_t)xq[l + 32];
            }
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

static float dot_q5_K_scalar(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 176;
        float d = fp16_to_f32_scalar(ld_u16(bp));
        float dmin = fp16_to_f32_scalar(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qh = bp + 16;
        const uint8_t *qs = bp + 48;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            int32_t s0 = 0, s1 = 0;
            const uint8_t *ql = qs + j * 32;
            for (int l = 0; l < 32; l++) {
                int w0 = (int)(ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int w1 = (int)(ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                s0 += w0 * (int32_t)xq[l];
                s1 += w1 * (int32_t)xq[l + 32];
            }
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

static float dot_q6_K_scalar(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 210;
        const uint8_t *ql_base = bp;
        const uint8_t *qh_base = bp + 128;
        const int8_t *sc_base = (const int8_t *)(bp + 192);
        float d = fp16_to_f32_scalar(ld_u16(bp + 208));
        int32_t isum = 0;
        for (int chunk = 0; chunk < 2; chunk++) {
            const uint8_t *ql = ql_base + chunk * 64;
            const uint8_t *qh = qh_base + chunk * 32;
            const int8_t  *sc = sc_base + chunk * 8;
            const int8_t  *xq = x[b].qs + chunk * 128;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                isum += (int32_t)sc[is + 0] * q1 * (int32_t)xq[l +  0];
                isum += (int32_t)sc[is + 2] * q2 * (int32_t)xq[l + 32];
                isum += (int32_t)sc[is + 4] * q3 * (int32_t)xq[l + 64];
                isum += (int32_t)sc[is + 6] * q4 * (int32_t)xq[l + 96];
            }
        }
        sumf += d * x[b].d * (float)isum;
    }
    return sumf;
}

/* ============================================================================
 * x86_64 AVX2 + FMA + F16C Int8xInt8 Kernels (runtime dispatched!)
 * ============================================================================ */

#if defined(AXM_X86_DISPATCH)

AXM_TARGET_AVX2 static inline float hsum_f32_8_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

AXM_TARGET_AVX2 static inline int32_t hsum_i32_8_avx2(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* Exact u8 x s8 -> i32 dot product over 32 bytes (zero saturation risk for u <= 128, |s| <= 127) */
AXM_TARGET_AVX2 static inline int32_t dot_u8_s8_32_avx2(__m256i u, __m256i s) {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum_i32_8_avx2(p32);
}

/* Exact u8 x s8 -> i32 dot product over 16 bytes */
AXM_TARGET_AVX2 static inline int32_t dot_u8_s8_16_avx2(__m128i u, __m128i s) {
    __m128i p16 = _mm_maddubs_epi16(u, s);
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    p32 = _mm_add_epi32(p32, _mm_srli_si128(p32, 8));
    p32 = _mm_add_epi32(p32, _mm_srli_si128(p32, 4));
    return _mm_cvtsi128_si32(p32);
}

/* Expand 16-bit mask into 16 bytes: bit i set -> 0x10, else 0x00 */
AXM_TARGET_AVX2 static inline __m128i expand_q5_hi16_avx2(uint16_t mask) {
    static const uint8_t bmask[16] = {
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,
        0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80
    };
    __m128i dup = _mm_set_epi8(
        (char)(mask >> 8),(char)(mask >> 8),(char)(mask >> 8),(char)(mask >> 8),
        (char)(mask >> 8),(char)(mask >> 8),(char)(mask >> 8),(char)(mask >> 8),
        (char)(mask & 0xFF),(char)(mask & 0xFF),(char)(mask & 0xFF),(char)(mask & 0xFF),
        (char)(mask & 0xFF),(char)(mask & 0xFF),(char)(mask & 0xFF),(char)(mask & 0xFF)
    );
    __m128i bm = _mm_loadu_si128((const __m128i *)bmask);
    __m128i nz = _mm_cmpeq_epi8(_mm_and_si128(dup, bm), bm);
    return _mm_and_si128(nz, _mm_set1_epi8(0x10));
}

AXM_TARGET_AVX2 static inline __m256i unpack_q4_32_avx2(const uint8_t *qs) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo = _mm_and_si128(raw, m0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_set_m128i(hi, lo);
}

AXM_TARGET_AVX2 static inline __m256i unpack_q5_32_avx2(const uint8_t *qs, uint32_t qh) {
    __m256i q4 = unpack_q4_32_avx2(qs);
    __m128i h0 = expand_q5_hi16_avx2((uint16_t)(qh & 0xFFFFU));
    __m128i h1 = expand_q5_hi16_avx2((uint16_t)(qh >> 16));
    return _mm256_or_si256(q4, _mm256_set_m128i(h1, h0));
}

AXM_TARGET_AVX2 static inline float dot_f32_avx2(const float *w, const float *x, int64_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i),     a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    for (; i + 8 <= n; i += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    float s = hsum_f32_8_avx2(a0);
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

AXM_TARGET_AVX2 static inline float dot_f16_avx2(const uint8_t *w, const float *x, int64_t n) {
    __m256 a = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i * 2)));
        a = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), a);
    }
    float s = hsum_f32_8_avx2(a);
    for (; i < n; i++) s += _cvtsh_ss(ld_u16(w + i * 2)) * x[i];
    return s;
}

AXM_TARGET_AVX2 static inline float dot_bf16_avx2(const uint8_t *w, const float *x, int64_t n) {
    __m256 a = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i * 2))), 16);
        a = _mm256_fmadd_ps(_mm256_castsi256_ps(u), _mm256_loadu_ps(x + i), a);
    }
    float s = hsum_f32_8_avx2(a);
    for (; i < n; i++) s += bf16_to_f32(ld_u16(w + i * 2)) * x[i];
    return s;
}

AXM_TARGET_AVX2 static inline float dot_q8_0_avx2(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 34), _MM_HINT_T0);
        const uint8_t *bp = w + b * 34;
        __m256i vw = _mm256_loadu_si256((const __m256i *)(bp + 2));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        int32_t s = dot_u8_s8_32_avx2(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw));
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

AXM_TARGET_AVX2 static inline float dot_q4_0_avx2(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 18), _MM_HINT_T0);
        const uint8_t *bp = w + b * 18;
        __m256i wu = unpack_q4_32_avx2(bp + 2);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        int32_t s = dot_u8_s8_32_avx2(wu, vx) - 8 * x[b].bsum;
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

AXM_TARGET_AVX2 static inline float dot_q4_1_avx2(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 20), _MM_HINT_T0);
        const uint8_t *bp = w + b * 20;
        __m256i wu = unpack_q4_32_avx2(bp + 4);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        int32_t s = dot_u8_s8_32_avx2(wu, vx);
        float dw = _cvtsh_ss(ld_u16(bp));
        float mw = _cvtsh_ss(ld_u16(bp + 2));
        acc += x[b].d * (dw * (float)s + mw * (float)x[b].bsum);
    }
    return acc;
}

AXM_TARGET_AVX2 static inline float dot_q5_0_avx2(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 22), _MM_HINT_T0);
        const uint8_t *bp = w + b * 22;
        __m256i wu = unpack_q5_32_avx2(bp + 6, ld_u32(bp + 2));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        int32_t s = dot_u8_s8_32_avx2(wu, vx) - 16 * x[b].bsum;
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

AXM_TARGET_AVX2 static inline float dot_q5_1_avx2(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 24), _MM_HINT_T0);
        const uint8_t *bp = w + b * 24;
        __m256i wu = unpack_q5_32_avx2(bp + 8, ld_u32(bp + 4));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        int32_t s = dot_u8_s8_32_avx2(wu, vx);
        float dw = _cvtsh_ss(ld_u16(bp));
        float mw = _cvtsh_ss(ld_u16(bp + 2));
        acc += x[b].d * (dw * (float)s + mw * (float)x[b].bsum);
    }
    return acc;
}

AXM_TARGET_AVX2 static inline float dot_q2_K_avx2(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m128i m03 = _mm_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 84), _MM_HINT_T0);
        const uint8_t *bp = w + b * 84;
        const uint8_t *scales = bp;
        const uint8_t *qs = bp + 16;
        float d = _cvtsh_ss(ld_u16(bp + 80));
        float dmin = _cvtsh_ss(ld_u16(bp + 82));
        const int8_t *xq = x[b].qs;
        int32_t summs = 0, isum = 0, is = 0;
        for (int half = 0; half < 2; half++) {
            __m128i q0 = _mm_loadu_si128((const __m128i *)(qs + half * 32));
            __m128i q1 = _mm_loadu_si128((const __m128i *)(qs + half * 32 + 16));
            for (int j = 0; j < 4; j++) {
                __m128i w0 = _mm_and_si128(q0, m03);
                __m128i w1 = _mm_and_si128(q1, m03);
                int32_t s0 = dot_u8_s8_16_avx2(w0, _mm_loadu_si128((const __m128i *)xq));
                int32_t s1 = dot_u8_s8_16_avx2(w1, _mm_loadu_si128((const __m128i *)(xq + 16)));
                uint8_t sc0 = scales[is], sc1 = scales[is + 1];
                isum += (int32_t)(sc0 & 0x0F) * s0 + (int32_t)(sc1 & 0x0F) * s1;
                summs += (int32_t)(sc0 >> 4) * (int32_t)x[b].bsums[is] +
                         (int32_t)(sc1 >> 4) * (int32_t)x[b].bsums[is + 1];
                q0 = _mm_srli_epi16(q0, 2);
                q1 = _mm_srli_epi16(q1, 2);
                is += 2;
                xq += 32;
            }
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_AVX2 static inline float dot_q3_K_avx2(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i four = _mm_set1_epi8(4);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 110), _MM_HINT_T0);
        const uint8_t *bp = w + b * 110;
        __m128i h0 = _mm_loadu_si128((const __m128i *)bp);
        __m128i h1 = _mm_loadu_si128((const __m128i *)(bp + 16));
        const uint8_t *qs = bp + 32;
        int8_t sc_i8[16];
        unpack_q3_scales(bp + 96, sc_i8);
        float d_all = _cvtsh_ss(ld_u16(bp + 108));
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, is = 0;
        uint8_t m = 1;
        for (int half = 0; half < 2; half++) {
            __m128i q0 = _mm_loadu_si128((const __m128i *)(qs + half * 32));
            __m128i q1 = _mm_loadu_si128((const __m128i *)(qs + half * 32 + 16));
            for (int j = 0; j < 4; j++) {
                __m128i mm = _mm_set1_epi8((char)m);
                /* (q2 + (hbit ? 4 : 0)) in [0..7] => exact q3 = u - 4 */
                __m128i hb0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, mm), mm), four);
                __m128i hb1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, mm), mm), four);
                __m128i u0 = _mm_or_si128(_mm_and_si128(q0, m03), hb0);
                __m128i u1 = _mm_or_si128(_mm_and_si128(q1, m03), hb1);
                int32_t s0 = dot_u8_s8_16_avx2(u0, _mm_loadu_si128((const __m128i *)xq)) - 4 * (int32_t)x[b].bsums[is];
                int32_t s1 = dot_u8_s8_16_avx2(u1, _mm_loadu_si128((const __m128i *)(xq + 16))) - 4 * (int32_t)x[b].bsums[is + 1];
                isum += (int32_t)((int)sc_i8[is] - 32) * s0 + (int32_t)((int)sc_i8[is + 1] - 32) * s1;
                q0 = _mm_srli_epi16(q0, 2);
                q1 = _mm_srli_epi16(q1, 2);
                is += 2;
                xq += 32;
                m = (uint8_t)(m << 1);
            }
        }
        sumf += d_all * x[b].d * (float)isum;
    }
    return sumf;
}

AXM_TARGET_AVX2 static inline float dot_q4_K_avx2(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 144), _MM_HINT_T0);
        const uint8_t *bp = w + b * 144;
        float d = _cvtsh_ss(ld_u16(bp));
        float dmin = _cvtsh_ss(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qs = bp + 16;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        for (int j = 0; j < 4; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            __m256i ql = _mm256_and_si256(q, m0f);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
            int32_t s0 = dot_u8_s8_32_avx2(ql, _mm256_loadu_si256((const __m256i *)xq));
            int32_t s1 = dot_u8_s8_32_avx2(qh, _mm256_loadu_si256((const __m256i *)(xq + 32)));
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_AVX2 static inline float dot_q5_K_avx2(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 176), _MM_HINT_T0);
        const uint8_t *bp = w + b * 176;
        float d = _cvtsh_ss(ld_u16(bp));
        float dmin = _cvtsh_ss(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        __m256i qh = _mm256_loadu_si256((const __m256i *)(bp + 16));
        const uint8_t *qs = bp + 48;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            __m256i mu1 = _mm256_set1_epi8((char)u1);
            __m256i mu2 = _mm256_set1_epi8((char)u2);
            __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mu1), mu1), bit16);
            __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mu2), mu2), bit16);
            __m256i w0 = _mm256_or_si256(_mm256_and_si256(q, m0f), h0);
            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), h1);
            int32_t s0 = dot_u8_s8_32_avx2(w0, _mm256_loadu_si256((const __m256i *)xq));
            int32_t s1 = dot_u8_s8_32_avx2(w1, _mm256_loadu_si256((const __m256i *)(xq + 32)));
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_AVX2 static inline float dot_q6_K_avx2(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 210), _MM_HINT_T0);
        const uint8_t *bp = w + b * 210;
        const uint8_t *ql_base = bp;
        const uint8_t *qh_base = bp + 128;
        const int8_t *sc_base = (const int8_t *)(bp + 192);
        float d = _cvtsh_ss(ld_u16(bp + 208));
        int32_t isum = 0;
        for (int chunk = 0; chunk < 2; chunk++) {
            const uint8_t *ql = ql_base + chunk * 64;
            const uint8_t *qh = qh_base + chunk * 32;
            const int8_t  *sc = sc_base + chunk * 8;
            const int8_t  *xq = x[b].qs + chunk * 128;
            const int16_t *bs = x[b].bsums + chunk * 8;
            for (int is = 0; is < 2; is++) {
                int loff = is * 16;
                __m128i ql0 = _mm_loadu_si128((const __m128i *)(ql + loff));
                __m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + 32 + loff));
                __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + loff));
                __m128i u1 = _mm_or_si128(_mm_and_si128(ql0, m0f), _mm_slli_epi16(_mm_and_si128(qhv, m03), 4));
                __m128i u2 = _mm_or_si128(_mm_and_si128(ql1, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4));
                __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4));
                __m128i u4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4));
                int32_t s1 = dot_u8_s8_16_avx2(u1, _mm_loadu_si128((const __m128i *)(xq + loff)))      - 32 * (int32_t)bs[is + 0];
                int32_t s2 = dot_u8_s8_16_avx2(u2, _mm_loadu_si128((const __m128i *)(xq + 32 + loff))) - 32 * (int32_t)bs[is + 2];
                int32_t s3 = dot_u8_s8_16_avx2(u3, _mm_loadu_si128((const __m128i *)(xq + 64 + loff))) - 32 * (int32_t)bs[is + 4];
                int32_t s4 = dot_u8_s8_16_avx2(u4, _mm_loadu_si128((const __m128i *)(xq + 96 + loff))) - 32 * (int32_t)bs[is + 6];
                isum += (int32_t)sc[is + 0] * s1 + (int32_t)sc[is + 2] * s2 +
                        (int32_t)sc[is + 4] * s3 + (int32_t)sc[is + 6] * s4;
            }
        }
        sumf += d * x[b].d * (float)isum;
    }
    return sumf;
}

/* ============================================================================
 * x86_64 AVX-512 VNNI Int8xInt8 Kernels (_mm512_dpbusd_epi32, 4-way unrolled)
 * ============================================================================ */

AXM_TARGET_VNNI static inline int32_t dpbusd_64_vnni(__m512i u, __m512i s) {
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
    return _mm512_reduce_add_epi32(acc);
}

AXM_TARGET_VNNI static inline int32_t dpbusd_32_vnni(__m256i u, __m256i s) {
    __m512i u5 = _mm512_castsi256_si512(u);
    __m512i s5 = _mm512_castsi256_si512(s);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u5, s5);
    return _mm256_cvtsi256_si32(_mm256_add_epi32(
        _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm256_permute2x128_si256(_mm512_castsi512_si256(acc), _mm512_castsi512_si256(acc), 1)),
        _mm256_shuffle_epi32(_mm256_add_epi32(_mm512_castsi512_si256(acc), _mm256_permute2x128_si256(_mm512_castsi512_si256(acc), _mm512_castsi512_si256(acc), 1)), 0x4E)
    ));
}

/* Sum lower 32 bytes of a dpbusd accumulator quickly via 256-bit extract */
AXM_TARGET_VNNI static inline int32_t hsum_i32_8_vnni(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

AXM_TARGET_VNNI static inline float dot_f32_vnni(const float *w, const float *x, int64_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i),      _mm512_loadu_ps(x + i),      a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), _mm512_loadu_ps(x + i + 16), a1);
    }
    a0 = _mm512_add_ps(a0, a1);
    for (; i + 16 <= n; i += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a0);
    float s = _mm512_reduce_add_ps(a0);
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

AXM_TARGET_VNNI static inline float dot_f16_vnni(const uint8_t *w, const float *x, int64_t n) {
    __m512 a = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 wf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w + i * 2)));
        a = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + i), a);
    }
    float s = _mm512_reduce_add_ps(a);
    for (; i < n; i++) s += _cvtsh_ss(ld_u16(w + i * 2)) * x[i];
    return s;
}

AXM_TARGET_VNNI static inline float dot_bf16_vnni(const uint8_t *w, const float *x, int64_t n) {
    __m512 a = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + i * 2))), 16);
        a = _mm512_fmadd_ps(_mm512_castsi512_ps(u), _mm512_loadu_ps(x + i), a);
    }
    float s = _mm512_reduce_add_ps(a);
    for (; i < n; i++) s += bf16_to_f32(ld_u16(w + i * 2)) * x[i];
    return s;
}

AXM_TARGET_VNNI static inline float dot_q8_0_vnni(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 34), _MM_HINT_T0);
        const uint8_t *bp = w + b * 34;
        __m256i vw = _mm256_loadu_si256((const __m256i *)(bp + 2));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i aw = _mm256_sign_epi8(vw, vw);
        __m256i sx = _mm256_sign_epi8(vx, vw);
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sx);
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)hsum_i32_8_vnni(p);
    }
    return acc;
}

AXM_TARGET_VNNI static inline __m256i unpack_q4_32_vnni(const uint8_t *qs) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
}

AXM_TARGET_VNNI static inline __m256i unpack_q5_32_vnni(const uint8_t *qs, uint32_t qh) {
    __m256i q4 = unpack_q4_32_vnni(qs);
    __mmask32 k = (__mmask32)qh;
    return _mm256_or_si256(q4, _mm256_maskz_mov_epi8(k, _mm256_set1_epi8(0x10)));
}

AXM_TARGET_VNNI static inline float dot_q4_0_vnni(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 18), _MM_HINT_T0);
        const uint8_t *bp = w + b * 18;
        __m256i wu = unpack_q4_32_vnni(bp + 2);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, vx);
        int32_t s = hsum_i32_8_vnni(p) - 8 * x[b].bsum;
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

AXM_TARGET_VNNI static inline float dot_q4_1_vnni(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 20), _MM_HINT_T0);
        const uint8_t *bp = w + b * 20;
        __m256i wu = unpack_q4_32_vnni(bp + 4);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, vx);
        float dw = _cvtsh_ss(ld_u16(bp));
        float mw = _cvtsh_ss(ld_u16(bp + 2));
        acc += x[b].d * (dw * (float)hsum_i32_8_vnni(p) + mw * (float)x[b].bsum);
    }
    return acc;
}

AXM_TARGET_VNNI static inline float dot_q5_0_vnni(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 22), _MM_HINT_T0);
        const uint8_t *bp = w + b * 22;
        __m256i wu = unpack_q5_32_vnni(bp + 6, ld_u32(bp + 2));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, vx);
        int32_t s = hsum_i32_8_vnni(p) - 16 * x[b].bsum;
        acc += _cvtsh_ss(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}

AXM_TARGET_VNNI static inline float dot_q5_1_vnni(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 24), _MM_HINT_T0);
        const uint8_t *bp = w + b * 24;
        __m256i wu = unpack_q5_32_vnni(bp + 8, ld_u32(bp + 4));
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, vx);
        float dw = _cvtsh_ss(ld_u16(bp));
        float mw = _cvtsh_ss(ld_u16(bp + 2));
        acc += x[b].d * (dw * (float)hsum_i32_8_vnni(p) + mw * (float)x[b].bsum);
    }
    return acc;
}

AXM_TARGET_VNNI static inline float dot_q4_K_vnni(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 144), _MM_HINT_T0);
        const uint8_t *bp = w + b * 144;
        float d = _cvtsh_ss(ld_u16(bp));
        float dmin = _cvtsh_ss(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        const uint8_t *qs = bp + 16;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        for (int j = 0; j < 4; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            __m512i wpair = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
            wpair = _mm512_and_si512(wpair, m0f);
            __m512i xpair = _mm512_loadu_si512((const void *)xq);
            __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wpair, xpair);
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            int32_t s0 = hsum_i32_8_vnni(_mm512_castsi512_si256(p));
            int32_t s1 = hsum_i32_8_vnni(_mm512_extracti64x4_epi64(p, 1));
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_VNNI static inline float dot_q5_K_vnni(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i bit16 = _mm512_set1_epi8(0x10);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 176), _MM_HINT_T0);
        const uint8_t *bp = w + b * 176;
        float d = _cvtsh_ss(ld_u16(bp));
        float dmin = _cvtsh_ss(ld_u16(bp + 2));
        const uint8_t *scales = bp + 4;
        __m256i qh = _mm256_loadu_si256((const __m256i *)(bp + 16));
        __m512i qh5 = _mm512_inserti64x4(_mm512_castsi256_si512(qh), qh, 1);
        const uint8_t *qs = bp + 48;
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, summs = 0, is = 0;
        for (int j = 0; j < 4; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            __m512i wpair = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
            wpair = _mm512_and_si512(wpair, m0f);
            __mmask64 km = _mm512_test_epi8_mask(qh5, _mm512_set1_epi8((char)(1 << (j * 2))));
            /* Extract low 32 mask for first half, shift mask for second half */
            uint32_t lo_m = (uint32_t)(km & 0xFFFFFFFFULL);
            __mmask64 km2 = _mm512_test_epi8_mask(qh5, _mm512_set1_epi8((char)(2 << (j * 2))));
            uint32_t hi_m = (uint32_t)(km2 >> 32);
            __mmask64 comb = (__mmask64)lo_m | ((__mmask64)hi_m << 32);
            wpair = _mm512_or_si512(wpair, _mm512_maskz_mov_epi8(comb, bit16));
            __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wpair, _mm512_loadu_si512((const void *)xq));
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(is + 0, scales, &sc0, &mn0);
            get_scale_min_k4(is + 1, scales, &sc1, &mn1);
            int32_t s0 = hsum_i32_8_vnni(_mm512_castsi512_si256(p));
            int32_t s1 = hsum_i32_8_vnni(_mm512_extracti64x4_epi64(p, 1));
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            int32_t bs0 = (int32_t)x[b].bsums[is * 2] + (int32_t)x[b].bsums[is * 2 + 1];
            int32_t bs1 = (int32_t)x[b].bsums[is * 2 + 2] + (int32_t)x[b].bsums[is * 2 + 3];
            summs += (int32_t)mn0 * bs0 + (int32_t)mn1 * bs1;
            xq += 64;
            is += 2;
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_VNNI static inline float dot_q2_K_vnni(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 84), _MM_HINT_T0);
        const uint8_t *bp = w + b * 84;
        const uint8_t *scales = bp;
        const uint8_t *qs = bp + 16;
        float d = _cvtsh_ss(ld_u16(bp + 80));
        float dmin = _cvtsh_ss(ld_u16(bp + 82));
        const int8_t *xq = x[b].qs;
        int32_t summs = 0, isum = 0, is = 0;
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __m256i wu = _mm256_and_si256(q, m03);
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)xq));
                __m128i lo = _mm256_castsi256_si128(p);
                __m128i hi = _mm256_extracti128_si256(p, 1);
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
                uint8_t sc0 = scales[is], sc1 = scales[is + 1];
                isum += (int32_t)(sc0 & 0x0F) * _mm_cvtsi128_si32(lo) +
                        (int32_t)(sc1 & 0x0F) * _mm_cvtsi128_si32(hi);
                summs += (int32_t)(sc0 >> 4) * (int32_t)x[b].bsums[is] +
                         (int32_t)(sc1 >> 4) * (int32_t)x[b].bsums[is + 1];
                q = _mm256_srli_epi16(q, 2);
                is += 2;
                xq += 32;
            }
        }
        sumf += x[b].d * (d * (float)isum - dmin * (float)summs);
    }
    return sumf;
}

AXM_TARGET_VNNI static inline float dot_q3_K_vnni(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i four = _mm256_set1_epi8(4);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 110), _MM_HINT_T0);
        const uint8_t *bp = w + b * 110;
        __m256i hm = _mm256_loadu_si256((const __m256i *)bp);
        const uint8_t *qs = bp + 32;
        int8_t sc_i8[16];
        unpack_q3_scales(bp + 96, sc_i8);
        float d_all = _cvtsh_ss(ld_u16(bp + 108));
        const int8_t *xq = x[b].qs;
        int32_t isum = 0, is = 0;
        uint8_t m = 1;
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __mmask32 km = _mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)m));
                __m256i qlo = _mm256_and_si256(q, m03);
                __m256i wu = _mm256_or_si256(qlo, _mm256_maskz_mov_epi8(km, four));
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)xq));
                __m128i lo = _mm256_castsi256_si128(p);
                __m128i hi = _mm256_extracti128_si256(p, 1);
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
                int32_t s0 = _mm_cvtsi128_si32(lo) - 4 * (int32_t)x[b].bsums[is];
                int32_t s1 = _mm_cvtsi128_si32(hi) - 4 * (int32_t)x[b].bsums[is + 1];
                isum += (int32_t)((int)sc_i8[is] - 32) * s0 + (int32_t)((int)sc_i8[is + 1] - 32) * s1;
                q = _mm256_srli_epi16(q, 2);
                is += 2;
                xq += 32;
                m = (uint8_t)(m << 1);
            }
        }
        sumf += d_all * x[b].d * (float)isum;
    }
    return sumf;
}

AXM_TARGET_VNNI static inline float dot_q6_K_vnni(const uint8_t *w, const axm_q8_K_blk *x, int64_t nb) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(w + (b + 2) * 210), _MM_HINT_T0);
        const uint8_t *bp = w + b * 210;
        const uint8_t *ql_base = bp;
        const uint8_t *qh_base = bp + 128;
        const int8_t *sc_base = (const int8_t *)(bp + 192);
        float d = _cvtsh_ss(ld_u16(bp + 208));
        int32_t isum = 0;
        for (int chunk = 0; chunk < 2; chunk++) {
            const uint8_t *ql = ql_base + chunk * 64;
            const uint8_t *qh = qh_base + chunk * 32;
            const int8_t  *sc = sc_base + chunk * 8;
            const int8_t  *xq = x[b].qs + chunk * 128;
            const int16_t *bs = x[b].bsums + chunk * 8;
            __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
            __m256i u[4];
            u[0] = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
            u[1] = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
            u[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
            u[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
            for (int k = 0; k < 4; k++) {
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u[k], _mm256_loadu_si256((const __m256i *)(xq + k * 32)));
                __m128i lo = _mm256_castsi256_si128(p);
                __m128i hi = _mm256_extracti128_si256(p, 1);
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
                isum += (int32_t)sc[k * 2 + 0] * (_mm_cvtsi128_si32(lo) - 32 * (int32_t)bs[k * 2 + 0]);
                isum += (int32_t)sc[k * 2 + 1] * (_mm_cvtsi128_si32(hi) - 32 * (int32_t)bs[k * 2 + 1]);
            }
        }
        sumf += d * x[b].d * (float)isum;
    }
    return sumf;
}

#endif /* AXM_X86_DISPATCH */

/* ============================================================================
 * ARM64 NEON + DotProd / I8MM Helpers
 * ============================================================================ */

#if defined(__ARM_NEON)
static inline int32_t dot_u8_s8_16_neon(uint8x16_t u, int8x16_t s) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    acc = vusdotq_s32(acc, u, s);
    return vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vreinterpret_s8_u8(vget_low_u8(u)), vget_low_s8(s));
    int16x8_t p1 = vmull_s8(vreinterpret_s8_u8(vget_high_u8(u)), vget_high_s8(s));
    return vaddvq_s32(vpaddlq_s16(vaddq_s16(p0, p1)));
#endif
}

static float dot_q8_0_neon(const uint8_t *w, const axm_q8_0_blk *x, int64_t nb) {
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *bp = w + b * 34;
        const int8_t *wq = (const int8_t *)(bp + 2);
        int32_t s = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t v = vdupq_n_s32(0);
        v = vdotq_s32(v, vld1q_s8(wq),      vld1q_s8(x[b].qs));
        v = vdotq_s32(v, vld1q_s8(wq + 16), vld1q_s8(x[b].qs + 16));
        s = vaddvq_s32(v);
#else
        for (int j = 0; j < 32; j++) s += (int32_t)wq[j] * (int32_t)x[b].qs[j];
#endif
        acc += fp16_to_f32_scalar(ld_u16(bp)) * x[b].d * (float)s;
    }
    return acc;
}
#endif

/* ============================================================================
 * Unified Row-Dot Dispatch (4-row register-blocked GEMV + 4x4 Batched GEMM)
 * ============================================================================ */

static inline int is_q8_0_family(int64_t tid) {
    return tid == 2 || tid == 3 || tid == 6 || tid == 7 || tid == 8;
}

static inline int is_q8_K_family(int64_t tid) {
    return tid == 10 || tid == 11 || tid == 12 || tid == 13 || tid == 14;
}

static float dispatch_dot_row(
    const uint8_t *rp, int64_t tid, int64_t cols,
    const float *x_f32, const axm_q8_0_blk *q8_0, const axm_q8_K_blk *q8_K, int isa
) {
#if defined(AXM_X86_DISPATCH)
    if (isa == AXM_ISA_VNNI) {
        switch (tid) {
            case 0:  return dot_f32_vnni((const float *)rp, x_f32, cols);
            case 1:  return dot_f16_vnni(rp, x_f32, cols);
            case 30: return dot_bf16_vnni(rp, x_f32, cols);
            case 2:  return dot_q4_0_vnni(rp, q8_0, cols / 32);
            case 3:  return dot_q4_1_vnni(rp, q8_0, cols / 32);
            case 6:  return dot_q5_0_vnni(rp, q8_0, cols / 32);
            case 7:  return dot_q5_1_vnni(rp, q8_0, cols / 32);
            case 8:  return dot_q8_0_vnni(rp, q8_0, cols / 32);
            case 10: return dot_q2_K_vnni(rp, q8_K, cols / 256);
            case 11: return dot_q3_K_vnni(rp, q8_K, cols / 256);
            case 12: return dot_q4_K_vnni(rp, q8_K, cols / 256);
            case 13: return dot_q5_K_vnni(rp, q8_K, cols / 256);
            case 14: return dot_q6_K_vnni(rp, q8_K, cols / 256);
            default: return 0.0f;
        }
    }
    if (isa == AXM_ISA_AVX2) {
        switch (tid) {
            case 0:  return dot_f32_avx2((const float *)rp, x_f32, cols);
            case 1:  return dot_f16_avx2(rp, x_f32, cols);
            case 30: return dot_bf16_avx2(rp, x_f32, cols);
            case 2:  return dot_q4_0_avx2(rp, q8_0, cols / 32);
            case 3:  return dot_q4_1_avx2(rp, q8_0, cols / 32);
            case 6:  return dot_q5_0_avx2(rp, q8_0, cols / 32);
            case 7:  return dot_q5_1_avx2(rp, q8_0, cols / 32);
            case 8:  return dot_q8_0_avx2(rp, q8_0, cols / 32);
            case 10: return dot_q2_K_avx2(rp, q8_K, cols / 256);
            case 11: return dot_q3_K_avx2(rp, q8_K, cols / 256);
            case 12: return dot_q4_K_avx2(rp, q8_K, cols / 256);
            case 13: return dot_q5_K_avx2(rp, q8_K, cols / 256);
            case 14: return dot_q6_K_avx2(rp, q8_K, cols / 256);
            default: return 0.0f;
        }
    }
#else
    (void)isa;
#endif
#if defined(__ARM_NEON)
    if (tid == 8) return dot_q8_0_neon(rp, q8_0, cols / 32);
#endif
    switch (tid) {
        case 0:  return dot_f32_scalar((const float *)rp, x_f32, cols);
        case 1:  return dot_f16_scalar(rp, x_f32, cols);
        case 30: return dot_bf16_scalar(rp, x_f32, cols);
        case 2:  return dot_q4_0_scalar(rp, q8_0, cols / 32);
        case 3:  return dot_q4_1_scalar(rp, q8_0, cols / 32);
        case 6:  return dot_q5_0_scalar(rp, q8_0, cols / 32);
        case 7:  return dot_q5_1_scalar(rp, q8_0, cols / 32);
        case 8:  return dot_q8_0_scalar(rp, q8_0, cols / 32);
        case 10: return dot_q2_K_scalar(rp, q8_K, cols / 256);
        case 11: return dot_q3_K_scalar(rp, q8_K, cols / 256);
        case 12: return dot_q4_K_scalar(rp, q8_K, cols / 256);
        case 13: return dot_q5_K_scalar(rp, q8_K, cols / 256);
        case 14: return dot_q6_K_scalar(rp, q8_K, cols / 256);
        default: return 0.0f;
    }
}

/* Specialized 4-row register-blocked GEMV keeping x hot in registers */
static void compute_rows_range(
    float *out, const uint8_t *w_base, int64_t rb, int64_t tid,
    int64_t r0, int64_t r1, int64_t cols,
    const float *x_f32, const axm_q8_0_blk *q8_0, const axm_q8_K_blk *q8_K, int isa
) {
    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *p0 = w_base + (r + 0) * rb;
        const uint8_t *p1 = w_base + (r + 1) * rb;
        const uint8_t *p2 = w_base + (r + 2) * rb;
        const uint8_t *p3 = w_base + (r + 3) * rb;
        out[r + 0] = dispatch_dot_row(p0, tid, cols, x_f32, q8_0, q8_K, isa);
        out[r + 1] = dispatch_dot_row(p1, tid, cols, x_f32, q8_0, q8_K, isa);
        out[r + 2] = dispatch_dot_row(p2, tid, cols, x_f32, q8_0, q8_K, isa);
        out[r + 3] = dispatch_dot_row(p3, tid, cols, x_f32, q8_0, q8_K, isa);
    }
    for (; r < r1; r++) {
        out[r] = dispatch_dot_row(w_base + r * rb, tid, cols, x_f32, q8_0, q8_K, isa);
    }
}

typedef struct {
    float              *out;
    const uint8_t      *w_base;
    int64_t             rb;
    int64_t             tid;
    int64_t             rows;
    int64_t             cols;
    const float        *x_f32;
    const axm_q8_0_blk *q8_0;
    const axm_q8_K_blk *q8_K;
    int                 isa;
} axm_gemv_ctx_t;

static void gemv_worker(int wid, int nt, void *vctx) {
    const axm_gemv_ctx_t *c = (const axm_gemv_ctx_t *)vctx;
    int64_t r0 = 0, r1 = 0;
    partition_rows_4(wid, nt, c->rows, &r0, &r1);
    if (r0 < r1) {
        compute_rows_range(c->out, c->w_base, c->rb, c->tid, r0, r1, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
}

void axm_ffi_matvec_quant(
    float *out, const uint8_t *w_buf, int64_t w_off, int64_t tid,
    int64_t rows, int64_t cols, const float *x
) {
    if (!out || !w_buf || !x || rows <= 0 || cols <= 0) return;
    int64_t rb = quant_row_bytes_c(tid, cols);
    if (rb <= 0) return;

    const axm_q8_0_blk *q8_0 = NULL;
    const axm_q8_K_blk *q8_K = NULL;
    if (is_q8_0_family(tid)) {
        int64_t nb = cols / 32;
        axm_q8_0_blk *buf = (axm_q8_0_blk *)ensure_scratch_q8((size_t)nb * sizeof(axm_q8_0_blk));
        if (!buf) return;
        quantize_row_q8_0(x, buf, cols);
        q8_0 = buf;
    } else if (is_q8_K_family(tid)) {
        int64_t nb = cols / 256;
        axm_q8_K_blk *buf = (axm_q8_K_blk *)ensure_scratch_q8((size_t)nb * sizeof(axm_q8_K_blk));
        if (!buf) return;
        quantize_row_q8_K(x, buf, cols);
        q8_K = buf;
    }

    axm_gemv_ctx_t ctx = {
        out, w_buf + w_off, rb, tid, rows, cols, x, q8_0, q8_K, detect_isa_level()
    };
    axm_pool_dispatch(gemv_worker, &ctx, rows);
}

/* Fused Q/K/V projection: quantize x ONCE for all 3 matrices, single pool barrier */
typedef struct {
    float *q_out, *k_out, *v_out;
    const uint8_t *wq, *wk, *wv;
    int64_t rbq, rbk, rbv;
    int64_t tq, tk, tv;
    int64_t rq, rk, rv, cols;
    const float *x_f32;
    const axm_q8_0_blk *q8_0;
    const axm_q8_K_blk *q8_K;
    int isa;
} axm_qkv_ctx_t;

static void qkv_worker(int wid, int nt, void *vctx) {
    const axm_qkv_ctx_t *c = (const axm_qkv_ctx_t *)vctx;
    int64_t total = c->rq + c->rk + c->rv;
    int64_t g0 = 0, g1 = 0;
    partition_rows_4(wid, nt, total, &g0, &g1);
    if (g0 < c->rq) {
        int64_t e = g1 < c->rq ? g1 : c->rq;
        compute_rows_range(c->q_out, c->wq, c->rbq, c->tq, g0, e, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
    int64_t qk = c->rq + c->rk;
    if (g1 > c->rq && g0 < qk) {
        int64_t s = g0 > c->rq ? g0 - c->rq : 0;
        int64_t e = (g1 < qk ? g1 : qk) - c->rq;
        compute_rows_range(c->k_out, c->wk, c->rbk, c->tk, s, e, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
    if (g1 > qk) {
        int64_t s = g0 > qk ? g0 - qk : 0;
        int64_t e = g1 - qk;
        compute_rows_range(c->v_out, c->wv, c->rbv, c->tv, s, e, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
}

void axm_ffi_matvec_qkv_fused(
    float *q_out, const uint8_t *wq, int64_t wq_off, int64_t tq, int64_t rq,
    float *k_out, const uint8_t *wk, int64_t wk_off, int64_t tk, int64_t rk,
    float *v_out, const uint8_t *wv, int64_t wv_off, int64_t tv, int64_t rv,
    int64_t cols, const float *x
) {
    if (!x || cols <= 0) return;
    int need0 = is_q8_0_family(tq) || is_q8_0_family(tk) || is_q8_0_family(tv);
    int needK = is_q8_K_family(tq) || is_q8_K_family(tk) || is_q8_K_family(tv);
    size_t sz0 = need0 ? (size_t)(cols / 32) * sizeof(axm_q8_0_blk) : 0;
    size_t szK = needK ? (size_t)(cols / 256) * sizeof(axm_q8_K_blk) : 0;
    uint8_t *sb = (sz0 + szK) ? (uint8_t *)ensure_scratch_q8(sz0 + szK + 64) : NULL;
    axm_q8_0_blk *q8_0 = NULL;
    axm_q8_K_blk *q8_K = NULL;
    if (need0 && sb) {
        q8_0 = (axm_q8_0_blk *)sb;
        quantize_row_q8_0(x, q8_0, cols);
    }
    if (needK && sb) {
        size_t off = ((sz0 + 63U) / 64U) * 64U;
        q8_K = (axm_q8_K_blk *)(sb + off);
        quantize_row_q8_K(x, q8_K, cols);
    }
    axm_qkv_ctx_t ctx = {
        q_out, k_out, v_out,
        wq + wq_off, wk + wk_off, wv + wv_off,
        quant_row_bytes_c(tq, cols), quant_row_bytes_c(tk, cols), quant_row_bytes_c(tv, cols),
        tq, tk, tv, rq, rk, rv, cols, x, q8_0, q8_K, detect_isa_level()
    };
    axm_pool_dispatch(qkv_worker, &ctx, rq + rk + rv);
}

/* Fused Gate/Up projection: quantize x ONCE for both matrices, single pool barrier */
typedef struct {
    float *g_out, *u_out;
    const uint8_t *wg, *wu;
    int64_t rbg, rbu;
    int64_t tg, tu, rows, cols;
    const float *x_f32;
    const axm_q8_0_blk *q8_0;
    const axm_q8_K_blk *q8_K;
    int isa;
} axm_gu_ctx_t;

static void gu_worker(int wid, int nt, void *vctx) {
    const axm_gu_ctx_t *c = (const axm_gu_ctx_t *)vctx;
    int64_t total = c->rows * 2;
    int64_t g0 = 0, g1 = 0;
    partition_rows_4(wid, nt, total, &g0, &g1);
    if (g0 < c->rows) {
        int64_t e = g1 < c->rows ? g1 : c->rows;
        compute_rows_range(c->g_out, c->wg, c->rbg, c->tg, g0, e, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
    if (g1 > c->rows) {
        int64_t s = g0 > c->rows ? g0 - c->rows : 0;
        int64_t e = g1 - c->rows;
        compute_rows_range(c->u_out, c->wu, c->rbu, c->tu, s, e, c->cols, c->x_f32, c->q8_0, c->q8_K, c->isa);
    }
}

void axm_ffi_matvec_gate_up_fused(
    float *g_out, const uint8_t *wg, int64_t wg_off, int64_t tg,
    float *u_out, const uint8_t *wu, int64_t wu_off, int64_t tu,
    int64_t rows, int64_t cols, const float *x
) {
    if (!g_out || !u_out || !wg || !wu || !x || rows <= 0 || cols <= 0) return;
    int need0 = is_q8_0_family(tg) || is_q8_0_family(tu);
    int needK = is_q8_K_family(tg) || is_q8_K_family(tu);
    size_t sz0 = need0 ? (size_t)(cols / 32) * sizeof(axm_q8_0_blk) : 0;
    size_t szK = needK ? (size_t)(cols / 256) * sizeof(axm_q8_K_blk) : 0;
    uint8_t *sb = (sz0 + szK) ? (uint8_t *)ensure_scratch_q8(sz0 + szK + 64) : NULL;
    axm_q8_0_blk *q8_0 = NULL;
    axm_q8_K_blk *q8_K = NULL;
    if (need0 && sb) {
        q8_0 = (axm_q8_0_blk *)sb;
        quantize_row_q8_0(x, q8_0, cols);
    }
    if (needK && sb) {
        size_t off = ((sz0 + 63U) / 64U) * 64U;
        q8_K = (axm_q8_K_blk *)(sb + off);
        quantize_row_q8_K(x, q8_K, cols);
    }
    axm_gu_ctx_t ctx = {
        g_out, u_out, wg + wg_off, wu + wu_off,
        quant_row_bytes_c(tg, cols), quant_row_bytes_c(tu, cols),
        tg, tu, rows, cols, x, q8_0, q8_K, detect_isa_level()
    };
    axm_pool_dispatch(gu_worker, &ctx, rows * 2);
}

/* Weight-amortized 4x4 batched GEMM across M concurrent agents */
typedef struct {
    float              *out_batch;
    const uint8_t      *w_base;
    int64_t             rb;
    int64_t             tid;
    int64_t             rows;
    int64_t             cols;
    const float        *x_batch;
    const axm_q8_0_blk *q8_0_all;
    const axm_q8_K_blk *q8_K_all;
    int64_t             n_batch;
    int                 isa;
} axm_gemm_ctx_t;

static void gemm_worker(int wid, int nt, void *vctx) {
    const axm_gemm_ctx_t *c = (const axm_gemm_ctx_t *)vctx;
    int64_t r0 = 0, r1 = 0;
    partition_rows_4(wid, nt, c->rows, &r0, &r1);
    int64_t nb0 = c->cols / 32;
    int64_t nbK = c->cols / 256;

    for (int64_t r = r0; r < r1; r++) {
        const uint8_t *rp = c->w_base + r * c->rb;
        int64_t s = 0;
        for (; s + 4 <= c->n_batch; s += 4) {
            c->out_batch[(s + 0) * c->rows + r] = dispatch_dot_row(rp, c->tid, c->cols, c->x_batch + (s + 0) * c->cols, c->q8_0_all ? c->q8_0_all + (s + 0) * nb0 : NULL, c->q8_K_all ? c->q8_K_all + (s + 0) * nbK : NULL, c->isa);
            c->out_batch[(s + 1) * c->rows + r] = dispatch_dot_row(rp, c->tid, c->cols, c->x_batch + (s + 1) * c->cols, c->q8_0_all ? c->q8_0_all + (s + 1) * nb0 : NULL, c->q8_K_all ? c->q8_K_all + (s + 1) * nbK : NULL, c->isa);
            c->out_batch[(s + 2) * c->rows + r] = dispatch_dot_row(rp, c->tid, c->cols, c->x_batch + (s + 2) * c->cols, c->q8_0_all ? c->q8_0_all + (s + 2) * nb0 : NULL, c->q8_K_all ? c->q8_K_all + (s + 2) * nbK : NULL, c->isa);
            c->out_batch[(s + 3) * c->rows + r] = dispatch_dot_row(rp, c->tid, c->cols, c->x_batch + (s + 3) * c->cols, c->q8_0_all ? c->q8_0_all + (s + 3) * nb0 : NULL, c->q8_K_all ? c->q8_K_all + (s + 3) * nbK : NULL, c->isa);
        }
        for (; s < c->n_batch; s++) {
            c->out_batch[s * c->rows + r] = dispatch_dot_row(rp, c->tid, c->cols, c->x_batch + s * c->cols, c->q8_0_all ? c->q8_0_all + s * nb0 : NULL, c->q8_K_all ? c->q8_K_all + s * nbK : NULL, c->isa);
        }
    }
}

void axm_ffi_matmat_quant_batch(
    float *out_batch, const uint8_t *w_buf, int64_t w_off, int64_t tid,
    int64_t rows, int64_t cols, const float *x_batch, int64_t n_batch
) {
    if (!out_batch || !w_buf || !x_batch || rows <= 0 || cols <= 0 || n_batch <= 0) return;
    if (n_batch == 1) {
        axm_ffi_matvec_quant(out_batch, w_buf, w_off, tid, rows, cols, x_batch);
        return;
    }
    int64_t rb = quant_row_bytes_c(tid, cols);
    if (rb <= 0) return;

    axm_q8_0_blk *q8_0_all = NULL;
    axm_q8_K_blk *q8_K_all = NULL;
    if (is_q8_0_family(tid)) {
        int64_t nb = cols / 32;
        q8_0_all = (axm_q8_0_blk *)ensure_scratch_q8((size_t)(n_batch * nb) * sizeof(axm_q8_0_blk));
        if (!q8_0_all) return;
        for (int64_t s = 0; s < n_batch; s++) {
            quantize_row_q8_0(x_batch + s * cols, q8_0_all + s * nb, cols);
        }
    } else if (is_q8_K_family(tid)) {
        int64_t nb = cols / 256;
        q8_K_all = (axm_q8_K_blk *)ensure_scratch_q8((size_t)(n_batch * nb) * sizeof(axm_q8_K_blk));
        if (!q8_K_all) return;
        for (int64_t s = 0; s < n_batch; s++) {
            quantize_row_q8_K(x_batch + s * cols, q8_K_all + s * nb, cols);
        }
    }

    axm_gemm_ctx_t ctx = {
        out_batch, w_buf + w_off, rb, tid, rows, cols, x_batch, q8_0_all, q8_K_all, n_batch, detect_isa_level()
    };
    axm_pool_dispatch(gemm_worker, &ctx, rows);
}

/* ============================================================================
 * Vectorized SwiGLU, Precomputed RoPE Apply, & Fast Argmax
 * ============================================================================ */

void axm_ffi_swiglu_fast(float *out, const float *gate, const float *up, int64_t n) {
    if (!out || !gate || !up || n <= 0) return;
    for (int64_t i = 0; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

int64_t axm_ffi_argmax_f32(const float *logits, int64_t n) {
    if (!logits || n <= 0) return 0;
    int64_t best_id = 0;
    float best_v = logits[0];
    for (int64_t i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

void axm_ffi_rope_apply_table(
    float *x, int64_t x_off, int64_t n_heads, int64_t head_dim, int64_t rope_dim,
    const float *cos_tab, const float *sin_tab, int64_t neox_mode
) {
    if (!x || !cos_tab || !sin_tab || n_heads <= 0 || rope_dim <= 0) return;
    int64_t half = rope_dim / 2;
    if (neox_mode) {
        for (int64_t h = 0; h < n_heads; h++) {
            float *xh = x + x_off + h * head_dim;
            for (int64_t i = 0; i < half; i++) {
                float c = cos_tab[i];
                float s = sin_tab[i];
                float x0 = xh[i];
                float x1 = xh[i + half];
                xh[i]        = x0 * c - x1 * s;
                xh[i + half] = x0 * s + x1 * c;
            }
        }
    } else {
        for (int64_t h = 0; h < n_heads; h++) {
            float *xh = x + x_off + h * head_dim;
            for (int64_t i = 0; i < half; i++) {
                float c = cos_tab[i];
                float s = sin_tab[i];
                float x0 = xh[2 * i];
                float x1 = xh[2 * i + 1];
                xh[2 * i]     = x0 * c - x1 * s;
                xh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/* ============================================================================
 * Standalone Zero-Arg Dequant + Fused Int8 SIMD Self-Test (all 12 quant types)
 * ============================================================================ */

static uint32_t lcg_next(uint32_t *s) {
    *s = (*s) * 1664525U + 1013904223U;
    return *s;
}

int64_t axm_ffi_test_dequant_all(void) {
    const int64_t cols = 256;
    const int64_t rows = 4;
    const int tids[12] = { 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 1, 30 };
    const char *names[12] = {
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
        "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
        "F16",  "BF16"
    };

    float x[256];
    for (int i = 0; i < 256; i++) {
        x[i] = (float)((i % 19) - 9) * 0.125f;
    }

    uint32_t rng = 0xA5102026U;
    uint8_t raw[4 * 256 * 2];
    float deq[256];
    float out_simd[4];
    int all_ok = 1;

    printf("QUANT   COLS  ROWS  MAX_DEQ_ERR  SIMD_REL_ERR  STATUS\n");
    for (int ti = 0; ti < 12; ti++) {
        int tid = tids[ti];
        int64_t rb = quant_row_bytes_c(tid, cols);
        size_t total_b = (size_t)(rows * rb);

        /* Fill deterministic valid block bytes with well-behaved finite FP16/BF16 scales */
        for (int64_t r = 0; r < rows; r++) {
            uint8_t *rp = raw + r * rb;
            for (size_t k = 0; k < (size_t)rb; k++) {
                rp[k] = (uint8_t)(lcg_next(&rng) >> 24);
            }
            uint16_t d16 = f32_to_fp16_scalar(0.05f + 0.01f * (float)(r + 1));
            uint16_t m16 = f32_to_fp16_scalar(0.02f + 0.005f * (float)(r + 1));
            if (tid == 2 || tid == 6 || tid == 8) {
                for (int64_t b = 0; b < cols / 32; b++) {
                    int64_t bsz = (tid == 2) ? 18 : (tid == 6 ? 22 : 34);
                    memcpy(rp + b * bsz, &d16, 2);
                }
            } else if (tid == 3 || tid == 7) {
                for (int64_t b = 0; b < cols / 32; b++) {
                    int64_t bsz = (tid == 3) ? 20 : 24;
                    memcpy(rp + b * bsz, &d16, 2);
                    memcpy(rp + b * bsz + 2, &m16, 2);
                }
            } else if (tid == 10) {
                memcpy(rp + 80, &d16, 2);
                memcpy(rp + 82, &m16, 2);
            } else if (tid == 11) {
                memcpy(rp + 108, &d16, 2);
            } else if (tid == 12 || tid == 13) {
                memcpy(rp + 0, &d16, 2);
                memcpy(rp + 2, &m16, 2);
            } else if (tid == 14) {
                memcpy(rp + 208, &d16, 2);
            } else if (tid == 1) {
                for (int64_t c = 0; c < cols; c++) {
                    float v = (float)(((int)(lcg_next(&rng) >> 24) % 41) - 20) * 0.05f;
                    uint16_t h = f32_to_fp16_scalar(v);
                    memcpy(rp + c * 2, &h, 2);
                }
            } else if (tid == 30) {
                for (int64_t c = 0; c < cols; c++) {
                    float v = (float)(((int)(lcg_next(&rng) >> 24) % 41) - 20) * 0.05f;
                    uint16_t bf = f32_to_bf16(v);
                    memcpy(rp + c * 2, &bf, 2);
                }
            }
        }
        (void)total_b;

        /* Verify SIMD matvec_quant vs scalar F64 reference over dequantized weights */
        axm_ffi_matvec_quant(out_simd, raw, 0, tid, rows, cols, x);

        double max_deq_err = 0.0;
        double max_rel_err = 0.0;
        for (int64_t r = 0; r < rows; r++) {
            axm_ffi_dequant_row(raw, r * rb, tid, deq, cols);
            double ref_dot = 0.0;
            double ref_norm = 0.0;
            for (int64_t c = 0; c < cols; c++) {
                if (!isfinite(deq[c])) max_deq_err = 1.0;
                ref_dot += (double)deq[c] * (double)x[c];
                ref_norm += fabs((double)deq[c] * (double)x[c]);
            }
            /* Check F64 vec_dot exactness against dequantized row */
            double vd = (double)axm_ffi_vec_dot_quant_f32(raw, r * rb, tid, x, 0, cols);
            double de = fabs(vd - ref_dot);
            if (de > max_deq_err) max_deq_err = de;

            /* Check fused int8 SIMD matvec_quant vs exact F64 dot */
            double denom = ref_norm > 1e-6 ? ref_norm : 1.0;
            double rel = fabs((double)out_simd[r] - ref_dot) / denom;
            if (rel > max_rel_err) max_rel_err = rel;
        }

        double rel_tol = (tid == 1 || tid == 30) ? 1e-5 : 0.02;
        int ok = (max_deq_err < 1e-4) && (max_rel_err < rel_tol);
        if (!ok) all_ok = 0;
        printf("%-7s %4lld  %4lld  %11.3e  %12.3e  %s\n",
               names[ti], (long long)cols, (long long)rows, max_deq_err, max_rel_err, ok ? "PASS" : "FAIL");
    }

    printf("TEST_DEQUANT_ALL: %s (isa=%s threads=%lld)\n",
           all_ok ? "PASS" : "FAIL", axm_ffi_simd_caps(), (long long)axm_ffi_thread_count());
    return all_ok ? 0 : 1;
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
            if (n < 0 && errno == EINTR) continue;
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
    int nf = snprintf(final_path, sizeof(final_path), "%s/%016llx_t%u_%016llx.kvb",
                      dir, (unsigned long long)model_fp, (unsigned)kv_type, (unsigned long long)hash);
    int nt = snprintf(tmp_path, sizeof(tmp_path), "%s/%016llx_t%u_%016llx.kvb.tmp.%ld",
                      dir, (unsigned long long)model_fp, (unsigned)kv_type, (unsigned long long)hash, (long)getpid());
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

/* Returns 0 on verified HIT, -1 on miss/error (always zeroes target page on failure). */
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
        return -1;
    }
    int64_t off = bid * half_page_bytes;
    char path[1280];
    int np = snprintf(path, sizeof(path), "%s/%016llx_t%u_%016llx.kvb",
                      dir, (unsigned long long)model_fp, (unsigned)kv_type, (unsigned long long)hash);
    if (np <= 0 || (size_t)np >= sizeof(path)) {
        memset(pool_k + off, 0, (size_t)half_page_bytes);
        memset(pool_v + off, 0, (size_t)half_page_bytes);
        return -1;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        memset(pool_k + off, 0, (size_t)half_page_bytes);
        memset(pool_v + off, 0, (size_t)half_page_bytes);
        return -1;
    }

    struct stat st;
    int64_t expected_sz = (int64_t)sizeof(axm_kvb_header) + half_page_bytes * 2;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (int64_t)st.st_size != expected_sz) {
        close(fd);
        memset(pool_k + off, 0, (size_t)half_page_bytes);
        memset(pool_v + off, 0, (size_t)half_page_bytes);
        return -1;
    }

    axm_kvb_header hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0 ||
        memcmp(hdr.magic, KVB_MAGIC, 8) != 0 ||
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
        memset(pool_k + off, 0, (size_t)half_page_bytes);
        memset(pool_v + off, 0, (size_t)half_page_bytes);
        return -1;
    }

    int64_t rc = 0;
    if (read_all_fd(fd, pool_k + off, (size_t)half_page_bytes) != 0 ||
        read_all_fd(fd, pool_v + off, (size_t)half_page_bytes) != 0) {
        memset(pool_k + off, 0, (size_t)half_page_bytes);
        memset(pool_v + off, 0, (size_t)half_page_bytes);
        rc = -1;
    }
    close(fd);
    return rc;
}

/* ============================================================================
 * Minimal POSIX TCP socket & signal shim (zero external web frameworks)
 * ============================================================================ */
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
        tv.tv_usec = 200000;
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

/* ============================================================================
 * v0.6.0: Q4_0 KV-Cache Kernels, Low-RAM madvise, & Audit-Grade Bench Helpers
 * ============================================================================ */

static inline void st_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

void axm_ffi_kv_q4_0_quant(uint8_t *dst, int64_t dst_off, const float *src, int64_t src_off, int64_t head_dim) {
    if (!dst || !src || head_dim <= 0) return;
    uint8_t *out = dst + dst_off;
    const float *x = src + src_off;
    if ((head_dim % 32) == 0) {
        int64_t nb = head_dim / 32;
        for (int64_t b = 0; b < nb; b++) {
            const float *xb = x + b * 32;
            uint8_t *bp = out + b * 18;
            float amax = 0.0f;
            float vmax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(xb[j]);
                if (a > amax) { amax = a; vmax = xb[j]; }
            }
            float d = vmax / -8.0f;
            uint16_t dh = f32_to_fp16_scalar(d);
            st_u16_le(bp, dh);
            float d_eff = fp16_to_f32_scalar(dh);
            float id = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
            uint8_t *qs = bp + 2;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)floorf(xb[j] * id + 8.5f);
                int q1 = (int)floorf(xb[j + 16] * id + 8.5f);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qs[j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    } else {
        float amax = 0.0f, vmax = 0.0f;
        for (int64_t d = 0; d < head_dim; d++) {
            float a = fabsf(x[d]);
            if (a > amax) { amax = a; vmax = x[d]; }
        }
        float sc = vmax / -8.0f;
        uint16_t sh = f32_to_fp16_scalar(sc);
        st_u16_le(out, sh);
        float sc_eff = fp16_to_f32_scalar(sh);
        float id = (sc_eff != 0.0f) ? (1.0f / sc_eff) : 0.0f;
        uint8_t *qs = out + 2;
        int64_t nb = (head_dim + 1) / 2;
        for (int64_t i = 0; i < nb; i++) {
            int64_t i0 = i * 2;
            int64_t i1 = i0 + 1;
            int q0 = (int)floorf(x[i0] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            int q1 = 8;
            if (i1 < head_dim) {
                q1 = (int)floorf(x[i1] * id + 8.5f);
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            }
            qs[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

float axm_ffi_kv_q4_0_dot(const uint8_t *src_buf, int64_t src_off, const float *q_vec, int64_t q_off, int64_t head_dim) {
    if (!src_buf || !q_vec || head_dim <= 0) return 0.0f;
    const uint8_t *in = src_buf + src_off;
    const float *qv = q_vec + q_off;
    double acc = 0.0;
    if ((head_dim % 32) == 0) {
        int64_t nb = head_dim / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = in + b * 18;
            const uint8_t *qs = bp + 2;
            const float *qb = qv + b * 32;
            double d = (double)fp16_to_f32(ld_u16(bp));
            double s = 0.0;
            for (int j = 0; j < 16; j++) {
                int lo = (int)(qs[j] & 0x0F) - 8;
                int hi = (int)(qs[j] >> 4) - 8;
                s += (double)qb[j] * (double)lo + (double)qb[j + 16] * (double)hi;
            }
            acc += d * s;
        }
    } else {
        double d = (double)fp16_to_f32(ld_u16(in));
        const uint8_t *qs = in + 2;
        double s = 0.0;
        for (int64_t i = 0; i < head_dim; i++) {
            uint8_t byte = qs[i >> 1];
            int q = ((i & 1) == 0) ? (int)(byte & 0x0F) : (int)(byte >> 4);
            s += (double)qv[i] * (double)(q - 8);
        }
        acc = d * s;
    }
    return (float)acc;
}

void axm_ffi_kv_q4_0_accum(const uint8_t *src_buf, int64_t src_off, float weight, float *out_vec, int64_t head_dim) {
    if (!src_buf || !out_vec || head_dim <= 0) return;
    const uint8_t *in = src_buf + src_off;
    if ((head_dim % 32) == 0) {
        int64_t nb = head_dim / 32;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *bp = in + b * 18;
            const uint8_t *qs = bp + 2;
            float *ob = out_vec + b * 32;
            float w_d = weight * fp16_to_f32(ld_u16(bp));
            for (int j = 0; j < 16; j++) {
                ob[j]      += w_d * (float)((int)(qs[j] & 0x0F) - 8);
                ob[j + 16] += w_d * (float)((int)(qs[j] >> 4) - 8);
            }
        }
    } else {
        float w_d = weight * fp16_to_f32(ld_u16(in));
        const uint8_t *qs = in + 2;
        for (int64_t i = 0; i < head_dim; i++) {
            uint8_t byte = qs[i >> 1];
            int q = ((i & 1) == 0) ? (int)(byte & 0x0F) : (int)(byte >> 4);
            out_vec[i] += w_d * (float)(q - 8);
        }
    }
}

int64_t axm_ffi_test_kv_q4_0(void) {
    const int64_t hd = 64;
    float src[64], q[64], out[64], ref_out[64];
    uint8_t packed[36];
    for (int i = 0; i < hd; i++) {
        src[i] = (float)(((i * 19 + 7) % 41) - 20) * 0.125f;
        q[i]   = (float)(((i * 13 + 3) % 31) - 15) * 0.08f;
        out[i] = 0.0f;
        ref_out[i] = 0.0f;
    }
    axm_ffi_kv_q4_0_quant(packed, 0, src, 0, hd);
    /* Reference scalar dequant check */
    float deq[64];
    float ref_dot = 0.0f;
    float w = 0.37f;
    for (int b = 0; b < 2; b++) {
        const uint8_t *bp = packed + b * 18;
        float d = fp16_to_f32_scalar(ld_u16(bp));
        for (int j = 0; j < 16; j++) {
            deq[b * 32 + j]      = (float)((int)(bp[2 + j] & 0x0F) - 8) * d;
            deq[b * 32 + j + 16] = (float)((int)(bp[2 + j] >> 4) - 8) * d;
        }
    }
    for (int i = 0; i < hd; i++) {
        ref_dot += q[i] * deq[i];
        ref_out[i] += w * deq[i];
    }
    float got_dot = axm_ffi_kv_q4_0_dot(packed, 0, q, 0, hd);
    axm_ffi_kv_q4_0_accum(packed, 0, w, out, hd);
    float dot_err = fabsf(got_dot - ref_dot);
    float acc_err = 0.0f;
    for (int i = 0; i < hd; i++) {
        float e = fabsf(out[i] - ref_out[i]);
        if (e > acc_err) acc_err = e;
    }
    float f16_bytes = (float)(hd * 2);
    float q4_bytes = (float)((hd / 32) * 18);
    int ok = (dot_err < 1e-4f && acc_err < 1e-5f);
    printf("KV_Q4_0_TEST dot_err=%.3e accum_err=%.3e ratio_vs_f16=%.2fx status=%s\n",
           (double)dot_err, (double)acc_err, (double)(f16_bytes / q4_bytes), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void axm_ffi_madvise_range(const uint8_t *buf, int64_t off, int64_t len, int64_t mode) {
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__ANDROID__)
    if (!buf || off < 0 || len <= 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    uintptr_t mask = (uintptr_t)ps - 1U;
    uintptr_t start = (uintptr_t)(buf + off) & ~mask;
    uintptr_t end = ((uintptr_t)(buf + off + len) + mask) & ~mask;
    if (end <= start) return;
    int adv = MADV_NORMAL;
#ifdef MADV_WILLNEED
    if (mode == 1) adv = MADV_WILLNEED;
#endif
#ifdef MADV_DONTNEED
    if (mode == 2) adv = MADV_DONTNEED;
#endif
    (void)madvise((void *)start, (size_t)(end - start), adv);
#else
    (void)buf; (void)off; (void)len; (void)mode;
#endif
}

int64_t axm_ffi_now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (int64_t)((double)ctr.QuadPart * 1e9 / (double)freq.QuadPart);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

double axm_ffi_peak_rss_mb(void) {
#if defined(_WIN32)
    return 0.0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
#endif
}

const char *axm_ffi_cpu_name(void) {
    static char buf[128];
    if (buf[0]) return buf;
#if defined(__APPLE__)
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &sz, NULL, 0) == 0 && buf[0]) {
        buf[sizeof(buf) - 1] = '\0';
        return buf;
    }
#elif defined(__linux__) || defined(__ANDROID__)
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "model name", 10) == 0 || strncmp(line, "Hardware", 8) == 0) {
                char *col = strchr(line, ':');
                if (col) {
                    col++;
                    while (*col == ' ' || *col == '\t') col++;
                    size_t l = strlen(col);
                    while (l > 0 && (col[l - 1] == '\n' || col[l - 1] == '\r' || col[l - 1] == ' ')) col[--l] = '\0';
                    if (l > 0) {
                        snprintf(buf, sizeof(buf), "%s", col);
                        fclose(fp);
                        return buf;
                    }
                }
            }
        }
        fclose(fp);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    snprintf(buf, sizeof(buf), "x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
    snprintf(buf, sizeof(buf), "arm64");
#else
    snprintf(buf, sizeof(buf), "unknown");
#endif
    return buf;
}

/* Compact FIPS 180-4 SHA-256 (returns first 16 lowercase hex chars of file digest) */
static inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(uint32_t s[8], const uint8_t b[64]) {
    static const uint32_t K[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i*4] << 24) | ((uint32_t)b[i*4+1] << 16) | ((uint32_t)b[i*4+2] << 8) | (uint32_t)b[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i-15], 7) ^ sha_rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = sha_rotr(w[i-2], 17) ^ sha_rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s[0], bb=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t mj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = bb; bb = a; a = t1 + t2;
    }
    s[0]+=a; s[1]+=bb; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
}

const char *axm_ffi_sha256_prefix(const char *path) {
    static char hex[20];
    hex[0] = '\0';
    if (!path || !path[0]) return "unknown";
    FILE *fp = fopen(path, "rb");
    if (!fp) return "unknown";
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t blk[64];
    size_t blen = 0;
    uint64_t total = 0;
    uint8_t io_buf[16384];
    size_t n;
    while ((n = fread(io_buf, 1, sizeof(io_buf), fp)) > 0) {
        total += (uint64_t)n;
        size_t p = 0;
        while (p < n) {
            size_t take = 64 - blen;
            if (take > n - p) take = n - p;
            memcpy(blk + blen, io_buf + p, take);
            blen += take;
            p += take;
            if (blen == 64) { sha256_transform(st, blk); blen = 0; }
        }
    }
    fclose(fp);
    blk[blen++] = 0x80;
    if (blen > 56) {
        while (blen < 64) blk[blen++] = 0;
        sha256_transform(st, blk);
        blen = 0;
    }
    while (blen < 56) blk[blen++] = 0;
    uint64_t bits = total * 8ULL;
    for (int i = 0; i < 8; i++) blk[63 - i] = (uint8_t)((bits >> (i * 8)) & 0xFFU);
    sha256_transform(st, blk);
    snprintf(hex, sizeof(hex), "%08x%08x", st[0], st[1]);
    return hex;
}

#ifndef AXM_VERSION
#define AXM_VERSION "0.6.0"
#endif
#ifndef AXM_GIT_SHA
#define AXM_GIT_SHA "unknown"
#endif

const char *axm_ffi_version_str(void) { return AXM_VERSION; }
const char *axm_ffi_git_sha(void)     { return AXM_GIT_SHA; }

int64_t axm_ffi_self_size_bytes(void) {
#if defined(__linux__) || defined(__ANDROID__)
    struct stat st;
    if (stat("/proc/self/exe", &st) == 0) return (int64_t)st.st_size;
#elif defined(__APPLE__)
    char pbuf[PATH_MAX];
    uint32_t sz = sizeof(pbuf);
    if (_NSGetExecutablePath(pbuf, &sz) == 0) {
        struct stat st;
        if (stat(pbuf, &st) == 0) return (int64_t)st.st_size;
    }
#endif
    return -1;
}
