/* microbench_unpack.c — чем на самом деле ограничен CPU-ярус.
 *
 * ВАЖНО (исправление предыдущей версии): реальный пасс спекулятивного декодирования
 * это НЕ GEMV (batch=1), а маленький GEMM с n=3..5 позиций, где одни и те же веса
 * переиспользуются B раз. На batch=1 ярус упирается в ПОЛОСУ, на batch>=3 — в
 * ВЫЧИСЛЕНИЯ. Поэтому все ядра здесь принимают --batch N и считают B точек на строку
 * при одном чтении весов. Сравнивать форматы надо на ТОМ батче, который реально работает.
 *
 * ВОПРОС: при батче B, который использует движок, ярус ограничен полосой или
 *         инструкциями распаковки? И какая раскладка даёт максимум GMAC/с?
 *
 * ЯДРА (все считают sum_b sum_i w_i * act[b][i], активация знаковая int8):
 *   stream  — чтение байт без арифметики. Потолок полосы. КОНТРОЛЬ.
 *   q8      — u8 веса x s8 активация, dpbusd/maddubs. 1 байт/вес, распаковки нет.
 *   int4    — 4 бита беззнаковые, int-дот. 0.5 байта/вес. Раскладка как Q4_0
 *             (в группе 64 веса байт j = вес j и вес j+32) — перестановок не требует.
 *   q2k     — 2 бита + скейл на 32, де-квант в fp32 и FMA. 0.25 байта/вес.
 *             Класс стоимости пути K-квантов.
 *
 * Работа (GMAC) = rows * K * B, байты = rows*row_bytes. При росте B байты не меняются,
 * поэтому GMAC/с растёт, пока не упрётся в инструкции. Отношение
 *   GMAC/с(int4, B) / GMAC/с(q2k, B)
 * показывает, сколько стоит путь де-кванта при реальном батче.
 *
 * Сборка: scripts/microbench_unpack.py. Вывод:
 *   kernel,threads,bytes,gmac,ms,gbs,gmacs,mac_per_byte,batch
 */

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>
#include <intrin.h>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define HAVE_AVX2 1
#endif
#if defined(FORCE_VNNI) && !defined(HAVE_VNNI)
#define HAVE_VNNI 1
#endif
#if defined(__AVXVNNI__) && !defined(HAVE_VNNI)
#define HAVE_VNNI 1
#endif

#define MAX_BATCH 16

static volatile uint64_t g_sink = 0;

static double qpc_ms(void)
{
    static double inv = 0.0;
    LARGE_INTEGER f, t;
    if (inv == 0.0) { QueryPerformanceFrequency(&f); inv = 1000.0 / (double)f.QuadPart; }
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * inv;
}

static void* xaligned(size_t bytes, size_t align)
{
    void* p = _aligned_malloc(bytes, align);
    if (!p) { fprintf(stderr, "FATAL: alloc %zu bytes failed\n", bytes); exit(2); }
    return p;
}

static uint32_t g_rng = 0x12345678u;
static uint32_t rng_next(void)
{
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return g_rng;
}

/* --------------------------------------------- топология: P-ядра vs E-ядра */

typedef struct { int logical; int p_logical; int e_logical; int cores; int* lp_class; } topo_t;

static topo_t detect_topo(void)
{
    topo_t t = { 0, 0, 0, 0, NULL };
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (!len) return t;
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* buf = (void*)malloc(len);
    if (!buf) return t;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buf, &len)) { free(buf); return t; }

    t.lp_class = (int*)malloc(64 * sizeof(int));
    for (int i = 0; i < 64; i++) t.lp_class[i] = -1;

    BYTE* p = (BYTE*)buf;
    BYTE* end = p + len;
    while (p < end) {
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* e = (void*)p;
        if (e->Relationship == RelationProcessorCore) {
            BYTE eff = e->Processor.EfficiencyClass;
            t.cores++;
            for (WORD i = 0; i < e->Processor.GroupCount; i++) {
                KAFFINITY mask = e->Processor.GroupMask[i].Mask;
                for (int b = 0; b < 64; b++) {
                    if (mask & ((KAFFINITY)1 << b)) {
                        t.lp_class[b] = (int)eff;
                        t.logical++;
                        if (eff > 0) t.p_logical++; else t.e_logical++;
                    }
                }
            }
        }
        p += e->Size;
    }
    free(buf);
    return t;
}

/* --------------------------------------------------------------- данные */

typedef struct {
    uint8_t* w;
    float*   scales;
    int8_t*  act;     /* B * K, знаковая */
    int8_t*  act2k;   /* B * K, порядок фаз для q2k */
    size_t   rows;
    size_t   K;
    size_t   row_bytes;
    int      B;
} mat_t;

typedef double (*kernel_fn)(const mat_t*, size_t r0, size_t r1);

/* ------------------------------------------------------ скалярные эталоны */

static double ref_q8(const mat_t* m, size_t r0, size_t r1)
{
    int64_t acc = 0;
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        for (int b = 0; b < m->B; b++) {
            const int8_t* a = m->act + (size_t)b * m->K;
            for (size_t i = 0; i < m->K; i++) acc += (int32_t)w[i] * (int32_t)a[i];
        }
    }
    return (double)acc;
}

static double ref_int4(const mat_t* m, size_t r0, size_t r1)
{
    int64_t acc = 0;
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        for (int b = 0; b < m->B; b++) {
            const int8_t* a = m->act + (size_t)b * m->K;
            for (size_t i = 0; i < m->K; i++) {
                size_t g = i >> 6;
                size_t mm = i & 63;
                uint8_t byte = w[g * 32 + (mm & 31)];
                int32_t v = (mm < 32) ? (int32_t)(byte & 0x0F) : (int32_t)(byte >> 4);
                acc += v * (int32_t)a[i];
            }
        }
    }
    return (double)acc;
}

static double ref_q2k(const mat_t* m, size_t r0, size_t r1)
{
    double acc = 0.0;
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        const float* sc = m->scales + r * (m->K / 32);
        for (int b = 0; b < m->B; b++) {
            const int8_t* a = m->act + (size_t)b * m->K;
            for (size_t i = 0; i < m->K; i++) {
                size_t g = i >> 5, mm = i & 31;
                uint8_t byte = w[g * 8 + (mm >> 2)];
                int32_t v = (int32_t)((byte >> ((mm & 3) * 2)) & 0x03) - 2;
                acc += (double)sc[g] * (double)v * (double)a[i];
            }
        }
    }
    return acc;
}

/* --------------------------------------------------------- AVX2/VNNI ядра */

#ifdef HAVE_AVX2

static double kern_stream(const mat_t* m, size_t r0, size_t r1)
{
    const uint8_t* p = m->w + r0 * m->row_bytes;
    size_t n = (r1 - r0) * m->row_bytes;
    uint64_t sum = 0;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256((const __m256i*)(p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256((const __m256i*)(p + i + 32)));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256((const __m256i*)(p + i + 64)));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256((const __m256i*)(p + i + 96)));
    }
    a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, a0);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); sum += w; }
    for (; i < n; i++) sum += p[i];
    g_sink += sum;
    return (double)sum;
}

/* u8 веса x s8 активация. Веса читаются один раз на B точек. */
static double kern_q8(const mat_t* m, size_t r0, size_t r1)
{
    int64_t total = 0;
    const int B = m->B;
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        __m256i acc[MAX_BATCH];
        for (int b = 0; b < B; b++) acc[b] = _mm256_setzero_si256();
        for (size_t i = 0; i < m->K; i += 32) {
            __m256i wv = _mm256_loadu_si256((const __m256i*)(w + i));
            for (int b = 0; b < B; b++) {
                __m256i av = _mm256_loadu_si256((const __m256i*)(m->act + (size_t)b * m->K + i));
#ifdef HAVE_VNNI
                acc[b] = _mm256_dpbusd_avx_epi32(acc[b], wv, av);
#else
                acc[b] = _mm256_add_epi32(acc[b],
                         _mm256_madd_epi16(_mm256_maddubs_epi16(wv, av), _mm256_set1_epi16(1)));
#endif
            }
        }
        for (int b = 0; b < B; b++) {
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i*)tmp, acc[b]);
            for (int k = 0; k < 8; k++) total += tmp[k];
        }
    }
    g_sink += (uint64_t)total;
    return (double)total;
}

/* 4 бита: распаковка ОДИН раз на 64 веса, затем B точек по готовым байтам. */
static double kern_int4(const mat_t* m, size_t r0, size_t r1)
{
    int64_t total = 0;
    const int B = m->B;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        __m256i acc[MAX_BATCH][2];
        for (int b = 0; b < B; b++) { acc[b][0] = _mm256_setzero_si256(); acc[b][1] = _mm256_setzero_si256(); }
        for (size_t i = 0, j = 0; i < m->K; i += 64, j += 32) {
            __m256i packed = _mm256_loadu_si256((const __m256i*)(w + j));
            __m256i lo = _mm256_and_si256(packed, m0f);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m0f);
            for (int b = 0; b < B; b++) {
                __m256i a0 = _mm256_loadu_si256((const __m256i*)(m->act + (size_t)b * m->K + i));
                __m256i a1 = _mm256_loadu_si256((const __m256i*)(m->act + (size_t)b * m->K + i + 32));
#ifdef HAVE_VNNI
                acc[b][0] = _mm256_dpbusd_avx_epi32(acc[b][0], lo, a0);
                acc[b][1] = _mm256_dpbusd_avx_epi32(acc[b][1], hi, a1);
#else
                acc[b][0] = _mm256_add_epi32(acc[b][0], _mm256_madd_epi16(_mm256_maddubs_epi16(lo, a0), _mm256_set1_epi16(1)));
                acc[b][1] = _mm256_add_epi32(acc[b][1], _mm256_madd_epi16(_mm256_maddubs_epi16(hi, a1), _mm256_set1_epi16(1)));
#endif
            }
        }
        for (int b = 0; b < B; b++) for (int h = 0; h < 2; h++) {
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i*)tmp, acc[b][h]);
            for (int k = 0; k < 8; k++) total += tmp[k];
        }
    }
    g_sink += (uint64_t)total;
    return (double)total;
}

/* 2 бита: де-квант ОДИН раз на 32 веса, затем B точек. Иначе батч ничего не даёт. */
static double kern_q2k(const mat_t* m, size_t r0, size_t r1)
{
    float total = 0.0f;
    const int B = m->B;
    const __m256i three = _mm256_set1_epi32(3);
    const __m256i two = _mm256_set1_epi32(2);
    const __m256i sh[4] = {
        _mm256_set1_epi32(0), _mm256_set1_epi32(2),
        _mm256_set1_epi32(4), _mm256_set1_epi32(6)
    };
    for (size_t r = r0; r < r1; r++) {
        const uint8_t* w = m->w + r * m->row_bytes;
        const float* sc = m->scales + r * (m->K / 32);
        __m256 acct[MAX_BATCH];
        for (int b = 0; b < B; b++) acct[b] = _mm256_setzero_ps();
        for (size_t g = 0; g * 32 < m->K; g++) {
            uint64_t raw;
            memcpy(&raw, w + g * 8, 8);
            __m128i b8 = _mm_loadl_epi64((const __m128i*)&raw);
            __m256i bytes = _mm256_cvtepu8_epi32(b8);
            __m256 fv[4];
            for (int k = 0; k < 4; k++) {                    /* де-квант один раз */
                __m256i q = _mm256_and_si256(_mm256_srlv_epi32(bytes, sh[k]), three);
                q = _mm256_sub_epi32(q, two);
                fv[k] = _mm256_cvtepi32_ps(q);
            }
            for (int b = 0; b < B; b++) {
                const int8_t* ab = m->act2k + (size_t)b * m->K + g * 32;
                __m256 accg = _mm256_setzero_ps();
                for (int k = 0; k < 4; k++) {
                    __m128i a8 = _mm_loadl_epi64((const __m128i*)(ab + k * 8));
                    __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
                    accg = _mm256_fmadd_ps(fv[k], a, accg);
                }
                acct[b] = _mm256_add_ps(acct[b], _mm256_mul_ps(accg, _mm256_set1_ps(sc[g])));
            }
        }
        for (int b = 0; b < B; b++) {
            float tmp[8];
            _mm256_storeu_ps(tmp, acct[b]);
            for (int k = 0; k < 8; k++) total += tmp[k];
        }
    }
    g_sink += (uint64_t)(int64_t)total;
    return (double)total;
}

#endif /* HAVE_AVX2 */

/* ------------------------------------------------------- описание форматов */

typedef struct {
    const char* name;
    double bits_per_weight;
    int    has_scales;
    double (*ref)(const mat_t*, size_t, size_t);
    kernel_fn kern;
} fmt_t;

/* --------------------------------------------------------------- потоки */

typedef struct {
    const mat_t* m;
    kernel_fn    fn;
    size_t       rows;
    int          n_threads;
    int          claim;
    volatile LONG next_row;
    double       out;
} job_t;

typedef struct { job_t* job; int lp; int idx; } thread_arg_t;

static DWORD WINAPI thread_main(LPVOID p)
{
    thread_arg_t* a = (thread_arg_t*)p;
    job_t* j = a->job;
    if (a->lp >= 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << a->lp);

    double acc = 0.0;
    if (j->n_threads > 0) {
        size_t chunk = j->rows / (size_t)j->n_threads;
        size_t r0 = (size_t)a->idx * chunk;
        size_t r1 = (a->idx == j->n_threads - 1) ? j->rows : r0 + chunk;
        if (r0 < j->rows) acc = j->fn(j->m, r0, r1);
    } else {
        LONG step = j->claim > 0 ? j->claim : 1;
        for (;;) {
            LONG r = InterlockedExchangeAdd(&j->next_row, step);
            size_t r0 = (size_t)(r + 1);
            if (r0 >= j->rows) break;
            size_t r1 = r0 + (size_t)step;
            if (r1 > j->rows) r1 = j->rows;
            acc += j->fn(j->m, r0, r1);
        }
    }
    j->out += acc;
    return 0;
}

/* ------------------------------------------------------------ подготовка */

static void fill_mat(mat_t* m, const fmt_t* f, size_t rows)
{
    size_t K = m->K;
    m->rows = rows;
    m->row_bytes = (size_t)((double)K * f->bits_per_weight / 8.0 + 0.999);
    size_t bytes = rows * m->row_bytes;
    m->w = (uint8_t*)xaligned(bytes, 64);
    for (size_t i = 0; i < bytes; i++) m->w[i] = (uint8_t)(rng_next() & 0xFF);

    if (f->has_scales) {
        size_t n = rows * (K / 32);
        m->scales = (float*)xaligned(n * sizeof(float), 64);
        for (size_t i = 0; i < n; i++) m->scales[i] = 0.01f + (float)(rng_next() % 64) / 1024.0f;
    }

    const int B = m->B;
    m->act = (int8_t*)xaligned((size_t)K * B, 64);
    /* ±63: чтобы maddubs не насыщал i16 (255*63*2 < 32767) */
    for (size_t i = 0; i < (size_t)K * B; i++) m->act[i] = (int8_t)((int)(rng_next() % 127) - 63);

    m->act2k = (int8_t*)xaligned((size_t)K * B, 64);
    for (int b = 0; b < B; b++)
        for (size_t g = 0; g * 32 < K; g++)
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 8; j++)
                    m->act2k[(size_t)b * K + g * 32 + (size_t)k * 8 + (size_t)j] =
                        m->act[(size_t)b * K + g * 32 + (size_t)j * 4 + (size_t)k];
}

static void free_mat(mat_t* m)
{
    _aligned_free(m->w); _aligned_free(m->scales);
    _aligned_free(m->act); _aligned_free(m->act2k);
}

/* -------------------------------------------------------------- main */

int main(int argc, char** argv)
{
    size_t K = 5120;
    size_t MB = 96;
    int    reps = 3;
    int    verify = 1;
    int    only_idx = -1;
    int    static_split = 0;
    int    claim = 64;
    int    batch = 1;
    int    thread_list[8] = { 1, 6, 12, 16, 20, 0, 0, 0 };
    int    n_thread_list = 5;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mb") && i + 1 < argc) MB = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) K = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-verify")) verify = 0;
        else if (!strcmp(argv[i], "--static")) static_split = 1;
        else if (!strcmp(argv[i], "--claim") && i + 1 < argc) claim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) only_idx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            n_thread_list = 0;
            char* s = argv[++i];
            char* tok = strtok(s, ",");
            while (tok && n_thread_list < 8) { thread_list[n_thread_list++] = atoi(tok); tok = strtok(NULL, ","); }
            if (n_thread_list == 0) { thread_list[0] = 1; n_thread_list = 1; }
        }
        else if (!strcmp(argv[i], "--topo")) {
            topo_t t = detect_topo();
            printf("logical=%d p_logical=%d e_logical=%d physical_cores=%d\n",
                   t.logical, t.p_logical, t.e_logical, t.cores);
            for (int lp = 0; lp < 32; lp++)
                if (t.lp_class && t.lp_class[lp] >= 0)
                    printf("  lp%d efficiency_class=%d (%s)\n", lp, t.lp_class[lp],
                           t.lp_class[lp] > 0 ? "P" : "E");
            return 0;
        }
    }

    if (K % 64 != 0) { fprintf(stderr, "FATAL: K кратно 64\n"); return 2; }
    if (batch < 1 || batch > MAX_BATCH) { fprintf(stderr, "FATAL: batch 1..%d\n", MAX_BATCH); return 2; }

    topo_t topo = detect_topo();

    fmt_t fmts[] = {
        { "stream", 64.0, 0, NULL,     NULL },
        { "q8",      8.0, 0, ref_q8,   NULL },
        { "int4",    4.0, 0, ref_int4, NULL },
        { "q2k",     2.0, 1, ref_q2k,  NULL },
    };
    const int NF = (int)(sizeof(fmts) / sizeof(fmts[0]));
#ifdef HAVE_AVX2
    fmts[0].kern = kern_stream;
    fmts[1].kern = kern_q8;
    fmts[2].kern = kern_int4;
    fmts[3].kern = kern_q2k;
#else
    fprintf(stderr, "FATAL: собрано без AVX2\n");
    return 3;
#endif

    printf("# microbench_unpack  K=%zu  target_MB=%zu  reps=%d  batch=%d  split=%s  "
           "logical=%d (P=%d E=%d, cores=%d)\n",
           K, MB, reps, batch, static_split ? "static" : "stealing",
           topo.logical, topo.p_logical, topo.e_logical, topo.cores);
#ifdef HAVE_VNNI
    printf("# сборка: AVX2 + AVXVNNI\n");
#else
    printf("# сборка: AVX2 без VNNI (maddubs+madd — консервативная оценка)\n");
#endif
    printf("kernel,threads,bytes,gmac,ms,gbs,gmacs,mac_per_byte,batch\n");

    if (verify) {
        const size_t rows_v = 4;
        for (int f = 0; f < NF; f++) {
            if (!fmts[f].ref) continue;
            mat_t mv; memset(&mv, 0, sizeof(mv));
            mv.K = K; mv.B = batch;
            fill_mat(&mv, &fmts[f], rows_v);
            double a = fmts[f].kern(&mv, 0, rows_v);
            double b = fmts[f].ref(&mv, 0, rows_v);
            double denom = (b == 0.0) ? 1.0 : (b < 0 ? -b : b);
            double rel = (a - b) / denom;
            if (rel < 0) rel = -rel;
            if (rel > 0.02) {
                fprintf(stderr, "VERIFY FAIL %s (B=%d): vector=%.6g scalar=%.6g rel=%.3f\n",
                        fmts[f].name, batch, a, b, rel);
                return 4;
            }
            free_mat(&mv);
        }
        fprintf(stderr, "verify: OK (B=%d, все ядра совпали со скалярным эталоном)\n", batch);
    }

    for (int f = 0; f < NF; f++) {
        if (only_idx >= 0 && f != only_idx) continue;
        size_t row_bytes = (size_t)((double)K * fmts[f].bits_per_weight / 8.0 + 0.999);
        size_t target = MB * 1024ull * 1024ull;
        size_t rows = target / row_bytes;
        if (rows < 256) rows = 256;

        for (int t = 0; t < n_thread_list; t++) {
            int nthreads = thread_list[t];
            if (nthreads <= 0) nthreads = topo.logical ? topo.logical : 8;
            if (nthreads > 32) nthreads = 32;

            double best_ms = 1e9;
            size_t bytes = 0, gmac = 0;
            for (int rep = 0; rep < reps; rep++) {
                mat_t m; memset(&m, 0, sizeof(m));
                m.K = K; m.B = batch;
                fill_mat(&m, &fmts[f], rows);
                bytes = rows * m.row_bytes;
                gmac = rows * K * (size_t)batch;

                job_t job; memset(&job, 0, sizeof(job));
                job.m = &m; job.fn = fmts[f].kern; job.rows = rows;
                job.n_threads = static_split ? nthreads : 0;
                job.claim = claim;
                job.next_row = -1;

                HANDLE th[32]; thread_arg_t args[32];
                double t0 = qpc_ms();
                for (int i = 0; i < nthreads; i++) {
                    args[i].job = &job; args[i].idx = i; args[i].lp = -1;
                    th[i] = CreateThread(NULL, 0, thread_main, &args[i], 0, NULL);
                }
                WaitForMultipleObjects((DWORD)nthreads, th, TRUE, INFINITE);
                double dt = qpc_ms() - t0;
                for (int i = 0; i < nthreads; i++) CloseHandle(th[i]);
                g_sink += (uint64_t)(int64_t)job.out;

                free_mat(&m);
                if (dt < best_ms) best_ms = dt;
            }
            double gbs = (double)bytes / (best_ms / 1000.0) / 1e9;
            double gmacs = (double)gmac / (best_ms / 1000.0) / 1e9;
            printf("%s,%d,%zu,%zu,%.3f,%.2f,%.2f,%.2f,%d\n",
                   fmts[f].name, nthreads, bytes, gmac, best_ms, gbs, gmacs,
                   fmts[f].bits_per_weight > 0 ? (8.0 / fmts[f].bits_per_weight) : 0.0,
                   batch);
            fflush(stdout);
        }
    }
    return 0;
}
