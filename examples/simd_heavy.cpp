// Harder SIMD workload for regspill: realistic kernels up to AVX2 + FMA, plus AES-NI/VAES,
// PCLMULQDQ/VPCLMULQDQ, MOVDIRI/MOVDIR64B and non-temporal stores (AVX-512 only in one function).
//   g++ -O3 -g -march=x86-64-v3 -maes -mpclmul -mvaes -mvpclmulqdq -mmovdiri -mmovdir64b \
//       -std=c++17 -fopenmp-simd simd_heavy.cpp -o simd_heavy
#include <immintrin.h>
#include <experimental/simd>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__clang__)
#define OPAQUE __attribute__((noinline))
#define NOIPA
#else
#define OPAQUE __attribute__((noipa, noinline))
#define NOIPA noipa,
#endif

// 1. simdjson-style structural scan: classify 64 bytes with nibble lookups, build bitmasks
OPAQUE size_t find_structurals(const uint8_t* buf, size_t len, uint32_t* out) {
    const __m256i lo_tab = _mm256_setr_epi8(16, 0, 0, 0, 0, 0, 0, 0, 0, 8, 12, 1, 2, 9, 0, 0,
                                            16, 0, 0, 0, 0, 0, 0, 0, 0, 8, 12, 1, 2, 9, 0, 0);
    const __m256i hi_tab = _mm256_setr_epi8(8, 0, 18, 4, 0, 1, 0, 1, 0, 0, 0, 3, 2, 1, 0, 0,
                                            8, 0, 18, 4, 0, 1, 0, 1, 0, 0, 0, 3, 2, 1, 0, 0);
    const __m256i nib = _mm256_set1_epi8(0x0f);
    size_t n = 0;
    uint64_t prev_quote = 0;
    for (size_t i = 0; i + 64 <= len; i += 64) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(buf + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(buf + i + 32));
        __m256i ca = _mm256_and_si256(_mm256_shuffle_epi8(lo_tab, _mm256_and_si256(a, nib)),
                                      _mm256_shuffle_epi8(hi_tab, _mm256_and_si256(_mm256_srli_epi16(a, 4), nib)));
        __m256i cb = _mm256_and_si256(_mm256_shuffle_epi8(lo_tab, _mm256_and_si256(b, nib)),
                                      _mm256_shuffle_epi8(hi_tab, _mm256_and_si256(_mm256_srli_epi16(b, 4), nib)));
        uint64_t op = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(ca, _mm256_set1_epi8(7)),
                                                                        _mm256_setzero_si256()));
        op |= (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(cb, _mm256_set1_epi8(7)),
                                                                          _mm256_setzero_si256())) << 32;
        op = ~op;
        uint64_t q = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, _mm256_set1_epi8('"'))) |
                     ((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, _mm256_set1_epi8('"'))) << 32);
        uint64_t in_str = _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_set_epi64x(0, q), _mm_set1_epi8(-1), 0)) ^ prev_quote;
        prev_quote = (uint64_t)((int64_t)in_str >> 63);
        op &= ~in_str;
        while (op) { out[n++] = uint32_t(i + __builtin_ctzll(op)); op &= op - 1; }
    }
    return n;
}

// 2. base64 encode (Mula/Lemire style): reshuffle 24 bytes -> 32 sextets -> ASCII
OPAQUE size_t base64_encode(const uint8_t* src, size_t len, char* dst) {
    const __m256i shuf = _mm256_set_epi8(10, 11, 9, 10, 7, 8, 6, 7, 4, 5, 3, 4, 1, 2, 0, 1,
                                         14, 15, 13, 14, 11, 12, 10, 11, 8, 9, 7, 8, 5, 6, 4, 5);
    char* d = dst;
    size_t i = 0;
    for (; i + 32 <= len; i += 24) {
        __m256i in = _mm256_loadu_si256((const __m256i*)(src + i - (i ? 4 : 0)));
        if (!i) in = _mm256_permutevar8x32_epi32(in, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        in = _mm256_shuffle_epi8(in, shuf);
        __m256i t0 = _mm256_and_si256(in, _mm256_set1_epi32(0x0fc0fc00));
        __m256i t1 = _mm256_mulhi_epu16(t0, _mm256_set1_epi32(0x04000040));
        __m256i t2 = _mm256_and_si256(in, _mm256_set1_epi32(0x003f03f0));
        __m256i t3 = _mm256_mullo_epi16(t2, _mm256_set1_epi32(0x01000010));
        __m256i idx = _mm256_or_si256(t1, t3);
        __m256i r = _mm256_subs_epu8(idx, _mm256_set1_epi8(51));
        __m256i lt = _mm256_cmpgt_epi8(_mm256_set1_epi8(26), idx);
        r = _mm256_or_si256(r, _mm256_and_si256(lt, _mm256_set1_epi8(13)));
        const __m256i off = _mm256_setr_epi8(71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0,
                                             71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0);
        __m256i out = _mm256_add_epi8(_mm256_shuffle_epi8(off, r), idx);
        _mm256_storeu_si256((__m256i*)d, out);
        d += 32;
    }
    return size_t(d - dst) + (len - i);   // tail omitted in this benchmark
}

// 3. bitonic sort of 8x8 floats in registers (64 values), many live ymm
static inline void minmax(__m256& a, __m256& b) { __m256 t = _mm256_min_ps(a, b); b = _mm256_max_ps(a, b); a = t; }
OPAQUE void sort64(float* p) {
    __m256 r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(p + 8 * i);
    for (int k = 2; k <= 8; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
            for (int i = 0; i < 8; ++i) { int l = i ^ j; if (l > i) { if ((i & k) == 0) minmax(r[i], r[l]); else minmax(r[l], r[i]); } }
    // transpose 8x8 so each register holds a sorted column -> rows
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20); r[4] = _mm256_permute2f128_ps(u0, u4, 0x31);
    r[1] = _mm256_permute2f128_ps(u1, u5, 0x20); r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20); r[6] = _mm256_permute2f128_ps(u2, u6, 0x31);
    r[3] = _mm256_permute2f128_ps(u3, u7, 0x20); r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
    for (int i = 0; i < 8; ++i) _mm256_storeu_ps(p + 8 * i, r[i]);
}

// 4. softmax with a polynomial exp (Cephes-style), two passes, horizontal max/sum
static inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
static inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}
OPAQUE void softmax(float* x, size_t n) {
    __m256 mx = _mm256_set1_ps(-INFINITY);
    for (size_t i = 0; i < n; i += 8) mx = _mm256_max_ps(mx, _mm256_loadu_ps(x + i));
    __m256 m = _mm256_set1_ps(hmax(mx)), s = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) {
        __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), m));
        _mm256_storeu_ps(x + i, e);
        s = _mm256_add_ps(s, e);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
    __m256 inv = _mm256_set1_ps(1.f / _mm_cvtss_f32(h));
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
}

// 5. n-body forces, AoS (scalar-ish / gathers) vs SoA (auto-vectorised with rsqrt-free sqrt+div)
struct Body { float x, y, z, m; };
OPAQUE void forces_aos(const Body* b, float* fx, float* fy, float* fz, int n) {
    for (int i = 0; i < n; ++i) {
        float ax = 0, ay = 0, az = 0;
        for (int j = 0; j < n; ++j) {
            float dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
            float d2 = dx * dx + dy * dy + dz * dz + 1e-3f;
            float inv = b[j].m / (d2 * std::sqrt(d2));
            ax += dx * inv; ay += dy * inv; az += dz * inv;
        }
        fx[i] = ax; fy[i] = ay; fz[i] = az;
    }
}
OPAQUE void forces_soa(const float* __restrict x, const float* __restrict y, const float* __restrict z,
                       const float* __restrict m, float* __restrict fx, float* __restrict fy, float* __restrict fz, int n) {
    for (int i = 0; i < n; ++i) {
        float ax = 0, ay = 0, az = 0;
#pragma omp simd reduction(+:ax, ay, az)
        for (int j = 0; j < n; ++j) {
            float dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
            float d2 = dx * dx + dy * dy + dz * dz + 1e-3f;
            float inv = m[j] / (d2 * std::sqrt(d2));
            ax += dx * inv; ay += dy * inv; az += dz * inv;
        }
        fx[i] = ax; fy[i] = ay; fz[i] = az;
    }
}

// 6. FIR filter, 32 taps, 4 output vectors at a time (taps broadcast inside the loop)
OPAQUE void fir32(const float* in, const float* taps, float* out, size_t n) {
    for (size_t i = 0; i + 32 <= n; i += 32) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int t = 0; t < 32; ++t) {
            __m256 c = _mm256_broadcast_ss(taps + t);
            a0 = _mm256_fmadd_ps(c, _mm256_loadu_ps(in + i + t), a0);
            a1 = _mm256_fmadd_ps(c, _mm256_loadu_ps(in + i + t + 8), a1);
            a2 = _mm256_fmadd_ps(c, _mm256_loadu_ps(in + i + t + 16), a2);
            a3 = _mm256_fmadd_ps(c, _mm256_loadu_ps(in + i + t + 24), a3);
        }
        _mm256_storeu_ps(out + i, a0); _mm256_storeu_ps(out + i + 8, a1);
        _mm256_storeu_ps(out + i + 16, a2); _mm256_storeu_ps(out + i + 24, a3);
    }
}

// 7. std::experimental::simd: portable vector types, heavily templated and inlined
namespace stdx = std::experimental;
OPAQUE float mandel_row(float y0, float x0, float dx, int w, int maxit, int* out) {
    using V = stdx::native_simd<float>;
    using I = stdx::rebind_simd_t<int, V>;
    float total = 0;
    for (int px = 0; px < w; px += int(V::size())) {
        V cx([&](int l) { return x0 + dx * float(px + l); });
        V cy = y0, zx = 0, zy = 0;
        V it = 0;
        for (int k = 0; k < maxit; ++k) {
            V zx2 = zx * zx, zy2 = zy * zy;
            auto live = (zx2 + zy2) < 4.f;
            if (stdx::none_of(live)) break;
            V nzx = zx2 - zy2 + cx;
            zy = 2.f * zx * zy + cy;
            zx = nzx;
            stdx::where(live, it) += 1.f;
        }
        stdx::static_simd_cast<I>(it).copy_to(out + px, stdx::element_aligned);
        total += stdx::reduce(it);
    }
    return total;
}

// 8. AVX-512 histogram: gather, add, scatter; vpconflictd finds duplicate keys in a vector (the scatter
//    would lose increments), which take a scalar path
__attribute__((target("avx512f,avx512cd,avx512vl,avx512bw"), NOIPA noinline))
void histogram512(const uint32_t* keys, size_t n, uint32_t* hist) {
    const __m512i one = _mm512_set1_epi32(1), mask = _mm512_set1_epi32(255);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i k = _mm512_and_si512(_mm512_loadu_si512(keys + i), mask);
        if (_mm512_test_epi32_mask(_mm512_conflict_epi32(k), _mm512_conflict_epi32(k))) {
            for (int l = 0; l < 16; ++l) ++hist[keys[i + l] & 255];
            continue;
        }
        __m512i h = _mm512_i32gather_epi32(k, hist, 4);
        _mm512_i32scatter_epi32(hist, k, _mm512_add_epi32(h, one), 4);
    }
    for (; i < n; ++i) ++hist[keys[i] & 255];
}

// 9. AES: CBC encryption is one serial chain (each block needs the previous one); CTR with VAES
//    runs 4 ymm = 8 blocks side by side
OPAQUE void aes_cbc_encrypt(const __m128i* rk, const __m128i* in, __m128i* out, size_t nblocks, __m128i iv) {
    __m128i x = iv;
    for (size_t b = 0; b < nblocks; ++b) {
        x = _mm_xor_si128(_mm_xor_si128(x, _mm_loadu_si128(in + b)), rk[0]);
        for (int r = 1; r < 10; ++r) x = _mm_aesenc_si128(x, rk[r]);
        x = _mm_aesenclast_si128(x, rk[10]);
        _mm_storeu_si128(out + b, x);
    }
}
OPAQUE void aes_ctr_vaes(const __m128i* rk, const uint8_t* in, uint8_t* out, size_t nblocks, uint64_t ctr) {
    __m256i k[11];
    for (int r = 0; r < 11; ++r) k[r] = _mm256_broadcastsi128_si256(rk[r]);
    for (size_t b = 0; b + 8 <= nblocks; b += 8, ctr += 8) {
        __m256i s0 = _mm256_set_epi64x(0, ctr + 1, 0, ctr), s1 = _mm256_set_epi64x(0, ctr + 3, 0, ctr + 2);
        __m256i s2 = _mm256_set_epi64x(0, ctr + 5, 0, ctr + 4), s3 = _mm256_set_epi64x(0, ctr + 7, 0, ctr + 6);
        s0 = _mm256_xor_si256(s0, k[0]); s1 = _mm256_xor_si256(s1, k[0]);
        s2 = _mm256_xor_si256(s2, k[0]); s3 = _mm256_xor_si256(s3, k[0]);
        for (int r = 1; r < 10; ++r) {
            s0 = _mm256_aesenc_epi128(s0, k[r]); s1 = _mm256_aesenc_epi128(s1, k[r]);
            s2 = _mm256_aesenc_epi128(s2, k[r]); s3 = _mm256_aesenc_epi128(s3, k[r]);
        }
        s0 = _mm256_aesenclast_epi128(s0, k[10]); s1 = _mm256_aesenclast_epi128(s1, k[10]);
        s2 = _mm256_aesenclast_epi128(s2, k[10]); s3 = _mm256_aesenclast_epi128(s3, k[10]);
        const __m256i* src = (const __m256i*)(in + 16 * b);
        __m256i* dst = (__m256i*)(out + 16 * b);
        _mm256_storeu_si256(dst + 0, _mm256_xor_si256(s0, _mm256_loadu_si256(src + 0)));
        _mm256_storeu_si256(dst + 1, _mm256_xor_si256(s1, _mm256_loadu_si256(src + 1)));
        _mm256_storeu_si256(dst + 2, _mm256_xor_si256(s2, _mm256_loadu_si256(src + 2)));
        _mm256_storeu_si256(dst + 3, _mm256_xor_si256(s3, _mm256_loadu_si256(src + 3)));
    }
}

// 10. CRC-style folding with carry-less multiply: 128-bit PCLMULQDQ (one lane) vs 256-bit VPCLMULQDQ
OPAQUE __m128i fold128(const __m128i* p, size_t n, __m128i k) {
    __m128i x = _mm_loadu_si128(p);
    for (size_t i = 1; i < n; ++i)
        x = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k, 0x00), _mm_clmulepi64_si128(x, k, 0x11)),
                          _mm_loadu_si128(p + i));
    return x;
}
OPAQUE __m256i fold256x4(const __m256i* p, size_t n, __m256i k) {
    __m256i x0 = _mm256_loadu_si256(p), x1 = _mm256_loadu_si256(p + 1);
    __m256i x2 = _mm256_loadu_si256(p + 2), x3 = _mm256_loadu_si256(p + 3);
    for (size_t i = 4; i + 4 <= n; i += 4) {
#define FOLD(x, j) x = _mm256_xor_si256(_mm256_xor_si256(_mm256_clmulepi64_epi128(x, k, 0x00), \
                                                         _mm256_clmulepi64_epi128(x, k, 0x11)), _mm256_loadu_si256(p + i + j))
        FOLD(x0, 0); FOLD(x1, 1); FOLD(x2, 2); FOLD(x3, 3);
#undef FOLD
    }
    return _mm256_xor_si256(_mm256_xor_si256(x0, x1), _mm256_xor_si256(x2, x3));
}

// 11. device-style doorbells and descriptor submission with direct stores
struct alignas(64) Desc { uint64_t w[8]; };
OPAQUE void ring_doorbells(volatile uint32_t* bell, const uint32_t* tail, size_t n) {
    for (size_t i = 0; i < n; ++i) _directstoreu_u32((void*)bell, tail[i]);   // no fence: weakly ordered
}
OPAQUE void submit_descs(Desc* portal, const Desc* descs, size_t n, volatile uint64_t* flag) {
    for (size_t i = 0; i < n; ++i) _movdir64b(portal, descs + i);
    _mm_sfence();                       // order the direct stores before publishing
    *flag = n;
}

// 12. streaming copy with non-temporal stores, with and without the fence before publishing
OPAQUE void stream_copy(float* __restrict dst, const float* __restrict src, size_t n, volatile int* ready) {
    for (size_t i = 0; i + 8 <= n; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
    *ready = 1;                         // BUG: another core can see ready=1 before the data
}
OPAQUE void stream_copy_fenced(float* __restrict dst, const float* __restrict src, size_t n, volatile int* ready) {
    for (size_t i = 0; i + 8 <= n; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
    _mm_sfence();
    *ready = 1;
}

// 13. AVX2 odds and ends: masked tail store, dot-product instruction, 32-bit multiply hash
OPAQUE void scale_tail(float* x, size_t n, float s) {
    __m256 vs = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i m = _mm256_cmpgt_epi32(_mm256_set1_epi32(int(n - i)), lane);
    _mm256_maskstore_ps(x + i, m, _mm256_mul_ps(_mm256_maskload_ps(x + i, m), vs));
}
OPAQUE float dots4(const float* a, const float* b, size_t n) {
    __m128 acc = _mm_setzero_ps();
    for (size_t i = 0; i + 4 <= n; i += 4) acc = _mm_add_ps(acc, _mm_dp_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), 0xF1));
    return _mm_cvtss_f32(acc);
}
OPAQUE void hash_mul(uint32_t* h, const uint32_t* k, size_t n) {
    const __m256i m1 = _mm256_set1_epi32(0xcc9e2d51), m2 = _mm256_set1_epi32(0x1b873593);
    for (size_t i = 0; i + 8 <= n; i += 8) {
        __m256i x = _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(k + i)), m1);
        x = _mm256_or_si256(_mm256_slli_epi32(x, 15), _mm256_srli_epi32(x, 17));
        _mm256_storeu_si256((__m256i*)(h + i), _mm256_mullo_epi32(x, m2));
    }
}

int main(int argc, char**) {
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 20;
    const size_t N = 1 << 16;
    std::vector<uint8_t> json(N);
    for (size_t i = 0; i < N; ++i) json[i] = "{\"a\": [1, 2, 3], \"bb\": true}  "[i % 31];
    std::vector<uint32_t> pos(N);
    std::vector<char> b64(N * 2);
    std::vector<float> f(N), g(N), o(N);
    for (size_t i = 0; i < N; ++i) { f[i] = float((i * 2654435761u) % 1000) / 100.f; g[i] = std::sin(float(i)); }
    const int NB = 1024;
    std::vector<Body> bodies(NB);
    std::vector<float> bx(NB), by(NB), bz(NB), bm(NB), fx(NB), fy(NB), fz(NB);
    for (int i = 0; i < NB; ++i) {
        bodies[i] = {float(i % 17), float(i % 13), float(i % 11), 1.f + i % 3};
        bx[i] = bodies[i].x; by[i] = bodies[i].y; bz[i] = bodies[i].z; bm[i] = bodies[i].m;
    }
    std::vector<int> it(1024);
    std::vector<uint32_t> keys(N), hist(256);
    for (size_t i = 0; i < N; ++i) keys[i] = uint32_t(i * 7919u) >> 3;
    __m128i rk[11];
    for (int i = 0; i < 11; ++i) rk[i] = _mm_set1_epi32(0x9e3779b9 * (i + 1));
    unsigned ea, eb, ec, ed;
    asm volatile("cpuid" : "=a"(ea), "=b"(eb), "=c"(ec), "=d"(ed) : "a"(7), "c"(0));
    bool has_movdir = ((ec >> 27) & 1) && ((ec >> 28) & 1);     // CPUID.7.0:ECX MOVDIRI, MOVDIR64B
    bool has_vaes = (ec >> 9) & 1, has_vpclmul = (ec >> 10) & 1;
    static volatile uint32_t bell;
    static Desc portal, descs[16];
    static volatile uint64_t flag;
    static volatile int ready;
    double acc = 0;
    for (int r = 0; r < reps; ++r) {
        acc += find_structurals(json.data(), N, pos.data());
        acc += base64_encode(json.data(), N, b64.data());
        for (size_t i = 0; i + 64 <= 4096; i += 64) sort64(f.data() + i);
        std::copy(g.begin(), g.begin() + 4096, o.begin());
        softmax(o.data(), 4096);
        acc += o[17];
        forces_aos(bodies.data(), fx.data(), fy.data(), fz.data(), NB / 2);
        forces_soa(bx.data(), by.data(), bz.data(), bm.data(), fx.data(), fy.data(), fz.data(), NB);
        acc += fx[3];
        fir32(g.data(), f.data(), o.data(), 8192);
        acc += o[100];
        for (int y = 0; y < 16; ++y) acc += mandel_row(-1.f + y * 0.125f, -2.f, 0.003f, 1024, 64, it.data());
        if (__builtin_cpu_supports("avx512cd")) histogram512(keys.data(), N, hist.data());
        aes_cbc_encrypt(rk, (const __m128i*)json.data(), (__m128i*)b64.data(), 2048, rk[3]);
        if (has_vaes) aes_ctr_vaes(rk, json.data(), (uint8_t*)b64.data(), 2048, r);
        acc += _mm_cvtsi128_si32(fold128((const __m128i*)json.data(), 2048, rk[1]));
        if (has_vpclmul)
            acc += _mm256_extract_epi32(fold256x4((const __m256i*)json.data(), 1024, _mm256_set1_epi64x(0x1db710641)), 0);
        if (has_movdir) {
            ring_doorbells(&bell, keys.data(), 256);
            submit_descs(&portal, descs, 16, &flag);
        }
        stream_copy(o.data(), f.data(), 8192, &ready);
        stream_copy_fenced(o.data(), f.data(), 8192, &ready);
        scale_tail(o.data(), 1003, 0.5f);
        acc += dots4(f.data(), g.data(), 4096);
        hash_mul(hist.data(), keys.data(), 256);
    }
    if (__builtin_cpu_supports("avx512cd")) {        // check the vector histogram against a scalar one
        std::vector<uint32_t> h1(256), h2(256);
        histogram512(keys.data(), N, h1.data());
        for (size_t i = 0; i < N; ++i) ++h2[keys[i] & 255];
        if (h1 != h2) { printf("histogram mismatch\n"); return 1; }
    }
    printf("%g %u %d\n", acc, hist[3], argc);
}
