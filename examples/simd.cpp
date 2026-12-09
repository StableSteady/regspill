// SIMD examples for regspill. Build (AVX2):
//   g++ -O3 -g -march=x86-64-v3 simd.cpp -o simd
// AVX-512 functions are compiled with target("avx512f,avx512bw,avx512vl") and only run when
// the CPU supports them.
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(__clang__)
#define OPAQUE __attribute__((noinline))
#define NOIPA
#else
#define OPAQUE __attribute__((noipa, noinline))
#define NOIPA noipa,
#endif

OPAQUE float ext_scale(float x) { return x * 1.0001f; }

// 1. clean AVX2 dot product: 4 accumulators, everything in ymm registers
OPAQUE float dot_avx2(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float r = _mm_cvtss_f32(h);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

// 2. too many live vectors: 6x3 GEMM-like micro-kernel with 18 accumulators + operands > 16 ymm
OPAQUE void kernel_pressure(const float* A, const float* B, float* C, size_t k, size_t ldc) {
    __m256 c[6][3];
    for (int r = 0; r < 6; ++r)
        for (int j = 0; j < 3; ++j) c[r][j] = _mm256_loadu_ps(C + r * ldc + 8 * j);
    for (size_t p = 0; p < k; ++p) {
        __m256 b0 = _mm256_loadu_ps(B + p * 24), b1 = _mm256_loadu_ps(B + p * 24 + 8),
               b2 = _mm256_loadu_ps(B + p * 24 + 16);
        for (int r = 0; r < 6; ++r) {
            __m256 a = _mm256_broadcast_ss(A + p * 6 + r);
            c[r][0] = _mm256_fmadd_ps(a, b0, c[r][0]);
            c[r][1] = _mm256_fmadd_ps(a, b1, c[r][1]);
            c[r][2] = _mm256_fmadd_ps(a, b2, c[r][2]);
        }
    }
    for (int r = 0; r < 6; ++r)
        for (int j = 0; j < 3; ++j) _mm256_storeu_ps(C + r * ldc + 8 * j, c[r][j]);
}

// 3. vectors live across a call: every vector register is caller-saved in the SysV ABI
OPAQUE void across_call(const float* x, size_t n, float* out) {
    __m256 acc = _mm256_setzero_ps(), m = _mm256_set1_ps(0.5f);
    for (size_t i = 0; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, m, acc);
        m = _mm256_set1_ps(ext_scale(x[i]));   // call in the loop: acc and v are spilled around it
    }
    _mm256_storeu_ps(out, acc);
}

// 4. auto-vectorised
OPAQUE void saxpy(float* __restrict y, const float* __restrict x, float a, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

// 5. strict-FP reduction: GCC will not vectorise it without -ffast-math / -fassociative-math
OPAQUE float sum_strict(const float* x, size_t n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

// 6. gather
OPAQUE float gather_sum(const float* table, const int* idx, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i + 8 <= n; i += 8) {
        __m256i ix = _mm256_loadu_si256((const __m256i*)(idx + i));
        acc = _mm256_add_ps(acc, _mm256_i32gather_ps(table, ix, 4));
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

// 7. building a vector through memory from scalars: narrow stores, then a wide load
OPAQUE __m256 build_through_memory(const float* x, const int* idx) {
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = x[idx[i]] * 2.0f;
    return _mm256_load_ps(tmp);
}

OPAQUE float use_built(const float* x, const int* idx, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < n; ++i) acc = _mm256_add_ps(acc, build_through_memory(x, idx + (i & 7)));
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    return t[0] + t[7];
}

// 8. lane-crossing permutes in a loop
OPAQUE void reverse8(float* x, size_t n) {
    const __m256i rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (size_t i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_permutevar8x32_ps(_mm256_loadu_ps(x + i), rev));
}

// 9. legacy (non-VEX) SSE code in an AVX program, e.g. a TU or library built without -mavx
__attribute__((target("no-avx"), NOIPA noinline)) float sse_sum4(const float* x) {
    float s = 0;
    for (int i = 0; i < 4; ++i) s += x[i] * x[i];
    return s;
}

// 10. AVX-512 with masks
__attribute__((target("avx512f,avx512bw,avx512vl"), NOIPA noinline))
size_t compress_positive(float* out, const float* in, size_t n) {
    size_t o = 0, i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(in + i);
        __mmask16 m = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GT_OQ);
        _mm512_mask_compressstoreu_ps(out + o, m, v);
        o += __builtin_popcount(m);
    }
    for (; i < n; ++i) if (in[i] > 0) out[o++] = in[i];
    return o;
}

__attribute__((target("avx512f,avx512bw,avx512vl"), NOIPA noinline))
void scale512(float* x, size_t n, float s) {
    __m512 vs = _mm512_set1_ps(s);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
    __mmask16 tail = (__mmask16)((1u << (n - i)) - 1);
    _mm512_mask_storeu_ps(x + i, tail, _mm512_mul_ps(_mm512_maskz_loadu_ps(tail, x + i), vs));
}

int main(int argc, char**) {
    const size_t n = 1 << 14;
    std::vector<float> a(n), b(n), c(6 * 24 + 6 * 64, 0.0f), out(n);
    std::vector<int> idx(n);
    for (size_t i = 0; i < n; ++i) { a[i] = float(int(i % 7) - 3); b[i] = (i % 5) * 0.5f; idx[i] = (i * 7919) % n; }
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 200;
    double acc = 0;
    for (int r = 0; r < reps; ++r) {
        acc += dot_avx2(a.data(), b.data(), n);
        kernel_pressure(a.data(), b.data(), c.data(), 64, 24);
        acc += c[7] * 1e-9;
        across_call(b.data(), 64, c.data());
        std::fill(out.begin(), out.end(), 1.0f);
        saxpy(out.data(), a.data(), 0.5f, n);
        acc += sum_strict(out.data(), n);
        acc += gather_sum(a.data(), idx.data(), n);
        acc += use_built(a.data(), idx.data(), 256);
        reverse8(out.data(), n);
        acc += sse_sum4(a.data() + argc);
        if (__builtin_cpu_supports("avx512f")) {
            acc += compress_positive(out.data(), a.data(), n);
            scale512(out.data(), n - 3, 0.999f);
            acc += out[5];
        }
    }
    printf("%f\n", acc);
}
