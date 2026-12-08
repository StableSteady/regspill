// Stack realignment (alignas(32) local + AVX) and a reload followed by register moves.
#include <cstdint>
#include <cstring>
__attribute__((noipa)) void sink(const void*) {}
__attribute__((noipa)) int ext(int x) { asm volatile("" : "+r"(x)); return x + 1; }
// 32-byte aligned local forces stack realignment (and rsp, -32)
__attribute__((noipa)) int aligned_work(const float* in, int n) {
    alignas(32) float buf[16];
    int acc = ext(n);
    for (int i = 0; i < 16; ++i) buf[i] = in[i] * 2.0f;
    sink(buf);
    int a = ext(acc), b = ext(a), c = ext(b), d = ext(c), e = ext(d), f = ext(e), g = ext(f);
    return a + b + c + d + e + f + g + acc + int(buf[3]);
}
// reload followed by a register-to-register move
__attribute__((noipa)) long regmove(long x, long n) {
    long k = ext(int(x));
    long v0 = ext(1), v1 = ext(2), v2 = ext(3), v3 = ext(4), v4 = ext(5), v5 = ext(6), v6 = ext(7);
    long s = 0;
    for (long i = 0; i < n; ++i) s += (k ^ i) * (i | 1);
    return s + v0 + v1 + v2 + v3 + v4 + v5 + v6 + k;
}
int main(int argc, char**) { float in[16] = {1}; return aligned_work(in, argc) + int(regmove(argc, 100)); }
