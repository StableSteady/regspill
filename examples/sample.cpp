// Test cases for regspill: each function is built to force a different storage outcome.
#include <cstdio>
#include <cstdint>

// Stop the optimizer from inlining or "seeing through" these test functions.
#if defined(__clang__)
#define OPAQUE __attribute__((noinline))
#else
#define OPAQUE __attribute__((noipa))
#endif

OPAQUE void opaque(int* p) { asm volatile("" : : "r"(p) : "memory"); }
OPAQUE int ext(int x) { asm volatile("" : "+r"(x)); return x * 3 + 1; }

// Simple loop: everything should live in registers at -O2.
OPAQUE int64_t sum(const int* a, int n) {
    int64_t total = 0;
    for (int i = 0; i < n; ++i) total += a[i];
    return total;
}

// Address taken -> `x` must have a stack slot, whatever the optimization level.
OPAQUE int addr_taken(int v) {
    int x = v * 2;
    opaque(&x);
    return x + 1;
}

// Many values live across calls: callee-saved regs run out -> some go to the stack.
OPAQUE int pressure(int a, int b) {
    int v0 = ext(a),     v1 = ext(b),      v2 = ext(a + b),  v3 = ext(a - b);
    int v4 = ext(a * b), v5 = ext(a ^ b),  v6 = ext(a | b),  v7 = ext(a & b);
    int v8 = ext(v0 + v1);
    // every value is still needed after this call
    int w = ext(v8);
    return (v0 * w) ^ (v1 * v2) ^ (v3 * v4) ^ (v5 * v6) ^ (v7 * v8) ^ (v0 + v1 + v2 + v3);
}

// k is computed first and survives a burst of calls; n (a parameter) is needed again only by
// the loop. GCC parks n on the stack across the calls, then reloads it into a register for the
// loop. The debug info keeps saying "stack"; regspill finds the register copy from the asm.
OPAQUE int reload_loop(int a, int n) {
    int k  = ext(a);
    int x0 = ext(a + 1), x1 = ext(a + 2), x2 = ext(a + 3), x3 = ext(a + 4);
    int x4 = ext(a + 5), x5 = ext(a + 6), x6 = ext(a + 7), x7 = ext(a + 8);
    int x8 = ext(a + 9), x9 = ext(a + 10);
    int s = 0;
    for (int i = 0; i < n; ++i)
        s += (k * i) ^ (s >> 3);
    return s + x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9;
}

struct Vec3 { float x, y, z; };
OPAQUE float dot(Vec3 a, Vec3 b) {
    float r = a.x * b.x + a.y * b.y + a.z * b.z;
    return r;
}

int main(int argc, char**) {
    int arr[8] = {1, 2, 3, 4, 5, 6, 7, argc};
    std::printf("%lld %d %d %f\n", (long long)sum(arr, 8), addr_taken(argc),
                pressure(argc, 7), dot({1, 2, 3}, {4, 5, (float)argc}));
    std::printf("%d\n", reload_loop(argc, 100));
}
