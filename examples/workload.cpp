// A mixed workload to exercise regspill on realistic code:
//   - SHA-256 block transform   (classic register pressure: 8 state words + message schedule)
//   - Dijkstra over std::vector / std::priority_queue (deep template inlining)
//   - sorting records with a multi-key lambda comparator (std::sort instantiation)
//   - an LZ77-style compressor with a hash table (tight loop, many live pointers)
//   - a 64-bit streaming hash with 4 parallel lanes (xxHash-like mixing)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <string>
#include <vector>
#include <cstdlib>


// ---------------------------------------------------------------- SHA-256
namespace sha {
static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

// regspill: no-spills-in-loops, no-div, no-jcc-erratum
__attribute__((noinline)) void transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = uint32_t(block[4 * i]) << 24 | uint32_t(block[4 * i + 1]) << 16 |
               uint32_t(block[4 * i + 2]) << 8 | uint32_t(block[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

std::string digest(const std::string& msg) {
    uint32_t st[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m = msg;
    uint64_t bits = uint64_t(msg.size()) * 8;
    m.push_back(char(0x80));
    while (m.size() % 64 != 56) m.push_back(0);
    for (int i = 7; i >= 0; --i) m.push_back(char(bits >> (8 * i)));
    for (size_t off = 0; off < m.size(); off += 64)
        transform(st, reinterpret_cast<const uint8_t*>(m.data() + off));
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", st[i]);
    return std::string(out, 64);
}
}  // namespace sha

// ---------------------------------------------------------------- Dijkstra
struct Edge { int to; int w; };

__attribute__((noinline)) std::vector<long long>
dijkstra(const std::vector<std::vector<Edge>>& g, int src) {
    const long long INF = (1LL << 62);
    std::vector<long long> dist(g.size(), INF);
    using Item = std::pair<long long, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[src] = 0;
    pq.push({0, src});
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d != dist[u]) continue;
        for (const Edge& e : g[u]) {
            long long nd = d + e.w;
            if (nd < dist[e.to]) {
                dist[e.to] = nd;
                pq.push({nd, e.to});
            }
        }
    }
    return dist;
}

// ---------------------------------------------------------------- sorting records
struct Order {
    int customer;
    int priority;
    double amount;
    uint32_t id;
};

__attribute__((noinline)) void sort_orders(std::vector<Order>& v, double threshold) {
    std::sort(v.begin(), v.end(), [threshold](const Order& x, const Order& y) {
        bool bx = x.amount >= threshold, by = y.amount >= threshold;
        if (bx != by) return bx > by;                 // big orders first
        if (x.priority != y.priority) return x.priority > y.priority;
        if (x.customer != y.customer) return x.customer < y.customer;
        return x.id < y.id;
    });
}

// ---------------------------------------------------------------- LZ77-style compressor
// regspill: no-spills-in-loops, max-frame=4096, allow-calls=memcpy
// Greedy matcher with a 4-byte hash table. Output: [literal-run len][literals][match len][offset].
__attribute__((noinline)) size_t lz_compress(const uint8_t* src, size_t n, uint8_t* dst) {
    constexpr int HBITS = 14;
    uint32_t table[1 << HBITS];
    std::memset(table, 0, sizeof table);
    const uint8_t* ip = src;
    const uint8_t* anchor = src;
    const uint8_t* const end = src + n;
    const uint8_t* const mflimit = n > 12 ? end - 12 : src;
    uint8_t* op = dst;
    auto hash4 = [](const uint8_t* p) {
        uint32_t v; std::memcpy(&v, p, 4);
        return (v * 2654435761u) >> (32 - HBITS);
    };
    auto put_varint = [&op](size_t v) {
        while (v >= 0x80) { *op++ = uint8_t(v | 0x80); v >>= 7; }
        *op++ = uint8_t(v);
    };
    while (ip < mflimit) {
        uint32_t h = hash4(ip);
        const uint8_t* ref = src + table[h];
        table[h] = uint32_t(ip - src);
        uint32_t a, b;
        std::memcpy(&a, ip, 4); std::memcpy(&b, ref, 4);
        if (ref >= ip || ip - ref > 65535 || a != b) { ++ip; continue; }
        const uint8_t* mp = ip + 4;
        const uint8_t* rp = ref + 4;
        while (mp < end && *mp == *rp) { ++mp; ++rp; }
        size_t lit = size_t(ip - anchor);
        put_varint(lit);
        std::memcpy(op, anchor, lit); op += lit;
        put_varint(size_t(mp - ip));
        uint16_t off = uint16_t(ip - ref);
        *op++ = uint8_t(off); *op++ = uint8_t(off >> 8);
        ip = anchor = mp;
    }
    size_t lit = size_t(end - anchor);
    put_varint(lit);
    std::memcpy(op, anchor, lit); op += lit;
    return size_t(op - dst);
}

// ---------------------------------------------------------------- 4-lane 64-bit hash
static inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL,
                          P3 = 0x165667B19E3779F9ULL, P4 = 0x85EBCA77C2B2AE63ULL;

// regspill: no-reloads-in-loops, no-calls, max-cycles=8
__attribute__((noinline)) uint64_t hash64(const uint8_t* p, size_t len, uint64_t seed) {
    const uint8_t* const end = p + len;
    uint64_t h;
    if (len >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        const uint8_t* const limit = end - 32;
        do {
            uint64_t k[4];
            std::memcpy(k, p, 32);
            v1 = rotl(v1 + k[0] * P2, 31) * P1;
            v2 = rotl(v2 + k[1] * P2, 31) * P1;
            v3 = rotl(v3 + k[2] * P2, 31) * P1;
            v4 = rotl(v4 + k[3] * P2, 31) * P1;
            p += 32;
        } while (p <= limit);
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        for (uint64_t v : {v1, v2, v3, v4}) {
            h ^= rotl(v * P2, 31) * P1;
            h = h * P1 + P4;
        }
    } else {
        h = seed + P3;
    }
    h += uint64_t(len);
    while (p + 8 <= end) {
        uint64_t k; std::memcpy(&k, p, 8);
        h ^= rotl(k * P2, 31) * P1;
        h = rotl(h, 27) * P1 + P4;
        p += 8;
    }
    while (p < end) {
        h ^= (*p++) * P3;
        h = rotl(h, 11) * P1;
    }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

// ---------------------------------------------------------------- driver
int main(int argc, char** argv) {
    const int reps = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 1;   // repeat for profiling
    unsigned long long sink = 0;
    for (int rep = 0; rep < reps; ++rep) {
    uint32_t seed = 12345u + uint32_t(argc) + uint32_t(rep);
    auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };

    // graph
    const int N = 2000;
    std::vector<std::vector<Edge>> g(N);
    for (int u = 0; u < N; ++u)
        for (int k = 0; k < 6; ++k) g[u].push_back({int(rnd() % N), int(rnd() % 100 + 1)});
    auto dist = dijkstra(g, 0);
    long long total = 0;
    for (long long d : dist) total += d < (1LL << 62) ? d : 0;

    // orders
    std::vector<Order> orders(5000);
    for (auto& o : orders) o = {int(rnd() % 300), int(rnd() % 5), (rnd() % 100000) / 100.0, rnd()};
    sort_orders(orders, 500.0);

    // compress + hash
    std::string text;
    for (int i = 0; i < 4000; ++i) text += "order " + std::to_string(orders[i % 5000].id % 977) + ";";
    std::vector<uint8_t> buf(text.size() + text.size() / 64 + 64);
    size_t clen = lz_compress(reinterpret_cast<const uint8_t*>(text.data()), text.size(), buf.data());
    unsigned long long hc = hash64(buf.data(), clen, 0);
    unsigned long long ht = hash64(reinterpret_cast<const uint8_t*>(text.data()), text.size(), 7);

    sink += hc ^ ht ^ uint64_t(total) ^ clen;
    if (rep + 1 < reps) continue;
    std::printf("dijkstra total=%lld  first order=%u  lz %zu->%zu  hash=%016llx/%016llx  sink=%llx\n",
                total, orders[0].id, text.size(), clen, hc, ht, sink);
    std::printf("sha256(\"%s\") = %s\n", argc > 1 ? argv[1] : "abc",
                sha::digest(argc > 1 ? argv[1] : "abc").c_str());
    }
    std::string big(1 << 20, 'x');
    for (int rep = 0; rep < reps; ++rep) big[rep % big.size()] ^= char(sha::digest(big).size());
}
