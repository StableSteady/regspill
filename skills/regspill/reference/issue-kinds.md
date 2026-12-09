# Issue kinds: what they mean, how to check them, what to try

Each entry: meaning, how to confirm in the asm (`--asm -f NAME` or MCP `asm`/`variable`), typical
fixes, and when to ignore it.

## reload-in-loop / spill-in-loop
A variable or compiler temporary is loaded from (stored to) its stack slot inside a loop.
- Confirm: the `↑ x` / `↓ x` instruction has a loop depth (`dN` in MCP asm) and heat. Look for the
  cause nearby: usually a `call` in the loop (caller-saved registers die), or more live values than
  registers (x86-64 has 15 usable GPRs, 16 vector registers without AVX-512).
- Try: make the callee inlinable or move the call out of the loop; move the rare path into a
  `[[gnu::cold]]`/noinline function; keep fewer values live across the loop body (recompute cheap
  ones, narrow scopes, split the loop); pass small structs by value instead of keeping pointers.
- Ignore: no samples, or the loop runs a handful of times.

## pressure-hotspot
Function-level summary when a function has 40+ spills/reloads inside loops (typically a huge function
after inlining, e.g. 64 KB with hundreds of loops). The individual reload issues are symptoms.
- Try: profile first (only hot loops matter), then PGO (-fprofile-use), noinline/cold on rarely used
  helpers, split big switches/state machines into functions, narrower scopes.

## call-in-loop
A call inside a loop.
- Confirm: the call target (`<name>`) and whether values around it are spilled (`tmpN`).
- Try: inline it (definition visible in the header, `-flto`, `[[gnu::always_inline]]`), hoist it,
  batch the work, or split the loop so the call happens on a cold path.

## heavy-call
A call to allocation (`operator new`, `malloc`, `free`), I/O or formatting, locks, the TLS helper
`__tls_get_addr`, a function-local static guard, `dynamic_cast`, or an out-of-line `memcpy`.
- Try: reserve/pre-allocate or use pools; log asynchronously; `-ftls-model=initial-exec` (or
  cache the TLS pointer in a local); hoist function-local statics or make them `constinit`;
  fixed-size copies the compiler can inline.

## sf-stall
A load reads bytes that were written by narrower or misaligned stores a few instructions earlier,
so store-to-load forwarding fails (about 10-15 cycles on Intel).
- Confirm: the stores (e.g. an 8-byte and a 4-byte store) and the wider load (e.g. a 16-byte
  `movdqa`) at overlapping offsets; the message names both addresses.
- Typical source: building a small struct/pair in memory field by field and copying it as a whole
  (`push({a, b})`, aggregate copies).
- Try: construct the object in place (`emplace`), make the fields the same width or the object 16
  bytes so it is written in one store, or keep it in registers.

## sf-trip
A value is stored and read back soon after through memory (forwarding works, but adds ~4-6
cycles to the dependency chain). Usually a spill or a local whose address escapes.

## div / fp-div
Integer division (15-90 cycles) or floating-point divide/sqrt in the path.
- Try: divide by constants or powers of two, precompute reciprocals (libdivide), hoist.

## atomic / fence / serialize / syscall
Locked read-modify-write (full barrier), `mfence`/`lfence`, `cpuid`, kernel entry.
- Try: per-thread counters, batching, release/acquire instead of seq_cst (no fence on x86 for
  loads/stores), avoid syscalls on the hot path.

## indirect-call / indirect-jump
Virtual call / function pointer / `std::function`; or a switch jump table.
- Try: devirtualise (`final`, templates/CRTP, switch on a type tag); test the hot case first.

## jcc-erratum
A branch crossing or ending at a 32-byte boundary; slower only on Skylake-derived Intel cores
with the microcode update. Info-only for other targets.
- Try: `-Wa,-mbranches-within-32B-boundaries` (GCC) / `-mbranches-within-32B-boundaries` (Clang).

## large-frame / stack-probe
Frame over a page: each call touches several pages (page faults and TLB misses when cold), and
with `-fstack-clash-protection` a probe loop runs on entry.
- Try: move big buffers off the stack (member, `thread_local`, preallocated).

## loop-align, avx-sse-mix, stack-protector, tls, tsc, pause
Informational. Loop alignment rarely matters except for tiny hot loops (`-falign-loops=32`);
mixing legacy SSE with 256-bit AVX without `vzeroupper` can cost transitions; the stack protector
adds a load/compare/branch per call; TLS access via `fs:`; `rdtsc`; spin-wait `pause`.

## SIMD (x86)

### scalar-loop
An inner loop does scalar FP math (`addss`, `vfmadd231sd`, ...) and no packed math: not vectorised.
Shown as info when another loop in the function is vectorised (probably its remainder loop).
- Confirm: `-fopt-info-vec-missed` (GCC) / `-Rpass-missed=loop-vectorize` (Clang) says why.
- Try: reassociation for FP reductions (`-fassociative-math`, or `#pragma omp simd reduction(+:s)`
  with `-fopenmp-simd`), `__restrict` for aliasing, remove calls/early exits, unit strides.

### fp-chain
Several add/FMA per iteration accumulate into one register that nothing else in the loop redefines:
a serial dependency chain, so the loop runs at (ops × add latency) per iteration. llvm-mca's
cycles/iteration usually confirms it (e.g. 8 adds → ~32 cycles).
- Try: 4-8 independent accumulators combined after the loop (needs reassociation for compiler code).

### vector-pressure
Vector values are stored to and reloaded from stack slots inside a SIMD loop: either all 16 ymm (32
zmm) registers are in use, or the loop calls a function (no vector register survives a call in the
SysV ABI). Reloads of vector temporaries in the same loop carry the same hint.
- Confirm: the loop's `N/16 vector regs` and `vector spill/reload` counts; `↓ tmpN` / `↑ tmpN` with
  `ymmword ptr [rsp + ...]` in the asm.
- Try: fewer accumulators / less unrolling, use constants as memory operands or broadcasts, AVX-512 or
  ymm16-31 (32 registers), split the loop, inline or hoist the call.

### gather / scatter / compress-store
One memory access per element. Gathers are slow on AMD Zen 1-3 and on Intel Skylake through Ice
Lake/Tiger Lake with the Downfall (GDS) mitigation; scatters are slow everywhere;
`vcompressps`/`vpcompressd` straight to memory is microcoded and very slow on Zen 4.
- Try: SoA layout, contiguous loads + permutes, compress into a register then store.

### horizontal
`haddps`/`phaddd` in a loop: 3 uops each. Keep vertical accumulators, reduce once after the loop.

### vzeroupper / sse-legacy / avx-sse-mix
Upper halves of ymm0-15/zmm0-15 dirty at a return, or at a call into code that may run legacy
(non-VEX) SSE (a library call, or a function in the binary that contains legacy SSE), or legacy SSE in
an AVX binary: transition penalties (pre-Skylake) or false dependencies. Calls into VEX-only code in the
same binary are fine (GCC omits `vzeroupper` there on purpose) and are not reported.

### avx512-freq
512-bit instructions on Skylake-SP/Cascade Lake/Cooper Lake lower the core clock for a while. Only
reported for those targets (or an unknown one). Try `-mprefer-vector-width=256` and measure.

### isa
An instruction the target CPU (`--mcpu`) does not have, per the installed clang/gcc's `-march`
definition (VAES/VPCLMULQDQ before Ice Lake / Zen 3, MOVDIRI/MOVDIR64B outside Tremont, Tiger Lake,
Alder Lake and Sapphire Rapids or later, AVX-512 on Zen 3 / client Intel, ...). Faults unless the code is
only reached behind a runtime CPU check (`__builtin_cpu_supports`, CPUID, `target_clones`). Legacy
SSE3/SSSE3/SSE4.1/SSE4.2 and POPCNT count too (not in baseline x86-64); `tzcnt` does not, because
older CPUs run its encoding as `bsf`, and `lzcnt` there runs as `bsr` (a wrong result, not a fault).
The `isa=MARCH` rule enforces this in CI.

### crypto-chain
AES rounds or carry-less multiplies whose state is carried from one iteration to the next in only one
or two registers: CBC encryption, a single-lane CRC/GHASH fold. Each `aesenc` waits for the previous
(~3-4 cycles) although the core could start 1-2 per cycle; llvm-mca shows it (10 rounds ≈ 40
cycles/block). Not reported when blocks are independent (CTR), even if they reuse one register.
- Try: 4-8 blocks in flight (CTR/GCM/XTS, or several CBC messages interleaved), 4 folding lanes for
  CRC/GHASH combined at the end; with VAES/VPCLMULQDQ each ymm holds 2 lanes.

### vector-array
A local array of vectors (`__m256 r[8]`) is stored and loaded through memory in the loop, because
it is indexed with values the compiler cannot resolve at compile time.
- Try: fully unroll the indexing loops (`#pragma GCC unroll 8`, templates), or named variables.

### shuffle-bound
Many of the loop's vector ops are shuffles, permutes or blends; Intel runs most on one port, so they
can limit throughput. Usually an array-of-structs being de-interleaved: use SoA/AoSoA.

### slow-simd-op
`dpps`/`dppd` (4+ uops, ~11-13 cycles), SSE4.2 `pcmpistri`-family string ops, `vpmulld` (2 uops,
~10 cycles on Intel), AVX2 masked stores (`vmaskmovps`, slow on AMD). Usually cheaper sequences exist.

### nt-store / direct-store / nt-order
`vmovntps`/`movnti` and `movdiri`/`movdir64b` bypass the cache and are weakly ordered. `nt-order`: a
plain store follows them with no `sfence`, so another core can see it (a ready flag, a ring tail)
before the data. Fix: `_mm_sfence()` before the publishing store. Direct stores to ordinary memory
are slow when issued back to back; they are meant for device doorbells/portals.

## Variable statuses
`REG` only in registers · `SPILL` register and stack at different times · `STACK` only on the stack
(address taken, too big, or -O0) · `VALUE` no storage: a constant or computed from other registers
· `MEM` behind a pointer · `GONE` no location in the debug info (not necessarily optimised away).
Vector variables (`__m256`, ...) are named by their real register width (`ymm3`, `zmm1`); mask
variables (`__mmask16`) live in `k` registers.
