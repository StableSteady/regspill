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

## Variable statuses
`REG` only in registers · `SPILL` register and stack at different times · `STACK` only on the stack
(address taken, too big, or -O0) · `VALUE` no storage: a constant or computed from other registers
· `MEM` behind a pointer · `GONE` no location in the debug info (not necessarily optimised away).
