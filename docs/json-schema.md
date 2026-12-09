# JSON output (`--json`), schema `regspill/3`

All addresses are strings `"0x…"` (file addresses, as in `objdump`). Offsets `cfa` are integers,
relative to the CFA (the caller's stack pointer before the call; locals are negative).

```
{
  "schema": "regspill/3",
  "binaries": [ Binary ],
  "diff":  Diff,          // with --diff
  "check": {"passed": bool, "violations": [Violation]}   // with --check / --rules
}
```

**Binary**: `path`, `debug_file` (null if in the binary), `build_id`, `arch`, `notes` [str] (lines starting
`WARNING:` mean results are incomplete: no variable info, missing `.dwo` files, ...),
`profile` {`source`, `unit` ("samples" | "instructions executed"), `total`, `in_binary`} or null,
`mcpu`, `functions` [Function], `types` {key: Struct}.

**Function**

| field | meaning |
|---|---|
| `name`, `short_name`, `linkage_name` | demangled, with template args collapsed, mangled |
| `file`, `line`, `address`, `size` | declaration and entry point; size covers all code ranges |
| `compiler` | the CU's `DW_AT_producer` (compiler version and flags) |
| `isa` | x86 extensions beyond SSE2 the function's instructions need, implied ones dropped (`["AVX2", "FMA", "VAES"]`) |
| `heat` | `{total, share (% of the binary's), unit, max, bin_total}` or null |
| `frame` | `{bytes, pages, lines, pushes, leaf, red_zone, canary, layout: [{what, off, size}]}` |
| `code_ranges` | `[{from, to, section, symbol, cold}]`; `cold` marks a GCC `.cold` part |
| `loops` | Loop list |
| `variables` | Variable list (includes compiler temporaries, `kind: "temporary"`) |
| `events` | `[{address, kind: "store" \| "load", variable}]` stack traffic per variable |
| `issues` | Issue list: grouped, ranked; read this first |
| `findings` | every individual finding (one per instruction and kind) |
| `types` | keys into the binary's `types` for structs reached from this function's variables |

**Variable**: `name`, `kind` ("param" | "local" | "temporary"), `inlined_from`, `decl_line`, `size`,
`vector` (SIMD types only, e.g. `"__m256 = 8 x float"`; their registers are named `ymm`/`zmm` by size),
`array` (arrays and `std::array` only: {`count`, `element_bytes`, `element_type`}),
`stack_slot_untouched_in_loops` [loop ids] (located on the stack, but no instruction of these call-free
loops reads or writes the slot: unused there, or worked on in registers the debug info does not name),
`status` ("REG" | "SPILL" | "STACK" | "VALUE" | "MEM" | "GONE"), `breakdown_pct` {kind: %},
`locations` [{`from`, `to`, `kind` ("reg" | "stack" | "value" | "mem"), `where` (e.g. `rbx`,
`[rsp+0x1c]`), `dwarf` (the debug info's own description), `cfa_ranges` [[cfa, size]], `pieces`
(variables split by the compiler, e.g. an array in several registers: [{`kind`, `where`, `bytes`}] in
byte order)}],
`register_copies` [{`from`, `to`, `registers`, `how` ("load" = reloaded, "store" = still in the
register it was stored from), `at`}].

**Loop**: `id`, `header`, `depth`, `parent` (loop id or null), `inner`, `insns`, `bytes`, `line` and
`src` (the user's own line; when the header instruction is inlined library or intrinsic code,
`lib_line` holds that line), `calls` [callee names], `align` (header offset in its 64-byte line),
`lines64`, `simd` (x86, see below), `heat`
(with a profile), `mca` {`cycles_per_iter`, `ipc`, `uops_per_cycle`, `block_rthroughput`,
`instructions`, `cpu`, `bottleneck` [lines], `dropped` [asm llvm-mca could not parse], `note`,
`error`}.

**Loop `simd`**: `summary` (one line), `width` (widest vector math in bits, 0 = none), `packed`
(vector math instructions), `scalar_fp` (scalar FP math), `vector_moves`, `move_width` (when there are
only vector moves), `vregs` / `vregs_max` (distinct vector registers used / available: 16, or 32 with
AVX-512), optional `gather`, `scatter`, `lane_crossing`, `shuffles` (in-lane shuffles/blends),
`horizontal`, `masked`, `vector_stack` and `vector_spill_slots` (spilled vectors and spilled invariants
reloaded in the loop), `vector_array` / `vector_array_var` / `vector_array_size` (a source array of
vectors loaded and stored through memory), `chain` {`reg`, `ops`, `accumulators`} (a serial FP
reduction carried around the loop), `crypto` {`kind` ("aes" | "clmul"), `ops`, `streams` (values carried
from one iteration to the next; 0 = independent blocks)}.

**Issue**: `title`, `kinds` [kind], `sev` ("high" | "medium" | "low" | "info"), `score`, `addrs`,
`count` (instructions merged), `msgs` [str], `vars`, `depth` (loop depth), `src` (file:line of the
instruction), `line_text`, `user_src` / `user_text` (first line in the user's own code when the
instruction is in inlined library code), `inlined_via` [callee, innermost first], `heat`,
`heat_pct` (% of the function), `heat_all_pct` (% of the binary), `hints` [str], `loop` (innermost
loop id), `also_at` [file:line] (the same spill/reload/call problem at other lines of the same loop,
merged into this issue). Ranking with a profile uses at least the loop's average heat per
instruction, because samples skid.

**Finding**: like an issue but for one instruction and one `kind`: `kind`, `sev`, `addr`, `src`,
`line_text`, `depth`, `msg`, `asm`, `score`, optional `var`, `tmp`, `user_src`, `user_text`,
`inlined_via`, `heat`, `heat_pct`, `heat_all_pct`, `loop`.

Kinds: `reload-in-loop`, `spill-in-loop`, `reload`, `spill`, `call-in-loop`, `heavy-call`,
`sf-stall`, `sf-trip`, `div`, `fp-div`, `atomic`, `fence`, `serialize`, `tsc`, `syscall`, `pause`,
`indirect-call`, `indirect-jump`, `call`, `tls`, `stack-protector`, `stack-probe`, `large-frame`,
`jcc-erratum`, `loop-align`, `avx-sse-mix`, `loop-estimate`; SIMD: `scalar-loop`, `fp-chain`,
`pressure-hotspot` (function-wide register pressure: 40+ spills/reloads in loops), `vector-pressure`, `vector-array`, `shuffle-bound`, `crypto-chain`, `slow-simd-op`, `gather`,
`scatter`, `compress-store`, `horizontal`, `vzeroupper`, `sse-legacy`, `avx512-freq`, `isa`,
`nt-store`, `direct-store`, `nt-order`.

**Struct**: `name`, `kind`, `size`, `lines`, `holes`, `tail_padding`, `decl`, `members` [{`name`,
`off`, `size`, `type`, `bits`, `hole_before`, `line`, `crosses_line`}].

**Diff**: `a`, `b`, `functions` [{`name`, `status` ("changed" | "same" | "only_a" | "only_b"), `a`,
`b` (metrics), `added`, `removed` [{`kind`, `var`, `src`, `count`}], `worse`, `better` [metric]}].
Metrics include `vector_width`, `vectorised_loops`, `scalar_fp_loops` and `vector_spills`; a smaller
`vector_width` or fewer `vectorised_loops` counts as worse. `src` is the user's own line when known.

**Violation**: `function`, `binary`, `rule`, `addr`, `src`, `msg`, `var`.
