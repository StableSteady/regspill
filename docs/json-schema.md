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

**Binary**: `path`, `debug_file` (null if in the binary), `build_id`, `arch`, `notes` [str],
`profile` {`source`, `unit` ("samples" | "instructions executed"), `total`, `in_binary`} or null,
`mcpu`, `functions` [Function], `types` {key: Struct}.

**Function**

| field | meaning |
|---|---|
| `name`, `short_name`, `linkage_name` | demangled, with template args collapsed, mangled |
| `file`, `line`, `address`, `size` | declaration and entry point; size covers all code ranges |
| `compiler` | the CU's `DW_AT_producer` (compiler version and flags) |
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
`status` ("REG" | "SPILL" | "STACK" | "VALUE" | "MEM" | "GONE"), `breakdown_pct` {kind: %},
`locations` [{`from`, `to`, `kind` ("reg" | "stack" | "value" | "mem"), `where` (e.g. `rbx`,
`[rsp+0x1c]`), `dwarf` (the debug info's own description), `cfa_ranges` [[cfa, size]]}],
`register_copies` [{`from`, `to`, `registers`, `how` ("load" = reloaded, "store" = still in the
register it was stored from), `at`}].

**Loop**: `id`, `header`, `depth`, `parent` (loop id or null), `inner`, `insns`, `bytes`, `line`,
`src`, `calls` [callee names], `align` (header offset in its 64-byte line), `lines64`, `heat`
(with a profile), `mca` {`cycles_per_iter`, `ipc`, `uops_per_cycle`, `block_rthroughput`,
`instructions`, `cpu`, `bottleneck` [lines], `dropped` [asm llvm-mca could not parse], `note`,
`error`}.

**Issue**: `title`, `kinds` [kind], `sev` ("high" | "medium" | "low" | "info"), `score`, `addrs`,
`count` (instructions merged), `msgs` [str], `vars`, `depth` (loop depth), `src` (file:line of the
instruction), `line_text`, `user_src` / `user_text` (first line in the user's own code when the
instruction is in inlined library code), `inlined_via` [callee, innermost first], `heat`,
`heat_pct` (% of the function), `heat_all_pct` (% of the binary), `hints` [str].

**Finding**: like an issue but for one instruction and one `kind`: `kind`, `sev`, `addr`, `src`,
`line_text`, `depth`, `msg`, `asm`, `score`, optional `var`, `tmp`, `user_src`, `user_text`,
`inlined_via`, `heat`, `heat_pct`, `heat_all_pct`, `loop`.

Kinds: `reload-in-loop`, `spill-in-loop`, `reload`, `spill`, `call-in-loop`, `heavy-call`,
`sf-stall`, `sf-trip`, `div`, `fp-div`, `atomic`, `fence`, `serialize`, `tsc`, `syscall`, `pause`,
`indirect-call`, `indirect-jump`, `call`, `tls`, `stack-protector`, `stack-probe`, `large-frame`,
`jcc-erratum`, `loop-align`, `avx-sse-mix`, `loop-estimate`.

**Struct**: `name`, `kind`, `size`, `lines`, `holes`, `tail_padding`, `decl`, `members` [{`name`,
`off`, `size`, `type`, `bits`, `hole_before`, `line`, `crosses_line`}].

**Diff**: `a`, `b`, `functions` [{`name`, `status` ("changed" | "same" | "only_a" | "only_b"), `a`,
`b` (metrics), `added`, `removed` [{`kind`, `var`, `src`, `count`}], `worse`, `better` [metric]}].

**Violation**: `function`, `binary`, `rule`, `addr`, `src`, `msg`, `var`.
