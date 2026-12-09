---
name: regspill
description: Analyse compiled C/C++ ELF binaries for register spills, stack reloads, and latency hazards in hot loops, using regspill, perf and llvm-mca. Use when someone asks whether variables stay in registers, why a hot loop is slow at the asm level, or to compare two builds, or to set up CI rules on code generation.
---

# regspill: register allocation and latency analysis of compiled C/C++

regspill reads a binary's DWARF debug info and disassembly and reports, per function: where every
variable lives at each instruction (register, stack slot, nowhere), stores/reloads and compiler
temporaries, loops, profile heat, llvm-mca cycle estimates, latency hazards, frame and struct
layouts, with each issue tied to the user's own source line. Use it to answer "is this variable
in a register?", "why is this hot loop slow?", "what changed between these two builds?".

Not for: source-level profiling questions with no binary to look at; Windows/macOS binaries (ELF
only); architectures other than x86-64 (AArch64/ARM/RISC-V are untested: say so if you use them).

## 1. Find the tool

Use the first that exists:
1. `<this skill's directory>/scripts/regspill.py` (packaged skill)
2. `<this skill's directory>/../../regspill.py` (skill inside a regspill checkout; resolve the
   skill directory with `realpath` first, since it is often a symlink)
3. `regspill.py` on `PATH`

If the regspill MCP tools (`open_binary`, `issues`, `function_report`, `asm`, `variable`, `loops`,
`where_is`, ...) are available, prefer them for exploration: they cache the analysis and return
small answers. Use the CLI for reports, `--check`, and anything to save to a file.

Dependencies: `pip install pyelftools capstone` (add `--break-system-packages` if pip refuses).
Optional: `llvm-mca` (LLVM) for loop estimates, `perf` or `valgrind` for heat, `objcopy`.
Check once with `python3 <regspill.py> --help >/dev/null`.

## 2. Get the inputs right

- **The binary** must be the one that is (or will be) deployed, built with the same `-O` and
  `-march` flags plus `-g`. Debug info may be in a separate file: regspill finds it via build-id or
  `.gnu_debuglink`, next to the binary, in `.debug/`, or `/usr/lib/debug`; otherwise pass
  `--debug-file` or `--debug-dir`. Do not rebuild with different flags just to analyse: that
  analyses different code.
- **The target CPU** decides llvm-mca estimates and whether JCC-erratum branches matter. Use what
  the user deploys on (`--mcpu skylake`, `icelake-server`, `sapphirerapids`, `znver4`, ...). If
  unknown, ask once; until then the default is the analysing machine (`native`).
- **A profile** makes ranking meaningful. Record a representative run:
  `perf record -e cycles:pp -F 10000 -o perf.data -- ./app <args>` (use `cycles:p` on AMD; fall
  back to the default event if precise events are unavailable). Pass `--perf perf.data`. Without
  perf permissions (`perf_event_paranoid`) use
  `valgrind --tool=callgrind --dump-instr=yes --demangle=no ./app` and `--callgrind <file>`
  (instruction counts, not time). If the profiled binary had another name, add `--profile-name`.
  Without any profile, say that rankings are by severity and loop depth only.
- **Sources** built elsewhere: `--substitute-path /build/root=/local/root` or `--source-dir DIR`,
  so issues show source text.

## 3. The analysis loop

1. **Orient.** `regspill.py app --list [--perf perf.data]` (hottest first), or MCP `open_binary`.
   Note the compiler flags it reports (`--md` prints them) and whether a profile matched.
2. **Find the issues.** Whole binary:
   `regspill.py app --perf perf.data --mcpu CPU --md - --max-findings 15 --max-functions 4`
   (MCP: `issues`). For one function: `-f <name substring>` (MCP: `function_report`).
   Read the ranked **issues** first; each has instruction addresses, the library line, the user's
   own line (`your code: ...`), annotated asm, and things to try.
3. **Verify before claiming.** For each issue you will report, look at the asm yourself:
   `regspill.py app -f NAME --asm` or MCP `asm(around=0x...)`, and for a variable,
   MCP `variable` or `-f NAME -v --var x`. Confirm the store/reload really is in the hot loop
   (loop depth, heat) and that the explanation matches the instructions. Read
   [reference/issue-kinds.md](reference/issue-kinds.md) for what each kind means and how to check it.
4. **Explain in source terms.** Lead with the user's line (`user_src`), what the compiler did, why
   it costs (cycles, loop, heat), and the evidence (a few asm lines). Keep library internals short.
5. **Change and measure.** If asked to fix: edit the source, rebuild with the same flags, then
   `regspill.py old new --diff -f NAME` to confirm the spill/reload/stall is gone and nothing new
   appeared, re-run llvm-mca on the loop, and re-profile or run the user's benchmark. Report
   measured results; never claim a speedup from regspill output alone.
6. **Lock it in (optional).** Add `// regspill: no-spills-in-loops, max-frame=256` (see
   `--rules-help`) above the function, or a `--rules` file; in CI use
   `--check --baseline base.json` so only new violations fail.

The interactive view is often the fastest way for a human to see it:
`regspill.py app -f NAME --perf perf.data --html view.html` (they can press "Copy for LLM" and
paste back a function summary).

## 4. Judgement

- **Heat decides priority.** An issue in code with no samples rarely matters, however severe its
  label. Say when a function's share of samples is small.
- **Spills outside loops are usually fine** (prologue saves, values parked across a single call).
  In loops they matter, more so when hot.
- **"GONE" is not "in a register".** It means the debug info gives no location; Clang often does
  this for short spills. Check the asm before saying a variable was optimised away.
- **`tmpN` are compiler temporaries**: stack slots with no source variable (often values kept
  across a call). Explain them by the call or the line they surround.
- **"reloaded into REG"**: after a reload the value lives in REG too; the debug info still names
  the stack slot as home. The reload is the cost, not the slot.
- **llvm-mca** is steady state, L1 hits, perfect prediction, callees excluded: use it to compare
  versions of a loop, not as a wall-clock prediction.
- **JCC-erratum** findings only matter on Skylake-derived Intel cores (they are info-only for
  other targets).
- Arrays walked by an advancing pointer are not attributed to the array; do not read their
  absence as "no memory traffic".
- Do not recommend flags or attributes that change semantics (`-ffast-math`,
  `-fno-stack-protector`) without saying what they give up.

### SIMD code (x86)

- Each loop line says what the compiler really emitted: `256-bit SIMD (18 vector ops), 8 vector
  spill/reload, 16/16 vector regs`, `scalar FP (8 ops), not vectorised`, or `vector moves only`
  (copies, not math). Compare that with what the user intended (intrinsics width, `-march`).
- Always pass `--mcpu` for vector code: gather/scatter cost, compress-store (very slow on Zen 4),
  AVX-512 clock effects (Skylake-SP family only) and whether the CPU has the ISA at all depend on it.
  Each function lists the extensions it uses (`ISA: AVX2, FMA, VAES`); an `isa` finding means the
  target's `-march` (as the installed clang/gcc defines it) lacks one: SIGILL unless the code sits
  behind runtime dispatch. Note compilers' `-march=haswell` has no AES although many Haswells do.
- Typical SIMD findings and their first fixes: `vector-pressure` (more live vectors than 16 ymm /
  32 zmm, or vectors kept across a call: SysV has no callee-saved vector registers) → fewer
  accumulators/unrolling, broadcast constants from memory, inline or hoist the call; `fp-chain`
  (one accumulator, latency-bound) → several accumulators; `scalar-loop` → ask the compiler why
  (`-fopt-info-vec-missed`), usually FP reassociation, aliasing (`__restrict`) or a call; `gather` →
  SoA layout or load+permute; `shuffle-bound` → usually an AoS layout being de-interleaved;
  `vector-array` → an array of vectors indexed at run time stays in memory: fully unroll;
  `crypto-chain` → AES/CLMUL state carried in 1-2 registers (CBC, single-lane CRC fold): interleave
  4-8 independent blocks/lanes; `nt-order` → `_mm_sfence()` before publishing non-temporal or
  MOVDIRI/MOVDIR64B stores. Details: [reference/issue-kinds.md](reference/issue-kinds.md).
- Loop lines also say `40 AES rounds on independent blocks` vs `10 AES rounds on 1 carried stream`:
  only carried state is serial. Register reuse alone (Clang running 4 CTR blocks through one ymm)
  is not; out-of-order execution overlaps the blocks.
- llvm-mca treats non-temporal and direct stores as ordinary stores and ignores gather microcode
  mitigations: measure those loops instead (back-to-back MOVDIRI can cost hundreds of cycles each).
- Not visible in the binary, so say so and suggest measuring when it may matter: denormals (FP
  assists: `perf list | grep -i assist`, fix with FTZ/DAZ in MXCSR if precision allows), cache-line
  splits of unaligned vector loads, 4K aliasing, memory bandwidth limits. llvm-mca assumes L1 hits:
  a "fast" vector loop can still be bandwidth-bound.
- To confirm vectorisation is kept across changes: `--diff` (shows `vector_width 256→0`,
  `new: scalar-loop`) and rules like `// regspill: vectorized, min-vector-width=256, no-vector-spills`.

## 5. What to give the user

Start with the answer: the top two or three issues that matter, each as: their source line, what
the compiler does there (one sentence), why it costs (loop, heat, cycles), the evidence (2-6 asm
lines), and a concrete change to try. Then lesser items briefly, and what you could not determine
(no profile, unknown CPU, unattributed array traffic). Offer the HTML view or the Markdown report
as a file when they want the full picture. Ask before editing their code unless they asked you to.

## 6. Troubleshooting

Results look incomplete (only compiler temporaries, no variables, no functions)? Read the
`WARNING:` lines first, then run `regspill.py BINARY --doctor` (MCP: `doctor`); its output has no
names, paths or source, so a user can paste it from a machine you cannot see.

| symptom | fix |
|---|---|
| WARNING: no variable information | built with `-g1`/`-ggdb1`/`-gline-tables-only`: rebuild with `-g`/`-ggdb` (same code; with `-flto` on the link line too); until then only temporaries show |
| WARNING: split DWARF ... no .dwo found | `--dwo-dir DIR` where the `.dwo` files are, or `--dwp FILE` (MCP: `dwo_dirs`, `dwp`) |
| "no DWARF debug info found" | find the `.debug` file: `--debug-file`, `--debug-dir`, or rebuild with `-g` (same flags) |
| "CRC does not match the debuglink" | the `.debug` file is from another build; get the matching one |
| profile: "no samples matched" | `--profile-name <name in profile>`, or the profile is of another build |
| perf: permission denied | `perf_event_paranoid`; ask the user, or use callgrind |
| function name ambiguous / not found | `--list -f <part>`; use the clone suffix or the address |
| no source text in issues | `--substitute-path` / `--source-dir` |
| zstd debug sections | needs `objcopy` (binutils 2.40+) on PATH |
| llvm-mca missing | install LLVM or `--mca-bin`; continue without estimates and say so |
