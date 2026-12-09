# regspill

See where C/C++ variables live in a compiled ELF binary (a register, a stack slot, or nowhere) and
what that costs, instruction by instruction. Built for analysing latency-sensitive code compiled
with GCC or Clang.

It reads the compiler's DWARF debug info (in the binary or in a separate `.debug` file found via
build-id or `.gnu_debuglink`), disassembles each function, and reports:

- **Variable locations** per instruction, with stack slots shown as the operand the asm uses
  (`[rsp + 0x1c]`) and normalised to offsets from the CFA, so every access to a slot is found
  whether it goes through `rsp`, `rbp` or a `lea`'d pointer.
- **Spills and reloads** (`↓ x` / `↑ x`), **register copies** made after reloads (the debug info
  keeps naming the stack slot; regspill follows the register through the control flow), and
  **compiler temporaries** spilled with no source variable.
- **Loops** from the control-flow graph, and stores/reloads/calls inside them.
- **Profile heat** from `perf` or `callgrind`, per instruction, loop and function.
- **llvm-mca** cycles-per-iteration estimates for inner loops.
- **Latency hazards**: division, atomics, fences, indirect / PLT / heavy calls (allocation, I/O,
  locks, TLS helpers, `memcpy`), store-forwarding stalls and round trips, Intel JCC-erratum
  branches, stack probes, stack protector, large frames.
- **SIMD** (x86, SSE through AVX2, plus AES-NI/VAES, PCLMULQDQ/VPCLMULQDQ, MOVDIRI/MOVDIR64B, and
  AVX-512): per loop, the vector width actually used, vector vs scalar FP math, vector registers in
  use, shuffles (lane-crossing and in-lane), gathers/scatters, masked ops, AES/CLMUL work and how many
  independent streams carry it. Findings for loops that were not vectorised, serial FP reductions,
  AES/CLMUL chains (CBC-style), vector register pressure and vectors spilled around calls, arrays
  of vectors left in memory, shuffle-bound loops (AoS layouts), slow ops (`dpps`, `pcmpistri`,
  `vpmulld`, AVX2 masked stores on AMD), gathers/scatters/compress-stores where they are slow,
  non-temporal and MOVDIRI/MOVDIR64B stores and a missing `sfence` before publishing them, missing
  `vzeroupper`, legacy SSE mixed with AVX, AVX-512 clock effects on Skylake-SP. Each function lists
  the extensions it uses (SSSE3 ... AVX2, FMA, VAES, MOVDIRI, BMI2, ...), and instructions the target CPU
  (`--mcpu`, features taken from the installed clang/gcc) does not have are flagged. `__m256`
  variables are shown in `ymm` registers, and signatures say `__m128i` rather than
  `long long __vector(2)`.
- **Stack frame layout** and **struct layouts** (holes, padding, cache lines), cold split parts.
- **Diff** of two builds per function and source line, and **CI rules** checked from source
  comments.

Outputs: an interactive HTML page, text, Markdown written for LLMs, JSON, and an MCP server for
agents (see [docs/LLM.md](docs/LLM.md)).

## Install

```
pip install -r requirements.txt        # pyelftools, capstone
```

Optional: `llvm-mca` (LLVM) for loop estimates, `perf` or `valgrind` for heat, `c++filt` for
demangling, `objcopy` for zstd-compressed debug sections.

## Use

```
g++ -O3 -g app.cpp -o app                              # or keep debug info in a separate file
./regspill.py app -f hotPath --html view.html --open   # interactive view
./regspill.py app --perf perf.data --md report.md      # ranked findings for an LLM / a human
./regspill.py app --json report.json                   # everything, machine readable
./regspill.py app --check --rules examples/rules.txt   # CI gate (exit 1 on violations)
./regspill.py app --check --write-baseline base.json   # record today's violations...
./regspill.py app --check --baseline base.json         # ...then fail only on new ones
./regspill.py app_old app_new --diff                   # what changed between two builds
./regspill.py app --list --perf perf.data              # functions, hottest first
./regspill.py --help                                   # all options
claude mcp add regspill -- python3 $PWD/regspill_mcp.py   # let an agent query it (docs/LLM.md)
```

In the page the timeline starts empty. The **Variables** tab lists every variable; **+** adds one
(× on a lane removes it), or filter and **add all shown**. Filters: where it lives (GPR, SIMD, mask,
stack, spilled/reloaded, computed, memory, optimized out), what it is (parameters, locals, inlined,
SIMD types, arrays and their elements, compiler temporaries) and a search (`acc mask` = any of the
words, `@foo` = inlined from `foo`, `:42` = declared on line 42; `/` focuses it). Arrays such as
`__m256i acc[4]` or `std::array<__m256, N>` also get one row per element (`acc[0]`...), each in its own
register or stack slot. Variables stay on the timeline when you switch function; `--var NAME` puts
them there from the command line. The **find function** box narrows the function list.

GCC sometimes describes an array as living in its stack slot for the whole function while a loop
really works on register copies of its elements. When no instruction of a loop touches the slot,
regspill says "stack slot untouched in loop L0" and hatches the stack bar inside that loop.

Code in a lambda run by `std::thread`, `std::function` or a library algorithm is compiled into a
library function; it is listed as `lambda in main at app.cpp:21 [run by ...]`. `-f NAME` also matches
functions that contain an inlined copy of `NAME`.

Binaries built elsewhere: `--substitute-path /build/src=/home/me/src` or `--source-dir DIR` so
source lines and `// regspill:` rules are found.

Profiles: `perf record -e cycles:pp -g ./app` then `--perf perf.data`, or
`valgrind --tool=callgrind --dump-instr=yes --demangle=no ./app` then `--callgrind callgrind.out.N`.

## Skill for Claude

`skills/regspill/` is a skill that teaches Claude the analysis workflow: getting the right binary,
CPU and profile, the analysis loop (orient, find issues, verify in the asm, explain in source terms,
change and measure with `--diff`, lock in with rules), how to judge results, and what to report.
It uses the MCP tools when they are available and the CLI otherwise.

```
ln -s "$PWD/skills/regspill" ~/.claude/skills/regspill     # Claude Code, all projects
# or: mkdir -p .claude/skills && ln -s "$PWD/skills/regspill" .claude/skills/regspill   (one project)
./tools/package_skill.sh                                   # dist/regspill.skill, tool bundled inside
```

## SIMD code

Pass the CPU you deploy on (`--mcpu skylake-avx512`, `icelake-server`, `znver4`, ...): whether a
gather or a compress-store is slow, whether 512-bit code lowers clocks, and whether an instruction
exists at all depend on it. Loop lines read like
`256-bit SIMD (18 vector ops), 8 vector spill/reload, 16/16 vector regs` or
`scalar FP (8 ops), not vectorised`. CI rules for vector code:

```
// regspill: vectorized, min-vector-width=256, no-vector-spills, no-fp-chains, no-avx-sse-mix
// regspill: max-vector-width=256        (no zmm, e.g. to avoid AVX-512 clock effects)
// regspill: isa=x86-64-v3               (nothing beyond what -march=x86-64-v3 has: no VAES/MOVDIRI/...)
// regspill: no-crypto-chains, no-nt-order
```

`--diff` reports lost vectorisation (`vector_width 256→0`, `new: scalar-loop`) between builds.

## Examples

`examples/sample.cpp` has one function per storage outcome (registers, address taken, register
pressure, struct by value, reload before a loop). `examples/workload.cpp` is a bigger mix (SHA-256,
Dijkstra, sort, an LZ77 compressor, a 4-lane hash) annotated with `// regspill:` rules.
`examples/simd.cpp` covers SIMD: AVX2 and AVX-512 intrinsics, a register-starved micro-kernel,
vectors live across a call, auto-vectorised and strict-FP loops, gathers, compress-store, lane
crossing and legacy SSE (`g++ -O3 -g -march=x86-64-v3`). `examples/simd_heavy.cpp` has realistic
kernels: a simdjson-style byte classifier, base64, an in-register bitonic sort, softmax with a
polynomial exp, AoS vs SoA n-body, an FIR filter, `std::experimental::simd`, AES-CBC (AES-NI) vs
AES-CTR (VAES), CRC-style folding with PCLMULQDQ vs VPCLMULQDQ, MOVDIRI doorbells, MOVDIR64B
descriptors and streaming stores (build line at the top of the file).

## Debug info it can read

- `-g` (DWARF 4 or 5) from GCC or Clang, in the binary or in a separate file found by build-id,
  `.gnu_debuglink`, `--debug-file` or `--debug-dir`; zlib/zstd-compressed sections; type units; LTO;
  shared libraries and PIEs.
- Split DWARF (`-gsplit-dwarf`, DWARF 5 and GCC's older DWARF 4 GNU format): `.dwo` files are found
  in the compile directory recorded in the binary or next to the binary/debug file, or pass
  `--dwo-dir DIR`; a `.dwp` package is used when it sits next to the binary as `BINARY.dwp`, or pass
  `--dwp FILE`. Results are the same as with plain `-g`.
- `-g1` / `-ggdb1` / `-gline-tables-only` have no variable information: only compiler temporaries can be
  shown, and regspill says so in a WARNING. Rebuild with `-g`: it does not change the generated
  code, and the debug info can stay out of the shipped binary (`objcopy --only-keep-debug`, or
  split DWARF).

Smallest debug info that still shows variables (GCC 13, LTO; measured on `examples/`, code
byte-identical in every case):

| flags | debug size | variables |
|---|---|---|
| `-ggdb1` | 23% | none |
| `-ggdb` | 100% | all |
| `-ggdb -gno-variable-location-views -gno-column-info` | 88% | all regspill uses |
| same, `-gz=zlib` | 29% | same |
| `-ggdb` on chosen files only (link line must have `-ggdb` too with `-flto`) | about half | about 90% for those files |

With `-flto`, the link line's `-g` level decides: `-ggdb` on a file is lost if the link has `-ggdb1`.
Debug info never changes the code, so a separate analysis build with `-ggdb` and otherwise identical
flags analyses exactly the shipped code (compare `objcopy -O binary -j .text` output to confirm).

If results look incomplete, run `./regspill.py BINARY --doctor`. It reports the debug-info format,
split-DWARF state, `-g` level, how many variables have locations, and a sample analysis of the
largest functions, without any function/variable names, paths or source, so it can be shared.

## Tests

```
python3 -m pytest -q tests/      # compiles examples/ with g++, checks results against known asm facts
```

## Limits

Very large functions (thousands of rows, hundreds of inlined variables) are shown in the HTML
view with the 48 most relevant variable lanes (pinned and searched-for ones always included) and 4000
rows per page (buttons show all / page on);
Markdown lists the 40 most relevant variables, 25 loops and 40 functions (`-v` for everything).
Only x86-64 is tested; AArch64/ARM/RISC-V paths exist but are unverified (SIMD analysis is x86
only). Rules naming unknown checks fail rather than pass silently. Arrays walked by an
advancing pointer are not attributed to the array. Locations are the compiler's own account in the debug info;
Clang sometimes ends a location where it briefly spills. llvm-mca assumes L1 hits and perfect
branch prediction.
