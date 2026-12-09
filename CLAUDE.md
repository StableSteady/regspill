# regspill: notes for Claude Code

regspill reads an ELF binary's DWARF debug info and disassembly and reports, per function, where
each variable lives (register, stack, gone), spills/reloads, loops, SIMD use, latency hazards,
profile heat and llvm-mca estimates. Outputs: text, Markdown for LLMs, JSON (`regspill/3`), an
interactive HTML page, CI checks, build diffs, and an MCP server.

## Layout

- `regspill.py`: the whole tool, one file. Keep it that way: the user copies this single file to
  a work machine where only `pyelftools` and `capstone` can be installed.
- `regspill_mcp.py`: MCP stdio server, standard library only (imports `regspill.py`).
- `skills/regspill/`: the Claude skill (`SKILL.md` + `reference/issue-kinds.md`);
  `tools/package_skill.sh` builds `dist/regspill.skill` with the tool bundled.
- `tests/test_regspill.py`: end-to-end tests that compile `examples/*.cpp` and check results
  against known asm facts. `docs/json-schema.md` and `docs/LLM.md` document outputs.

## Setup (WSL, Ubuntu)

```
sudo apt install g++ clang llvm lld binutils valgrind python3-pip
pip install --user pyelftools capstone pytest      # add --break-system-packages if pip refuses
python3 -m pytest -q tests/                         # ~1 minute; all must pass
```

Work in a clone inside the WSL filesystem (`git clone /mnt/c/Users/am388/Downloads/regspill-repo/regspill ~/regspill`),
not on `/mnt/c` (slow, and Windows file modes show as changes). `perf` usually does not work under
WSL2; use callgrind for profiles (`--callgrind`).

## The user's situation

- The real targets are proprietary C++ binaries with a lot of SIMD code, built with GCC, debug
  info in separate files via debuglink, at work. Claude cannot run there and must never ask for
  their code or binaries.
- To diagnose a problem there, ask the user to run `python3 regspill.py BINARY --doctor` (or other
  commands) and paste the output. `--doctor` prints no names, paths or source by design; keep it
  that way when changing it (`test_doctor_is_safe_to_share`).
- Reproduce reported problems locally by building `examples/` in the matching setup.
- The user's work build (from their `--doctor` report): GCC 13.4, `-std=c++20 -O3 -march=x86-64-v3
  -mtune=raptorlake`, AES/PCLMUL/VAES/VPCLMULQDQ/MOVDIRI, `-flto -fuse-linker-plugin`, `-gz=zlib`,
  separate debug file, about 3000 functions and 8 MB of code. It was built with `-ggdb1` (no variables:
  only temporaries showed); the fix is `-ggdb` on compile and link lines. No llvm-mca there.

## Debug-info setups covered (keep them working)

Plain `-g` DWARF 4/5, separate `.debug` (build-id, debuglink), zlib/zstd sections, type units, LTO,
PIE/.so, split DWARF (DWARF 5 and GCC's DWARF 4 GNU format; `.dwo` and `.dwp`, multi-unit),
`-g1`/`-gline-tables-only` (warning), `-fno-var-tracking` (warning). Split results must equal plain
`-g` results (`test_split_dwarf_matches_plain`). GNU `dwp` crashes and `llvm-dwp` hangs on GCC 13
DWARF 5 `.dwo` files, so `.dwp` is tested with Clang output.

## How to change things

- Every fix gets a test; check claims against the asm (`--asm`, `llvm-objdump -d -M intel`) and the
  DWARF (`llvm-dwarfdump`) rather than trusting the tool's own output.
- New findings must not fire on ordinary code: run the whole suite and compare JSON before/after on
  `examples/` (counts of findings by kind) to catch false positives.
- Changing output fields: update `docs/json-schema.md`. Changing CLI flags or the workflow: update
  `skills/regspill/SKILL.md` (`test_skill_matches_cli` checks every flag it mentions exists) and
  the README.
- Performance matters: real binaries have 64 KB functions with thousands of inlined variables.
  Profile with cProfile on a large binary before and after.
- SIMD scope: SSE through AVX2 first, plus AES-NI/VAES, PCLMULQDQ/VPCLMULQDQ, MOVDIRI/MOVDIR64B;
  AVX-512 is secondary. CPU-specific claims are gated on `--mcpu`; ISA availability comes from the
  installed compiler's `-march` definition.
- Downloading and building third-party code bases may be blocked by the environment; ask first.
