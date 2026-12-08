# Using regspill with LLMs and agents

There are three ways to give a model regspill's results, from simplest to most capable.

## 1. Paste a report

```
./regspill.py app --perf perf.data --md report.md            # whole binary, ranked issues first
./regspill.py app -f hotPath --md -                          # one function, on stdout
```

The report starts with the compiler and its flags, the profile, and a short legend, then the
ranked **issues**. Each issue gives the instruction(s), the library line and the user's own line
(through inlined `std::` code), a few lines of annotated asm, and things to try. Size controls:
`--max-findings`, `--max-functions`, `--context`. In the HTML page, **Copy for LLM** copies a
self-contained Markdown summary of the function on screen.

## 2. JSON for tools and scripts

`--json out.json` writes the full model; see [json-schema.md](json-schema.md). Use the `issues`
list (grouped and ranked) rather than raw `findings` unless you need every instruction.

## 3. MCP server for agents

`regspill_mcp.py` speaks the Model Context Protocol over stdio with no extra dependencies. An agent
can open a binary once, then ask narrow questions, which keeps its context small on big binaries.

```
claude mcp add regspill -- python3 /path/to/regspill/regspill_mcp.py          # Claude Code
```

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"regspill": {"command": "python3", "args": ["/path/to/regspill/regspill_mcp.py"]}}}
```

Tools:

| tool | what it returns |
|---|---|
| `open_binary` | set options (profile, `mcpu`, debug dirs, source path maps); compiler flags, hottest functions |
| `list_functions` | functions with address, size, profile share; filter, sort, paging |
| `function_report` | frame, loops with llvm-mca estimates, where each variable lives, ranked issues |
| `issues` | ranked issues for one function or across the hottest N functions |
| `asm` | annotated disassembly window (around / start–end) |
| `variable` | one variable's locations, register copies, every store and reload |
| `loops` | loops with nesting, alignment, heat, calls, llvm-mca bottlenecks |
| `frame` | stack frame layout by CFA offset |
| `struct_layout` | members, holes, padding, cache lines of a type |
| `where_is` | what is at an address from a perf report: function, line, inline chain, variables there |
| `diff` | two builds compared per function and source line |
| `check` | `// regspill:` rules from the source plus extra rules text |

Functions are named by a substring of the demangled name, or by an address (`0x...`). Results are
cached per binary until the file or its options change.

A prompt that works well: *"Open ./app with perf.data and mcpu icelake-server. Find the top issues in
the hottest functions, explain each in terms of my source, and propose code changes. Check your
proposals against the asm with `asm` and `variable`."*

## What the model should know

- Locations come from the compiler's debug info. Register copies after reloads are found from the
  asm (the debug info keeps naming the stack slot).
- `tmpN` variables are compiler temporaries: stack slots with no source variable.
- With a profile, ranking follows each instruction's share of all samples; without one, severity
  and loop depth.
- llvm-mca estimates are for steady-state inner loops with L1 hits and perfect branch prediction,
  and exclude callees.
