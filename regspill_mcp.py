#!/usr/bin/env python3
"""
regspill MCP server: lets an LLM agent explore a binary step by step (list functions, read a
function's issues, look at an asm window, follow one variable, check loops with llvm-mca, ask
what is at an address from a perf report) instead of reading one large report.

Speaks the Model Context Protocol over stdio (newline-delimited JSON-RPC), no dependencies
beyond regspill's own (pyelftools, capstone).

    Claude Code:     claude mcp add regspill -- python3 /path/to/regspill_mcp.py
    Claude Desktop:  "mcpServers": {"regspill": {"command": "python3", "args": ["/path/to/regspill_mcp.py"]}}
"""
import contextlib
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regspill as R  # noqa: E402

SERVER_VERSION = '0.3.0'
PROTOCOLS = ('2025-06-18', '2025-03-26', '2024-11-05')
MAX_CHARS = 40000

INSTRUCTIONS = """regspill analyses compiled C/C++ ELF binaries that have DWARF debug info (in the binary or a
separate .debug file). Typical flow:
1. open_binary(path, perf=..., mcpu=...) once to set options (profile, target CPU, debug dirs); it returns
   the compiler flags and the hottest functions.
2. issues(binary) for the ranked problems across the hottest functions, or list_functions to pick one.
3. function_report(binary, function) for one function: frame, loops with cycle estimates, where each
   variable lives, ranked issues with asm and the user's own source line.
4. Drill in with asm(binary, function, around=address), variable(...), loops(...), frame(...),
   where_is(binary, address) for an address from a perf report, struct_layout(binary, name).
5. diff(old, new) to compare two builds; check(binary, rules) for CI-style rules.
If results look incomplete (only compiler temporaries, no variables, no functions), read the notes from
open_binary and run doctor(binary): -g1/-gline-tables-only builds have no variable info; split DWARF needs the
.dwo files or a .dwp (dwo_dirs / dwp options).
SIMD (x86, SSE..AVX2, AES-NI/VAES, PCLMULQDQ/VPCLMULQDQ, MOVDIRI/MOVDIR64B, AVX-512): function_report lists the
extensions each function uses; loops() shows vector width, vectorised or not, shuffles, AES/CLMUL streams. Issues
include vector register pressure, arrays of vectors left in memory, serial FP reductions and AES/CLMUL chains,
shuffle-bound loops, slow ops, gathers/scatters, missing sfence after non-temporal/direct stores, vzeroupper and
SSE/AVX mixing. Pass mcpu so CPU-specific ones (ISA availability, gathers, compress-store, AVX-512 clocks) are
judged for the right core.
Functions can be named by a substring of their demangled name or by an address (0x...)."""


def _schema(props, required=()):
    return {'type': 'object', 'properties': props, 'required': list(required)}


S_BIN = {'type': 'string', 'description': 'path to the ELF binary'}
S_FN = {'type': 'string', 'description': 'function: substring of its demangled name, or an address 0x...'}

TOOLS = [
    {'name': 'open_binary',
     'description': 'Open a binary and set analysis options for it (all optional). Returns compiler flags, debug '
                    'info source, profile summary and the hottest/largest functions. Call again to change options.',
     'inputSchema': _schema({
         'binary': S_BIN,
         'debug_file': {'type': 'string', 'description': 'separate debug file (default: build-id/debuglink lookup)'},
         'debug_dirs': {'type': 'array', 'items': {'type': 'string'}, 'description': 'extra debug-file directories'},
         'dwo_dirs': {'type': 'array', 'items': {'type': 'string'},
                      'description': 'split DWARF: directories with the .dwo files, if not in the recorded compile dir'},
         'dwp': {'type': 'string', 'description': 'split DWARF package (default: BINARY.dwp next to the binary)'},
         'perf': {'type': 'string', 'description': 'perf.data recorded from this binary'},
         'perf_script': {'type': 'string', 'description': 'text from perf script --no-demangle -F ip,sym,symoff,dso'},
         'callgrind': {'type': 'string', 'description': 'callgrind.out from --dump-instr=yes --demangle=no'},
         'profile_name': {'type': 'string', 'description': 'binary name inside the profile, if different'},
         'mcpu': {'type': 'string', 'description': 'CPU for llvm-mca, e.g. skylake, icelake-server, znver4'},
         'mca': {'type': 'boolean', 'description': 'run llvm-mca for loops (default true)'},
         'substitute_paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'OLD=NEW source path maps'},
         'source_dirs': {'type': 'array', 'items': {'type': 'string'}, 'description': 'dirs to find sources in'},
         'include_system': {'type': 'boolean', 'description': 'include system-header functions and std types'},
     }, ['binary'])},
    {'name': 'doctor',
     'description': 'Diagnose why results look incomplete (e.g. only compiler temporaries, no variables): debug-info '
                    'format, split DWARF, -g level, variable coverage, and a sample analysis. Output contains no '
                    'function/variable names, paths or source, so it can be shared.',
     'inputSchema': _schema({'binary': S_BIN}, ['binary'])},
    {'name': 'list_functions',
     'description': 'List functions with code (demangled), address, size and profile share.',
     'inputSchema': _schema({
         'binary': S_BIN,
         'filter': {'type': 'string', 'description': 'substring of the name'},
         'sort': {'type': 'string', 'enum': ['heat', 'address', 'size', 'name'], 'description': 'default heat if a profile is set, else address'},
         'limit': {'type': 'integer', 'description': 'default 40'},
         'offset': {'type': 'integer'},
     }, ['binary'])},
    {'name': 'function_report',
     'description': 'Everything about one function: frame, cold parts, loops (llvm-mca cycles/iteration), where each '
                    'variable lives (registers, stack slots, reloads into registers), and ranked issues with asm '
                    'context, the user\'s own source line through inlined library code, and things to try.',
     'inputSchema': _schema({
         'binary': S_BIN, 'function': S_FN,
         'max_issues': {'type': 'integer', 'description': 'default 10'},
         'include_asm': {'type': 'boolean', 'description': 'append the full annotated disassembly (can be long)'},
     }, ['binary', 'function'])},
    {'name': 'issues',
     'description': 'Ranked issues (spills/reloads in loops, calls in loops, store-forwarding stalls, heavy calls, '
                    'division, atomics, JCC-erratum branches, ...) for one function or across the hottest functions.',
     'inputSchema': _schema({
         'binary': S_BIN, 'function': S_FN,
         'min_severity': {'type': 'string', 'enum': ['high', 'medium', 'low', 'info'], 'description': 'default medium'},
         'limit': {'type': 'integer', 'description': 'default 12'},
         'functions_scope': {'type': 'integer', 'description': 'without `function`: analyse this many hottest (or all '
                                                               'if no profile, up to this many) functions; default 25'},
     }, ['binary'])},
    {'name': 'asm',
     'description': 'Annotated disassembly window: source lines, variable location changes, stores/reloads, loop '
                    'depth, call targets, hazards and heat per instruction.',
     'inputSchema': _schema({
         'binary': S_BIN, 'function': S_FN,
         'around': {'type': 'string', 'description': 'address to centre on (0x...)'},
         'start': {'type': 'string', 'description': 'first address (0x...)'},
         'end': {'type': 'string', 'description': 'last address (0x...)'},
         'lines': {'type': 'integer', 'description': 'max instructions, default 60'},
     }, ['binary', 'function'])},
    {'name': 'variable',
     'description': 'Where one variable lives over the function: location ranges (register / stack slot / computed '
                    '/ gone), register copies after reloads, and every store and reload with source line and loop depth.',
     'inputSchema': _schema({'binary': S_BIN, 'function': S_FN,
                             'name': {'type': 'string', 'description': 'variable name (or tmpN for a compiler temporary)'}},
                            ['binary', 'function', 'name'])},
    {'name': 'loops',
     'description': 'Loops of a function: header, source line, nesting, size, alignment, heat, calls inside, SIMD '
                    'profile (vector width, scalar FP math, gathers, lane-crossing shuffles, vector registers used, '
                    'vector spills, serial FP chains), and llvm-mca cycles/iteration, IPC and bottleneck analysis.',
     'inputSchema': _schema({'binary': S_BIN, 'function': S_FN}, ['binary', 'function'])},
    {'name': 'frame',
     'description': 'Stack frame layout: size, pages, saved registers, canary, variables and compiler temporaries by '
                    'offset from the CFA, with 64-byte line boundaries.',
     'inputSchema': _schema({'binary': S_BIN, 'function': S_FN}, ['binary', 'function'])},
    {'name': 'struct_layout',
     'description': 'Layout of a struct/class/union by name: member offsets and sizes, holes, tail padding, cache lines.',
     'inputSchema': _schema({'binary': S_BIN, 'name': {'type': 'string', 'description': 'type name, qualified or not'}},
                            ['binary', 'name'])},
    {'name': 'where_is',
     'description': 'What is at an address (e.g. from a perf report): function, source line, inlined call chain back '
                    'to user code, the instruction, loop depth, heat, and every variable\'s location there.',
     'inputSchema': _schema({'binary': S_BIN, 'address': {'type': 'string', 'description': '0x... file address'}},
                            ['binary', 'address'])},
    {'name': 'diff',
     'description': 'Compare two builds (e.g. before/after a change or -O2 vs -O3): per-function metrics and issues '
                    'that appeared or disappeared, by source line.',
     'inputSchema': _schema({'old': S_BIN, 'new': S_BIN, 'function': S_FN}, ['old', 'new'])},
    {'name': 'check',
     'description': 'Run CI rules: // regspill: comments in the source, plus optional extra rules text in the '
                    '--rules file format ("pattern: rule, rule" per line). Lists violations.',
     'inputSchema': _schema({'binary': S_BIN,
                             'rules': {'type': 'string', 'description': 'extra rules, e.g. "hot*: no-spills-in-loops, max-frame=256"'}},
                            ['binary'])},
]


class ToolError(Exception):
    pass


class Session:
    def __init__(self):
        self.opts = {}        # realpath -> option overrides
        self.cache = {}       # realpath -> {'key', 'B', 'args', 'F': {name: model}}

    def _key(self, path, o):
        def mt(p):
            try:
                return os.path.getmtime(p) if p else None
            except OSError:
                return None
        return (mt(path), json.dumps(o, sort_keys=True), mt(o.get('perf')), mt(o.get('perf_script')),
                mt(o.get('callgrind')))

    def binary(self, path):
        if not path:
            raise ToolError('binary path is required')
        rp = os.path.realpath(os.path.expanduser(path))
        if not os.path.isfile(rp):
            raise ToolError(f'{path}: no such file')
        o = self.opts.get(rp, {})
        key = self._key(rp, o)
        ent = self.cache.get(rp)
        if ent and ent['key'] == key:
            return ent
        if ent:
            ent['B'].close()
        args = R.default_args(
            debug_file=o.get('debug_file'), debug_dir=o.get('debug_dirs'), dwo_dir=o.get('dwo_dirs'), dwp=o.get('dwp'),
            perf=o.get('perf'),
            perf_script=o.get('perf_script'), callgrind=o.get('callgrind'), profile_name=o.get('profile_name'),
            mcpu=o.get('mcpu'), no_mca=not o.get('mca', True), substitute_path=o.get('substitute_paths'),
            source_dir=o.get('source_dirs'), all=bool(o.get('include_system')))
        try:
            B = R.Binary(rp, args)
        except R.NoDebugInfo as e:
            raise ToolError(f'{path}: no DWARF debug info found. {e} Pass debug_file or debug_dirs to open_binary.')
        except SystemExit as e:
            raise ToolError(f'{path}: {e}')
        ent = {'key': key, 'B': B, 'args': args, 'F': {}, 'path': rp}
        self.cache[rp] = ent
        return ent

    def resolve(self, ent, query):
        funcs = ent['B'].functions(ent['args'].all)
        if not query:
            raise ToolError('function is required')
        q = query.strip()
        if q.lower().startswith('0x'):
            a = int(q, 16)
            for f in funcs:
                if any(lo <= a < hi for lo, hi in f[3]):
                    return f
            raise ToolError(f'no analysed function contains {q} (system-header functions are excluded unless '
                            f'open_binary(include_system=true))')
        for test in (lambda n: n == q, lambda n: R.compact_sig(n) == q, lambda n: n.split('(')[0] == q,
                     lambda n: q in n, lambda n: q.lower() in n.lower()):
            hits = [f for f in funcs if test(f[0])]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                exact_base = [f for f in hits if f[0].split('(')[0].split('::')[-1] == q.split('(')[0].split('::')[-1]]
                if len(exact_base) == 1:
                    return exact_base[0]
                lst = '\n'.join(f'- `{R.compact_sig(f[0])}` at 0x{f[3][0][0]:x}' for f in hits[:20])
                raise ToolError(f'"{q}" matches {len(hits)} functions; name one more exactly or use its address:\n{lst}')
        raise ToolError(f'no function matches "{q}". Use list_functions to see the names.')

    def model(self, ent, f):
        name = f[0]
        if name not in ent['F']:
            res = ent['B'].analyze(ent['args'], only={name})
            m = next((F for F in res if F['name'] == name and F['addr'] == f'{f[3][0][0]:x}'), None) or \
                (res[0] if res else None)
            if m is None:
                raise ToolError(f'could not analyse {name}')
            ent['F'][name] = m
        return ent['F'][name]


SEV_RANK = {'high': 3, 'medium': 2, 'low': 1, 'info': 0}


def _addr(x):
    try:
        return int(str(x), 16)
    except (TypeError, ValueError):
        raise ToolError(f'not an address: {x!r} (use 0x...)')


def _clip(text):
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS] + f'\n\n[truncated at {MAX_CHARS} characters; ask for a narrower window]'


def _heat_pct(B, n):
    return f'{100.0 * n / B.heat.total_bin:.1f}%' if B.heat and B.heat.total_bin else '-'


# ---------------------------------------------------------------- tools
def t_open_binary(S, a):
    rp = os.path.realpath(os.path.expanduser(a['binary']))
    S.opts[rp] = {k: v for k, v in a.items() if k != 'binary' and v is not None}
    ent = S.binary(a['binary'])
    B = ent['B']
    prods = set()
    for cu in B.dw.dw.iter_CUs():
        p = cu.get_top_DIE().attributes.get('DW_AT_producer')
        if p:
            prods.add(p.value.decode(errors='replace'))
        if len(prods) > 4:
            break
    funcs = B.functions(ent['args'].all)
    out = [f'# {os.path.basename(rp)}', '',
           f'- path: `{rp}`, arch {B.machine.replace("EM_", "")}' + (f', build-id {B.build_id}' if B.build_id else ''),
           f'- debug info: {B.debug_file or "in the binary"}']
    for p in sorted(prods)[:4]:
        out.append(f'- compiler: `{p}`')
    if B.heat:
        out.append(f'- profile: {B.heat.source}: {B.heat.total_bin} of {B.heat.total_all} {B.heat.unit} in this binary')
    out.append(f'- llvm-mca: {B.mca.cpu_name}' if B.mca else '- llvm-mca: off')
    if not ent.get('warned'):
        ent['warned'] = True
        for w in B.debug_info_warnings():
            B.notes.insert(0, w)
    for n in B.notes:
        out.append(f'- note: {n}')
    out.append(f'- {len(funcs)} functions with code' + ('' if ent['args'].all else ' (system-header functions hidden)'))
    rows = [(f, B.heat_of(f[3])) for f in funcs]
    if B.heat:
        rows.sort(key=lambda t: -t[1])
        title = 'Hottest functions'
    else:
        rows.sort(key=lambda t: -sum(hi - lo for lo, hi in t[0][3]))
        title = 'Largest functions'
    out += ['', f'## {title}', '', '| function | address | size | heat |', '|---|---|---|---|']
    for f, h in rows[:12]:
        out.append(f'| `{R.compact_sig(f[0])}` | 0x{f[3][0][0]:x} | {sum(hi - lo for lo, hi in f[3])} | {_heat_pct(B, h)} |')
    return '\n'.join(out)


def t_list_functions(S, a):
    ent = S.binary(a['binary'])
    B = ent['B']
    funcs = B.functions(ent['args'].all)
    flt = a.get('filter')
    if flt:
        funcs = [f for f in funcs if flt.lower() in f[0].lower()]
    rows = [(f, B.heat_of(f[3]) if B.heat else 0, sum(hi - lo for lo, hi in f[3])) for f in funcs]
    sort = a.get('sort') or ('heat' if B.heat else 'address')
    key = {'heat': lambda t: -t[1], 'size': lambda t: -t[2], 'name': lambda t: t[0][0],
           'address': lambda t: t[0][3][0][0]}.get(sort, lambda t: t[0][3][0][0])
    rows.sort(key=key)
    off, lim = int(a.get('offset') or 0), int(a.get('limit') or 40)
    out = [f'{len(rows)} functions' + (f' matching "{flt}"' if flt else '') + f', sorted by {sort}:', '',
           '| function | address | size | heat | source |', '|---|---|---|---|---|']
    for f, h, sz in rows[off:off + lim]:
        out.append(f'| `{R.compact_sig(f[0])}` | 0x{f[3][0][0]:x} | {sz} | {_heat_pct(B, h)} | '
                   f'{os.path.basename(f[4]) if f[4] else ""} |')
    if off + lim < len(rows):
        out.append(f'\n({len(rows) - off - lim} more; use offset={off + lim})')
    return '\n'.join(out)


def t_function_report(S, a):
    ent = S.binary(a['binary'])
    f = S.resolve(ent, a.get('function'))
    F = S.model(ent, f)
    B = ent['B']
    args = ent['args']
    args.verbose = True
    out = [R.render_function_md(F, B, args)]
    issues = R.group_findings(F['findings'])[:int(a.get('max_issues') or 10)]
    out.append('#### Issues\n')
    if not issues:
        out.append('No issues above info level.')
    for i, g in enumerate(issues, 1):
        out.append(R.render_issue_md(F, g, i, 3, with_fn=False))
    if a.get('include_asm'):
        out.append('#### Disassembly\n')
        out.append(asm_window(F, None, None, None, 2000))
    return '\n'.join(out)


def t_issues(S, a):
    ent = S.binary(a['binary'])
    B = ent['B']
    minsev = SEV_RANK.get(a.get('min_severity') or 'medium', 2)
    lim = int(a.get('limit') or 12)
    if a.get('function'):
        targets = [S.resolve(ent, a['function'])]
    else:
        funcs = B.functions(ent['args'].all)
        n = int(a.get('functions_scope') or 25)
        if B.heat:
            funcs = sorted(funcs, key=lambda f: -B.heat_of(f[3]))[:n]
        else:
            funcs = funcs[:n]
        targets = funcs
    allg = []
    for f in targets:
        F = S.model(ent, f)
        for g in R.group_findings(F['findings'], include_info=minsev == 0):
            if SEV_RANK[g['sev']] >= minsev:
                allg.append((F, g))
    allg.sort(key=lambda p: -p[1]['score'])
    if not allg:
        return 'No issues at or above that severity in ' + (
            f'`{R.compact_sig(targets[0][0])}`.' if len(targets) == 1 else f'the {len(targets)} functions examined.')
    out = [f'{len(allg)} issue(s) in {len(targets)} function(s); showing {min(lim, len(allg))}, highest ranked first'
           + (' (ranked by profile heat).' if B.heat else ' (no profile: ranked by severity and loop depth).'), '']
    for i, (F, g) in enumerate(allg[:lim], 1):
        out.append(R.render_issue_md(F, g, i, 3, with_fn=len(targets) > 1))
    return '\n'.join(out)


def asm_window(F, around, start, end, lines):
    rows = F['rows']
    insn_rows = [i for i, r in enumerate(rows) if r['t'] == 'i']
    if not insn_rows:
        return '(no instructions)'
    addrs = [int(rows[i]['a'], 16) for i in insn_rows]
    if around is not None:
        p = min(range(len(addrs)), key=lambda i: abs(addrs[i] - around))
        lo, hi = max(0, p - lines // 2), min(len(addrs), p + lines // 2 + 1)
    else:
        lo = 0 if start is None else next((i for i, x in enumerate(addrs) if x >= start), len(addrs))
        hi = len(addrs) if end is None else next((i + 1 for i in range(len(addrs) - 1, -1, -1) if addrs[i] <= end), 0)
        hi = min(hi, lo + lines)
    r0, r1 = insn_rows[lo] if lo < len(insn_rows) else len(rows), insn_rows[hi - 1] if hi > lo else -1
    while r0 > 0 and rows[r0 - 1]['t'] == 's':
        r0 -= 1
    evs, starts = {}, {}
    for e in F['ev']:
        evs.setdefault(e['r'], []).append(('↓ ' if e['k'] == 'store' else '↑ ') + F['vars'][e['v']]['n'])
    for v in F['vars']:
        for s in v['segs']:
            starts.setdefault(s['r0'], []).append(f'{v["n"]} -> {s["lab"]}')
        for c in v.get('cp', []):
            if c.get('how') == 'load':
                starts.setdefault(c['r0'], []).append(f'{v["n"]} also in {",".join(c["regs"])}')
    hz = {}
    for h in F['hz']:
        hz.setdefault(h['r'], set()).add(h['kind'])
    out = ['```asm']
    if lo > 0:
        out.append(f'; ... {lo} earlier instruction(s)')
    for r in range(r0, r1 + 1):
        row = rows[r]
        if row['t'] == 's':
            out.append(f'; {row["f"]}:{row["l"]}  {row["x"].strip()}')
            continue
        if row['t'] == 'g':
            out.append(f'; ---- {row["x"]}')
            continue
        notes = []
        if row.get('cn'):
            notes.append(f'<{row["cn"]}>')
        notes += evs.get(r, [])
        notes += starts.get(r, [])
        if row.get('lh') is not None:
            notes.append(f'loop L{row["lh"]} header')
        if row.get('be'):
            notes.append('back-edge')
        if hz.get(r):
            notes.append('hazard: ' + ','.join(sorted(hz[r])))
        if row.get('h') and F.get('heat'):
            notes.append(f'{row["h"]} {F["heat"]["unit"]}')
        d = f'd{row["d"]} ' if row.get('d') else '   '
        out.append(f'{d}{row["a"]:>8}  {row["m"]:<8} {row["o"]}' + (('   ; ' + '; '.join(notes)) if notes else ''))
    if hi < len(addrs):
        out.append(f'; ... {len(addrs) - hi} later instruction(s)')
    out.append('```')
    out.append('(dN = loop depth; `x -> loc` = x lives there from this instruction; ↓/↑ = store/reload of x)')
    return '\n'.join(out)


def t_asm(S, a):
    ent = S.binary(a['binary'])
    F = S.model(ent, S.resolve(ent, a.get('function')))
    around = _addr(a['around']) if a.get('around') else None
    start = _addr(a['start']) if a.get('start') else None
    end = _addr(a['end']) if a.get('end') else None
    return f'`{R.compact_sig(F["name"])}` {F["file"]}:{F["line"]}\n\n' + \
        asm_window(F, around, start, end, int(a.get('lines') or 60))


def t_variable(S, a):
    ent = S.binary(a['binary'])
    F = S.model(ent, S.resolve(ent, a.get('function')))
    name = a.get('name')
    vs = [(i, v) for i, v in enumerate(F['vars']) if v['n'] == name]
    if not vs:
        names = ', '.join(sorted({v['n'] for v in F['vars']}))
        raise ToolError(f'no variable "{name}" in this function. Variables: {names}')
    rows = F['rows']
    out = []
    objs_by_row = {t[0]: k for k, t in enumerate(F['_insns'])}
    for vi, v in vs:
        kind = 'compiler temporary (no source variable)' if v.get('tmp') else ('parameter' if v['p'] else 'local')
        out.append(f'## `{v["n"]}`: {kind}' + (f', inlined from {v["inl"]}' if v.get('inl') else '') +
                   (f', declared line {v["line"]}' if v.get('line') else '') + (f', {v["sz"]} bytes' if v.get('sz') else ''))
        out.append('')
        out.append(f'status {v["st"]}: ' + ', '.join(f'{k} {p:.0f}%' for k, p in v['bd'].items()))
        out += ['', '| from | to | kind | where | debug info says |', '|---|---|---|---|---|']
        for s in v['segs']:
            out.append(f'| 0x{rows[s["r0"]]["a"]} | 0x{rows[s["r1"]]["a"]} | {s["k"]} | {s["lab"]} | {s["d"]} |')
        cps = v.get('cp', [])
        if cps:
            out += ['', 'register copies (value also in a register while its home is the stack):', '']
            for c in cps:
                out.append(f'- 0x{rows[c["r0"]]["a"]} – 0x{rows[c["r1"]]["a"]}: {", ".join(c["regs"])}'
                           + (f' ({"reloaded" if c["how"] == "load" else "stored from it"} at 0x{c["from"]})' if c.get('from') else ''))
        evs = [e for e in F['ev'] if e['v'] == vi]
        if evs:
            out += ['', '| address | access | source | loop depth | instruction |', '|---|---|---|---|---|']
            for e in evs[:200]:
                k = objs_by_row.get(e['r'])
                src = F['_src'](k) if k is not None else ''
                d = F['_cfg'].depth[k] if k is not None else 0
                out.append(f'| 0x{rows[e["r"]]["a"]} | {"store" if e["k"] == "store" else "reload"} | {src or ""} | '
                           f'{d or ""} | `{rows[e["r"]]["m"]} {rows[e["r"]]["o"]}` |')
        out.append('')
    return '\n'.join(out)


def t_loops(S, a):
    ent = S.binary(a['binary'])
    F = S.model(ent, S.resolve(ent, a.get('function')))
    if not F['loops']:
        return f'`{R.compact_sig(F["name"])}` has no loops.'
    out = [f'Loops of `{R.compact_sig(F["name"])}`:', '']
    for L in F['loops']:
        m = L.get('mca') or {}
        out.append(f'## L{L["id"]}: header 0x{L["header"]}, {L["line"] or "?"} `{(L["src"] or "")[:90]}`')
        out.append(f'- depth {L["depth"]}' + (', innermost' if L['inner'] else '') +
                   (f', inside L{L["parent"]}' if L.get('parent') is not None else '') +
                   f', {L["insns"]} instructions, {L["bytes"]} bytes, header at offset {L["align"]} of a 64-byte line, '
                   f'spans {L["lines64"]} line(s)')
        if F.get('heat'):
            out.append(f'- heat: {L.get("heat", 0)} {F["heat"]["unit"]}')
        if L['calls']:
            out.append(f'- calls: {", ".join(L["calls"])}')
        if L.get('simd'):
            v = L['simd']
            out.append(f'- SIMD: {v["summary"]}')
            if v.get('chain'):
                out.append(f'- serial FP chain: {v["chain"]["ops"]} add/FMA per iteration into {v["chain"]["reg"]}')
        if L.get('lib_line'):
            out.append(f'- header instruction comes from {L["lib_line"]} (inlined)')
        if m.get('cycles_per_iter') is not None:
            out.append(f'- llvm-mca ({m["cpu"]}): ~{m["cycles_per_iter"]} cycles/iteration, IPC {m.get("ipc")}, '
                       f'block reciprocal throughput {m.get("block_rthroughput")}')
            for b in m.get('bottleneck', []):
                out.append(f'    {b.strip()}')
            if m.get('note'):
                out.append(f'- note: {m["note"]}')
            if m.get('dropped'):
                out.append(f'- llvm-mca could not parse and skipped: {", ".join(m["dropped"][:5])}')
        elif m.get('error'):
            out.append(f'- llvm-mca error: {m["error"]}')
        elif not L['inner']:
            out.append('- no llvm-mca estimate (outer loop; estimates are for innermost loops)')
        out.append('')
    out.append('llvm-mca assumes L1 hits and perfect branch prediction and excludes time inside called functions.')
    return '\n'.join(out)


def t_frame(S, a):
    ent = S.binary(a['binary'])
    F = S.model(ent, S.resolve(ent, a.get('function')))
    fr = F['frame']
    if fr['bytes'] is None:
        return 'Frame unknown (no unwind info for this function).'
    out = [f'Frame of `{R.compact_sig(F["name"])}`: {fr["bytes"]} bytes ({fr["pages"]} page(s)), {fr["pushes"]} saved '
           f'registers' + (', stack protector' if fr['canary'] else '') + (', leaf' if fr['leaf'] else '') +
           (', uses the red zone' if fr['red_zone'] else '') + '.', '',
           'Offsets are from the CFA (the caller\'s stack pointer before the call). 64-byte line numbers assume the '
           'CFA is 64-byte aligned (it is only guaranteed 16).', '',
           '| CFA offset | size | 64-byte line | what |', '|---|---|---|---|']
    for e in fr['layout']:
        out.append(f'| {e["off"]} | {e["size"]} | {e["off"] // 64} | {e["what"]} |')
    return '\n'.join(out)


def t_struct_layout(S, a):
    ent = S.binary(a['binary'])
    B = ent['B']
    want = (a.get('name') or '').strip()
    found = []
    for cu in B.dw.dw.iter_CUs():
        for die in cu.iter_DIEs():
            if die.tag in R.RECORD_TAGS and 'DW_AT_byte_size' in die.attributes and \
                    'DW_AT_declaration' not in die.attributes:
                qn = R.qualified_name(die)
                if qn == want or qn.split('::')[-1] == want:
                    lay = R.record_layout(die, B.dw)
                    if not any(f['name'] == lay['name'] and f['size'] == lay['size'] for f in found):
                        found.append(lay)
        if len(found) >= 3:
            break
    if not found:
        raise ToolError(f'no struct/class/union named "{want}" with a definition in the debug info')
    return '\n\n'.join(R.render_struct_md(l) for l in found)


def t_where_is(S, a):
    ent = S.binary(a['binary'])
    addr = _addr(a.get('address'))
    f = S.resolve(ent, hex(addr))
    F = S.model(ent, f)
    rows, insns = F['rows'], F['_insns']
    k = next((i for i, t in enumerate(insns) if t[1] == addr), None)
    if k is None:
        k = max((i for i, t in enumerate(insns) if t[1] <= addr), default=0)
    r = insns[k][0]
    row = rows[r]
    out = [f'0x{addr:x} is in `{R.compact_sig(F["name"])}` (starts 0x{F["addr"]}, {F["file"]}:{F["line"]})', '',
           f'- instruction 0x{row["a"]}: `{row["m"]} {row["o"]}`' + (f' <{row["cn"]}>' if row.get('cn') else '')]
    src = F['_src'](k)
    if src:
        out.append(f'- source: {src} `{F["_srctext"](k)}`')
    inl = F['_inl'].at(insns[k][1], F['_dw_line'](k))
    if inl:
        out.append(f'- inlined via: {" → ".join(reversed(inl["via"]))}')
        if inl.get('user_src'):
            out.append(f'- your code: {inl["user_src"]} `{inl["user_text"]}`')
    d = F['_cfg'].depth[k]
    if d:
        out.append(f'- inside a loop (depth {d}, L{F["_cfg"].loop_of[k]})')
    if row.get('h') and F.get('heat'):
        out.append(f'- heat: {row["h"]} {F["heat"]["unit"]}')
    for h in F['hz']:
        if h['r'] == r:
            out.append(f'- hazard ({h["kind"]}): {h["msg"]}')
    live = []
    for v in F['vars']:
        s = next((s for s in v['segs'] if s['r0'] <= r <= s['r1']), None)
        if s:
            c = next((c for c in v.get('cp', []) if c['r0'] <= r <= c['r1']), None)
            live.append(f'| `{v["n"]}` | {s["k"]} | {s["lab"]}' + (f' (also in {",".join(c["regs"])})' if c else '') + ' |')
    if live:
        out += ['', 'variables with a location here:', '', '| variable | kind | where |', '|---|---|---|'] + live
    out += ['', asm_window(F, addr, None, None, 12)]
    return '\n'.join(out)


def t_diff(S, a):
    ea, eb = S.binary(a['old']), S.binary(a['new'])
    if a.get('function'):
        fa, fb = S.resolve(ea, a['function']), S.resolve(eb, a['function'])
        la, lb = [S.model(ea, fa)], [S.model(eb, fb)]
    else:
        la = [S.model(ea, f) for f in ea['B'].functions(ea['args'].all)]
        lb = [S.model(eb, f) for f in eb['B'].functions(eb['args'].all)]
    d = R.diff_builds(ea['B'], la, eb['B'], lb)
    return R.render_diff_md(d)


def t_check(S, a):
    ent = S.binary(a['binary'])
    rule_file = []
    if a.get('rules'):
        for line in a['rules'].splitlines():
            line = line.split('#', 1)[0].strip()
            if line and ':' in line:
                pat, _, rl = line.rpartition(':')
                rule_file.append((pat.strip(), R.parse_rules(rl)))
    funcs = [S.model(ent, f) for f in ent['B'].functions(ent['args'].all)]
    res = R.run_checks([(ent['B'], funcs)], rule_file)
    if not res:
        return 'All rules passed (functions without rules are not checked).'
    out = [f'{len(res)} violation(s):', '']
    for c in res:
        out.append(f'- `{R.compact_sig(c["function"])}`: **{c["rule"]}** at 0x{c["addr"]} ({c["src"] or "?"}): {c["msg"]}')
    return '\n'.join(out)


def t_doctor(S, a):
    path = a.get('binary')
    rp = os.path.realpath(os.path.expanduser(path or ''))
    if not os.path.isfile(rp):
        raise ToolError(f'{path}: no such file')
    o = S.opts.get(rp, {})
    args = R.default_args(debug_file=o.get('debug_file'), debug_dir=o.get('debug_dirs'), dwo_dir=o.get('dwo_dirs'),
                          dwp=o.get('dwp'), no_mca=True, mcpu=o.get('mcpu'), all=bool(o.get('include_system')))
    return R.doctor(rp, args)


HANDLERS = {'doctor': t_doctor, 'open_binary': t_open_binary, 'list_functions': t_list_functions, 'function_report': t_function_report,
            'issues': t_issues, 'asm': t_asm, 'variable': t_variable, 'loops': t_loops, 'frame': t_frame,
            'struct_layout': t_struct_layout, 'where_is': t_where_is, 'diff': t_diff, 'check': t_check}


# ---------------------------------------------------------------- JSON-RPC over stdio
def serve(inp=sys.stdin, out=sys.stdout):
    S = Session()

    def send(msg):
        out.write(json.dumps(msg, ensure_ascii=False) + '\n')
        out.flush()

    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send({'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}})
            continue
        mid, method, params = msg.get('id'), msg.get('method'), msg.get('params') or {}
        if mid is None:          # notification (e.g. notifications/initialized): no reply
            continue
        try:
            if method == 'initialize':
                want = params.get('protocolVersion')
                result = {'protocolVersion': want if want in PROTOCOLS else PROTOCOLS[0],
                          'capabilities': {'tools': {'listChanged': False}},
                          'serverInfo': {'name': 'regspill', 'version': SERVER_VERSION},
                          'instructions': INSTRUCTIONS}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': TOOLS}
            elif method == 'tools/call':
                name, targs = params.get('name'), params.get('arguments') or {}
                h = HANDLERS.get(name)
                if h is None:
                    send({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': f'unknown tool {name}'}})
                    continue
                try:
                    with contextlib.redirect_stdout(sys.stderr):      # keep stdout for protocol messages only
                        text = h(S, targs)
                    result = {'content': [{'type': 'text', 'text': _clip(text)}], 'isError': False}
                except ToolError as e:
                    result = {'content': [{'type': 'text', 'text': str(e)}], 'isError': True}
                except BaseException as e:          # noqa: BLE001 - report, keep serving
                    traceback.print_exc(file=sys.stderr)
                    result = {'content': [{'type': 'text', 'text': f'internal error: {type(e).__name__}: {e}'}],
                              'isError': True}
            elif method in ('resources/list', 'prompts/list'):
                result = {method.split('/')[0]: []}
            else:
                send({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'method not found: {method}'}})
                continue
            send({'jsonrpc': '2.0', 'id': mid, 'result': result})
        except Exception as e:  # noqa: BLE001
            send({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32603, 'message': str(e)}})


if __name__ == '__main__':
    serve()
