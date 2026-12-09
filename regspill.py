#!/usr/bin/env python3
"""
regspill - see where C/C++ variables live in an ELF binary (register, stack, nowhere) and what
that costs, instruction by instruction: for analysing latency-sensitive code.

What it shows, per function:
  * variable locations from DWARF, stack slots normalised to CFA offsets so every operand that
    touches a slot is found (rsp-, rbp- or pointer-based), plus register copies after reloads
  * compiler temporaries spilled to the stack (no source variable)
  * loops (natural loops on the control-flow graph) and stores/reloads inside them
  * profile heat from perf or callgrind
  * llvm-mca cycles-per-iteration estimates for loops
  * latency hazards: division, atomics, fences, indirect/PLT/heavy calls, TLS, stack protector,
    store-forwarding stalls and round trips, Intel JCC-erratum branches, AVX/SSE mixing, big frames
  * stack frame layout, struct layouts (holes, cache lines), cold split parts
Outputs: interactive HTML, text, Markdown for LLMs, JSON; CI rule checks; diff of two builds.

    g++ -O2 -g foo.cpp -o foo            (separate debug files via build-id/debuglink are found)
    ./regspill.py foo -f myFunc --html view.html --open
    ./regspill.py foo --perf perf.data --md report.md
    ./regspill.py --help                 (all options, examples, exit codes)

Requires: pip install pyelftools capstone. Optional: llvm-mca (LLVM), perf, valgrind, c++filt.
"""
import argparse
import bisect
import struct
import fnmatch
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import webbrowser
import tempfile
import zlib
from collections import defaultdict, namedtuple

try:
    from elftools.elf.elffile import ELFFile
    from elftools.dwarf.locationlists import (LocationParser, LocationEntry,
                                              LocationExpr, BaseAddressEntry)
    from elftools.dwarf.dwarf_expr import DWARFExprParser
    from elftools.dwarf.ranges import RangeEntry
    from elftools.dwarf.ranges import BaseAddressEntry as RangeBaseEntry
    from elftools.dwarf.callframe import FDE
except ImportError:
    sys.exit("regspill needs pyelftools:  pip install pyelftools")

# --------------------------------------------------------------------------
# Architecture tables: DWARF register number -> name, plus which registers
# are the stack / frame pointer (a memory location based on them = stack).
# --------------------------------------------------------------------------
_X86_64 = {0: 'rax', 1: 'rdx', 2: 'rcx', 3: 'rbx', 4: 'rsi', 5: 'rdi', 6: 'rbp', 7: 'rsp',
           **{i: f'r{i}' for i in range(8, 16)}, 16: 'rip',
           **{17 + i: f'xmm{i}' for i in range(16)}, **{33 + i: f'st{i}' for i in range(8)},
           **{67 + i: f'xmm{16 + i}' for i in range(16)}, **{118 + i: f'k{i}' for i in range(8)}}
ARCHES = {
    'EM_X86_64':  (_X86_64, {6, 7}),
    'EM_386':     ({0: 'eax', 1: 'ecx', 2: 'edx', 3: 'ebx', 4: 'esp', 5: 'ebp', 6: 'esi', 7: 'edi',
                    8: 'eip', **{21 + i: f'xmm{i}' for i in range(8)}}, {4, 5}),
    'EM_AARCH64': ({**{i: f'x{i}' for i in range(31)}, 31: 'sp',
                    **{64 + i: f'v{i}' for i in range(32)}}, {29, 31}),
    'EM_ARM':     ({**{i: f'r{i}' for i in range(13)}, 13: 'sp', 14: 'lr', 15: 'pc',
                    **{64 + i: f's{i}' for i in range(32)}, **{256 + i: f'd{i}' for i in range(32)}},
                   {11, 13}),
    'EM_RISCV':   ({**{i: f'x{i}' for i in range(32)}, **{32 + i: f'f{i}' for i in range(32)}}, {2, 8}),
}

_X86_LEGACY = {'rax': 'eax ax al ah', 'rbx': 'ebx bx bl bh', 'rcx': 'ecx cx cl ch',
               'rdx': 'edx dx dl dh', 'rsi': 'esi si sil', 'rdi': 'edi di dil',
               'rbp': 'ebp bp bpl', 'rsp': 'esp sp spl',
               'eax': 'ax al ah', 'ebx': 'bx bl bh', 'ecx': 'cx cl ch', 'edx': 'dx dl dh',
               'esi': 'si', 'edi': 'di', 'ebp': 'bp', 'esp': 'sp'}


def reg_aliases(machine, name):
    """All the names the disassembler may use for (parts of) this register."""
    if machine in ('EM_X86_64', 'EM_386'):
        if name in _X86_LEGACY:
            return [name] + _X86_LEGACY[name].split()
        m = re.fullmatch(r'r(\d+)', name)
        if m:
            return [name, name + 'd', name + 'w', name + 'b']
        m = re.fullmatch(r'xmm(\d+)', name)
        if m:
            return [name, 'ymm' + m.group(1), 'zmm' + m.group(1)]
    if machine == 'EM_AARCH64':
        m = re.fullmatch(r'x(\d+)', name)
        if m:
            return [name, 'w' + m.group(1)]
        m = re.fullmatch(r'v(\d+)', name)
        if m:
            n = m.group(1)
            return [name] + [p + n for p in 'qdshb']
        if name == 'sp':
            return ['sp', 'wsp']
    return [name]


def fmt_mem(machine, reg, off):
    """A stack slot written the way capstone prints the memory operand."""
    def num(n):   # capstone prints 0-9 in decimal, larger values in hex
        return str(n) if n <= 9 else f'0x{n:x}'
    if machine in ('EM_X86_64', 'EM_386'):
        if off == 0:
            return f'[{reg}]'
        return f'[{reg} + {num(off)}]' if off > 0 else f'[{reg} - {num(-off)}]'
    if machine in ('EM_AARCH64', 'EM_ARM'):
        if off == 0:
            return f'[{reg}]'
        return f'[{reg}, #{num(off)}]' if off > 0 else f'[{reg}, #-{num(-off)}]'
    return f'{off}({reg})'


# Registers a call may overwrite (caller-saved), per ABI. Used to end register copies at calls.
CALL_CLOBBERS = {
    'EM_X86_64': {'rax', 'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11'} | {f'xmm{i}' for i in range(32)},
    'EM_386': {'eax', 'ecx', 'edx'} | {f'xmm{i}' for i in range(8)},
    'EM_AARCH64': {f'x{i}' for i in range(19)} | {'x30'} | {f'v{i}' for i in list(range(8)) + list(range(16, 32))},
    'EM_ARM': {'r0', 'r1', 'r2', 'r3', 'r12', 'lr'} | {f'd{i}' for i in list(range(8)) + list(range(16, 32))},
    'EM_RISCV': {f'x{i}' for i in [1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31]}
                | {f'f{i}' for i in list(range(8)) + [10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31]},
}
UNCOND_JUMPS = {'jmp', 'b', 'br', 'j', 'jr', 'bx'}


def reg_families(machine, regnames):
    """alias name -> canonical register name (eax -> rax, w3 -> x3, ...)."""
    fam = {}
    for name in regnames.values():
        for a in reg_aliases(machine, name):
            fam.setdefault(a, name)
    return fam


REG, STACK, MEM, VALUE, GONE = 'reg', 'stack', 'mem', 'value', 'gone'
KIND_ORDER = [REG, STACK, MEM, VALUE, GONE]

# A decoded location: kind, human description, and highlightable targets:
#   ('reg', dwarf_regno) | ('fb', offset_from_frame_base) | ('mem', base_regno, offset)
Loc = namedtuple('Loc', 'kind desc targets pieces', defaults=(None,))   # pieces: [(kind, where, bytes)]

# --------------------------------------------------------------------------
# Terminal colours
# --------------------------------------------------------------------------
_USE_COLOR = sys.stdout.isatty() and os.environ.get('NO_COLOR') is None
_C = {'REG': '32', 'SPILL': '33;1', 'STACK': '31', 'VALUE': '36', 'MEM': '35', 'GONE': '90',
      REG: '32', STACK: '31', MEM: '35', VALUE: '36', GONE: '90', 'dim': '90', 'bold': '1'}


def color(text, key):
    if not _USE_COLOR or key not in _C:
        return text
    return f'\033[{_C[key]}m{text}\033[0m'


# --------------------------------------------------------------------------
# Location expression classification
# --------------------------------------------------------------------------
class Classifier:
    _BINOPS = {'plus': '+', 'minus': '-', 'mul': '*', 'div': '/', 'mod': '%', 'shl': '<<',
               'shr': '>>', 'shra': '>>', 'and': '&', 'or': '|', 'xor': '^'}

    def __init__(self, regnames, stackregs, expr_parser):
        self.regnames = regnames
        self.stackregs = stackregs
        self.parser = expr_parser

    def reg(self, n):
        return self.regnames.get(n, f'reg{n}')

    def parse(self, raw):
        return self.parser.parse_expr(raw)

    def _breg(self, num, off):
        r = self.reg(num)
        return r if off == 0 else f'{r}{off:+d}'

    def render(self, ops):
        """Readable infix form of a DWARF stack expression, e.g. '(rdi - entry(rdi)) >> 2'.
        [x] means 'the memory at x'. Falls back to raw op names for anything unusual."""
        st = []
        try:
            for o in ops:
                n = o.op_name[6:]  # strip DW_OP_
                if n == 'stack_value':
                    continue
                if n.startswith('breg') and n[4:].isdigit():
                    st.append(self._breg(int(n[4:]), o.args[0]))
                elif n == 'bregx':
                    st.append(self._breg(o.args[0], o.args[1]))
                elif n.startswith('reg') and n[3:].isdigit():
                    st.append(self.reg(int(n[3:])))
                elif n == 'regx':
                    st.append(self.reg(o.args[0]))
                elif n.startswith('lit') and n[3:].isdigit():
                    st.append(n[3:])
                elif n.startswith('const') and o.args:
                    st.append(str(o.args[0]))
                elif n == 'fbreg':
                    st.append(f'frame{o.args[0]:+d}')
                elif n == 'call_frame_cfa':
                    st.append('CFA')
                elif n in self._BINOPS:
                    b, a = st.pop(), st.pop()
                    st.append(f'({a} {self._BINOPS[n]} {b})')
                elif n == 'plus_uconst':
                    st.append(f'({st.pop()} + {o.args[0]})')
                elif n == 'neg':
                    st.append(f'-{st.pop()}')
                elif n == 'not':
                    st.append(f'~{st.pop()}')
                elif n in ('deref', 'deref_size', 'deref_type', 'GNU_deref_type'):
                    st.append(f'[{st.pop()}]')
                elif n in ('entry_value', 'GNU_entry_value'):
                    st.append(f'entry({self.render(o.args[-1])})')
                elif n in ('convert', 'GNU_convert', 'reinterpret', 'GNU_reinterpret', 'nop'):
                    continue
                elif n == 'dup':
                    st.append(st[-1])
                elif n == 'over':
                    st.append(st[-2])
                elif n == 'swap':
                    st[-1], st[-2] = st[-2], st[-1]
                elif n == 'drop':
                    st.pop()
                else:
                    raise ValueError(n)
            out = '; '.join(st)
            if len(st) == 1 and out.startswith('(') and out.endswith(')'):
                out = out[1:-1]
            return out
        except (IndexError, ValueError, TypeError):
            return ' '.join(o.op_name[6:] + (f'({",".join(map(str, o.args))})' if o.args else '')
                            for o in ops)

    def classify(self, ops):
        """-> Loc for one decoded DWARF expression."""
        if not ops:
            return Loc(GONE, 'optimized out', [])
        names = [o.op_name for o in ops]

        # Composite: the variable is split into pieces (structs, 128-bit ints, ...)
        if 'DW_OP_piece' in names or 'DW_OP_bit_piece' in names:
            parts, kinds, targets, cur, pieces = [], [], [], [], []
            for o in ops:
                if o.op_name in ('DW_OP_piece', 'DW_OP_bit_piece'):
                    loc = self.classify(cur) if cur else Loc(GONE, 'gone', [])
                    unit = 'bit' if o.op_name == 'DW_OP_bit_piece' else 'B'
                    desc = vec_reg(loc.desc, o.args[0]) if loc.kind == REG and unit == 'B' else loc.desc
                    if pieces is not None and unit == 'B':
                        pieces.append((loc.kind, desc, o.args[0]))
                    else:
                        pieces = None
                    parts.append(f'{desc}:{o.args[0]}{unit}')
                    kinds.append(loc.kind)
                    targets += loc.targets
                    cur = []
                else:
                    cur.append(o)
            if len(parts) > 6:      # e.g. an array of vectors split by SRA: count instead of listing
                cnt = defaultdict(int)
                for kk in kinds:
                    cnt[kk] += 1
                words = {REG: 'in registers', STACK: 'on the stack', MEM: 'in memory', VALUE: 'computed',
                         GONE: 'gone'}
                summary = '{' + f'{len(parts)} pieces: ' + ', '.join(f'{cnt[kk]} {words[kk]}' for kk in KIND_ORDER
                                                                      if cnt.get(kk)) + '}'
            else:
                summary = '{' + ', '.join(parts) + '}'
            for k in (STACK, REG, MEM, VALUE, GONE):  # worst-case-first: any stack piece -> stack
                if k in kinds:
                    return Loc(k, summary, targets, pieces or None)

        first, fn = ops[0], ops[0].op_name
        if fn == 'DW_OP_regx' or (fn.startswith('DW_OP_reg') and fn[9:].isdigit()):
            num = first.args[0] if fn == 'DW_OP_regx' else int(fn[9:])
            return Loc(REG, self.reg(num), [('reg', num)])
        core = [n for n in names if n != 'DW_OP_stack_value']
        if len(core) == 1 and 'entry_value' in core[0]:
            # Only "the value this register had on function entry": the variable no longer
            # exists in this frame; a debugger can only recover it from the caller.
            return Loc(GONE, f'lost, = {self.render(ops)} (recoverable from caller only)', [])
        if names[-1] == 'DW_OP_stack_value':
            return Loc(VALUE, f'computed = {self.render(ops)}', [])
        if fn == 'DW_OP_implicit_value':
            return Loc(VALUE, 'constant', [])
        if fn in ('DW_OP_implicit_pointer', 'DW_OP_GNU_implicit_pointer'):
            return Loc(VALUE, 'implicit pointer', [])
        if fn == 'DW_OP_fbreg':
            return Loc(STACK, f'stack [frame{first.args[0]:+d}]', [('fb', first.args[0])])
        if fn == 'DW_OP_call_frame_cfa':
            return Loc(STACK, f'stack [{self.render(ops)}]', [])
        if fn == 'DW_OP_bregx' or (fn.startswith('DW_OP_breg') and fn[10:].isdigit()):
            num = first.args[0] if fn == 'DW_OP_bregx' else int(fn[10:])
            off = first.args[-1]
            if len(ops) == 1:
                where = f'[{self.reg(num)}{off:+d}]'
                kind = STACK if num in self.stackregs else MEM
                return Loc(kind, f'{"stack" if kind == STACK else "memory"} {where}', [('mem', num, off)])
            return Loc(MEM, f'memory [{self.render(ops)}]', [])
        if fn in ('DW_OP_addr', 'DW_OP_addrx', 'DW_OP_GNU_addr_index'):
            return Loc(MEM, 'static/global storage', [])
        return Loc(MEM, self.render(ops), [])


# --------------------------------------------------------------------------
# DWARF helpers
# --------------------------------------------------------------------------
# ==========================================================================
# Split DWARF (-gsplit-dwarf): the binary has skeleton units; variables, types and location lists live in
# .dwo files (one per object) or a .dwp package. pyelftools reads the sections but not the units' implicit
# bases, which come from the skeleton (addresses) or the .dwo section headers (strings, loclists, rnglists).
# ==========================================================================
import io as _io
from elftools.dwarf import die as _pe_die, dwarf_util as _pe_util, dwarfinfo as _pe_dwi
from elftools.dwarf.dwarfinfo import DWARFInfo, DebugSectionDescriptor

_pe_orig_base = _pe_util._get_base_offset


def _rs_get_base_offset(cu, name):
    bases = getattr(cu, '_rs_bases', None)
    if bases and name in bases and name not in cu.get_top_DIE().attributes:
        return bases[name]
    return _pe_orig_base(cu, name)


for _m in (_pe_die, _pe_util, _pe_dwi):
    if hasattr(_m, '_get_base_offset'):
        _m._get_base_offset = _rs_get_base_offset

# DWARF 4 split units (GCC < 11 default, -gdwarf-4 -gsplit-dwarf) use GNU forms pyelftools cannot parse
from elftools.dwarf import structs as _pe_structs
_pe_orig_forms = _pe_structs.DWARFStructs._create_dw_form


def _rs_create_dw_form(self):
    _pe_orig_forms(self)
    self.Dwarf_dw_form.setdefault('DW_FORM_GNU_str_index', self.the_Dwarf_uleb128)
    self.Dwarf_dw_form.setdefault('DW_FORM_GNU_addr_index', self.the_Dwarf_uleb128)


_pe_structs.DWARFStructs._create_dw_form = _rs_create_dw_form
_pe_orig_translate = _pe_die.DIE._translate_attr_value


def _rs_translate_attr_value(self, form, raw_value):
    if form == 'DW_FORM_GNU_str_index' and self.dwarfinfo.debug_str_offsets_sec is not None:
        size = 8 if self.cu.structs.dwarf_format == 64 else 4
        off = struct_parse(self.cu.structs.the_Dwarf_offset, self.dwarfinfo.debug_str_offsets_sec.stream,
                           raw_value * size)
        return self.dwarfinfo.get_string_from_table(off)
    if form == 'DW_FORM_GNU_addr_index':
        return self.cu.dwarfinfo.get_addr(self.cu, raw_value)
    return _pe_orig_translate(self, form, raw_value)


_pe_die.DIE._translate_attr_value = _rs_translate_attr_value
from elftools.common.utils import struct_parse

DWO_SECTIONS = {'info': '.debug_info.dwo', 'abbrev': '.debug_abbrev.dwo', 'str': '.debug_str.dwo',
                'str_offsets': '.debug_str_offsets.dwo', 'loclists': '.debug_loclists.dwo',
                'rnglists': '.debug_rnglists.dwo', 'line': '.debug_line.dwo', 'loc': '.debug_loc.dwo'}
# .debug_cu_index section ids: DWARF 5 / GNU version 2
_DWP_IDS_V5 = {1: 'info', 3: 'abbrev', 4: 'line', 5: 'loclists', 6: 'str_offsets', 8: 'rnglists'}
_DWP_IDS_V2 = {1: 'info', 3: 'abbrev', 4: 'line', 5: 'loc', 6: 'str_offsets'}


def _sec_desc(name, data):
    return DebugSectionDescriptor(stream=_io.BytesIO(data), name=name, global_offset=0, size=len(data), address=0)


def _make_dwo_info(main_dw, secs):
    """DWARFInfo for one split unit from its section bytes ({'info': b'...', ...})."""
    g = lambda k, n: _sec_desc(n, secs[k]) if secs.get(k) else None
    return DWARFInfo(config=main_dw.config,
                     debug_info_sec=g('info', '.debug_info'), debug_aranges_sec=None,
                     debug_abbrev_sec=g('abbrev', '.debug_abbrev'), debug_frame_sec=None, eh_frame_sec=None,
                     debug_str_sec=g('str', '.debug_str'), debug_loc_sec=g('loc', '.debug_loc'),
                     debug_ranges_sec=None, debug_line_sec=g('line', '.debug_line'), debug_pubtypes_sec=None,
                     debug_pubnames_sec=None, debug_addr_sec=main_dw.debug_addr_sec,
                     debug_str_offsets_sec=g('str_offsets', '.debug_str_offsets'), debug_line_str_sec=None,
                     debug_loclists_sec=g('loclists', '.debug_loclists'),
                     debug_rnglists_sec=g('rnglists', '.debug_rnglists'), debug_sup_sec=None,
                     gnu_debugaltlink_sec=None, debug_types_sec=None)


def _read_dwp_index(elf):
    """-> {dwo_id: {section kind: (offset, size)}} from a .dwp's .debug_cu_index."""
    sec = elf.get_section_by_name('.debug_cu_index')
    if sec is None:
        return {}
    d = sec.data()
    le = '<' if elf.little_endian else '>'
    ver = struct.unpack_from(le + 'I', d, 0)[0] & 0xffff
    ncols, nunits, nslots = struct.unpack_from(le + 'III', d, 4)
    ids = _DWP_IDS_V5 if ver == 5 else _DWP_IDS_V2
    p = 16
    sigs = struct.unpack_from(le + f'{nslots}Q', d, p)
    p += 8 * nslots
    rows = struct.unpack_from(le + f'{nslots}I', d, p)
    p += 4 * nslots
    cols = struct.unpack_from(le + f'{ncols}I', d, p)
    p += 4 * ncols
    offs = struct.unpack_from(le + f'{nunits * ncols}I', d, p)
    p += 4 * nunits * ncols
    sizes = struct.unpack_from(le + f'{nunits * ncols}I', d, p)
    out = {}
    for sig, row in zip(sigs, rows):
        if row == 0:
            continue
        r = row - 1
        out[sig] = {ids[c]: (offs[r * ncols + j], sizes[r * ncols + j]) for j, c in enumerate(cols) if c in ids}
    return out


class SplitDwarf:
    """Finds and loads the split units for a binary's skeleton CUs."""
    def __init__(self, main_dw, search_dirs, dwp_paths):
        self.main_dw = main_dw
        self.search_dirs = [d for d in search_dirs if d]
        self.dwp_paths = [p for p in dwp_paths if p]
        self.missing, self.loaded, self.errors, self.sources = [], 0, [], set()
        self._dwp = None
        self._files = []          # keep file objects alive

    @staticmethod
    def dwo_name(cu):
        a = cu.get_top_DIE().attributes
        v = a.get('DW_AT_dwo_name') or a.get('DW_AT_GNU_dwo_name')
        return v.value.decode(errors='replace') if v is not None and isinstance(v.value, bytes) else (v.value if v else None)

    @staticmethod
    def dwo_id(cu):
        if 'dwo_id' in cu.header:
            return cu.header['dwo_id']
        v = cu.get_top_DIE().attributes.get('DW_AT_GNU_dwo_id')
        return v.value if v is not None else None

    def _open(self, path):
        f = open(path, 'rb')
        self._files.append(f)
        return ELFFile(f)

    def _dwp_index(self):
        if self._dwp is None:
            self._dwp = (None, {})
            for p in self.dwp_paths:
                if os.path.isfile(p):
                    try:
                        elf = self._open(p)
                        self._dwp = (elf, _read_dwp_index(elf))
                        # read each section once (a .dwp can hold thousands of units)
                        self._dwp_data = {kind: sec.data() for kind, sname in DWO_SECTIONS.items()
                                          for sec in [elf.get_section_by_name(sname)] if sec is not None}
                        self.sources.add(p)
                        break
                    except Exception as exc:
                        self.errors.append(f'{p}: {exc}')
        return self._dwp

    def _candidates(self, name, comp_dir):
        c = []
        if os.path.isabs(name):
            c.append(name)
        elif comp_dir:
            c.append(os.path.join(comp_dir, name))
        for d in self.search_dirs:
            c += [os.path.join(d, name), os.path.join(d, os.path.basename(name))]
        seen, out = set(), []
        for x in c:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def load(self, skel):
        """Split CU for a skeleton CU, or None."""
        name, did = self.dwo_name(skel), self.dwo_id(skel)
        top = skel.get_top_DIE().attributes
        cd = top.get('DW_AT_comp_dir')
        comp_dir = cd.value.decode(errors='replace') if cd is not None and isinstance(cd.value, bytes) else ''
        secs = None
        elf, index = self._dwp_index()
        if elf is not None and did in index:
            secs = {}
            for kind, data in self._dwp_data.items():
                if kind in index[did]:
                    off, size = index[did][kind]
                    secs[kind] = data[off:off + size]
                elif kind == 'str':
                    secs[kind] = data            # shared by all units; str_offsets point into it
        if secs is None and name:
            for path in self._candidates(name, comp_dir):
                if os.path.isfile(path):
                    try:
                        elf2 = self._open(path)
                        secs = {}
                        for kind, sname in DWO_SECTIONS.items():
                            sec = elf2.get_section_by_name(sname)
                            if sec is not None:
                                secs[kind] = sec.data()
                        self.sources.add(path)
                    except Exception as exc:
                        self.errors.append(f'{path}: {exc}')
                        secs = None
                    break
        if not secs or not secs.get('info'):
            self.missing.append(name or f'dwo_id {did:#x}' if did is not None else '?')
            return None
        try:
            info = _make_dwo_info(self.main_dw, secs)
            addr_base = top.get('DW_AT_addr_base') or top.get('DW_AT_GNU_addr_base')
            rng_base = top.get('DW_AT_GNU_ranges_base')
            for cu in info.iter_CUs():
                if did is not None and self.dwo_id(cu) not in (did, None):
                    continue
                hdr64 = cu.structs.dwarf_format == 64
                cu._rs_bases = {'DW_AT_addr_base': addr_base.value if addr_base is not None else 0,
                                'DW_AT_str_offsets_base': 16 if hdr64 else 8,
                                'DW_AT_loclists_base': 20 if hdr64 else 12,
                                'DW_AT_rnglists_base': 20 if hdr64 else 12}
                cu._rs_skel = skel
                cu._rs_gnu = cu['version'] < 5          # DWARF 4 GNU split: own loclist and ranges rules
                cu._rs_ranges_base = rng_base.value if rng_base is not None else 0
                self.loaded += 1
                return cu
        except Exception as exc:
            self.errors.append(f'{name}: {exc}')
        self.missing.append(name or '?')
        return None


class Dwarf:
    def __init__(self, dwarf_elf, code_elf=None, dwo_dirs=(), dwp=None, binary_path=None, debug_path=None):
        self.elf = code_elf or dwarf_elf      # code bytes come from here
        self.dwarf_elf = dwarf_elf            # .debug_* sections come from here
        self.dw = dwarf_elf.get_dwarf_info()
        self.loc_parser = LocationParser(self.dw.location_lists())
        self.range_lists = self.dw.range_lists()
        self._lines = {}
        self._files = {}
        self._src_cache = {}
        self._per_info = {}
        dirs = list(dwo_dirs)
        dwps = [dwp] if dwp else []
        for p in (binary_path, debug_path):
            if p:
                dirs.append(os.path.dirname(os.path.abspath(p)))
                dwps.append(p + '.dwp')
                if p.endswith('.debug'):
                    dwps.append(p[:-len('.debug')] + '.dwp')
        self.split = SplitDwarf(self.dw, dirs, dwps)
        self._units = None

    def iter_CUs(self):
        """Compilation units with their DIEs: split units replace their skeletons when found."""
        if self._units is None:
            units = []
            for cu in self.dw.iter_CUs():
                top = cu.get_top_DIE()
                is_skel = cu.header.get('unit_type') == 'DW_UT_skeleton' or top.tag == 'DW_TAG_skeleton_unit' or \
                    ('DW_AT_GNU_dwo_name' in top.attributes and not top.has_children)
                if is_skel:
                    sub = self.split.load(cu)
                    if sub is not None:
                        units.append(sub)
                        continue
                units.append(cu)
            self._units = units
        return iter(self._units)

    def parse_location(self, attr, die):
        """Location expression or list for an attribute (handles DWARF 4 GNU split location lists)."""
        cu = die.cu
        if getattr(cu, '_rs_gnu', False) and attr.form in ('DW_FORM_sec_offset', 'DW_FORM_data4'):
            return self._gnu_split_loclist(cu, attr.value)
        return self.loc_parser_for(cu).parse_from_attribute(attr, cu['version'], die)

    def _gnu_split_loclist(self, cu, offset):
        """Entries of a .debug_loc.dwo list in the pre-DWARF-5 GNU split format."""
        sec = cu.dwarfinfo.debug_loc_sec
        if sec is None:
            return []
        data = sec.stream.getvalue() if hasattr(sec.stream, 'getvalue') else b''
        out, p = [], offset

        def uleb(p):
            v = sh = 0
            while True:
                b = data[p]
                p += 1
                v |= (b & 0x7f) << sh
                sh += 7
                if b < 0x80:
                    return v, p
        le = '<' if cu.dwarfinfo.config.little_endian else '>'
        while p < len(data):
            start = p
            kind = data[p]
            p += 1
            if kind == 0:                         # end of list
                break
            if kind == 1:                         # base address selection (index)
                idx, p = uleb(p)
                out.append(BaseAddressEntry(start, p - start, cu.dwarfinfo.get_addr(cu, idx)))
                continue
            if kind == 2:                         # start/end indexes
                i0, p = uleb(p)
                i1, p = uleb(p)
                lo, hi = cu.dwarfinfo.get_addr(cu, i0), cu.dwarfinfo.get_addr(cu, i1)
            elif kind == 3:                       # start index + 32-bit length
                i0, p = uleb(p)
                ln = struct.unpack_from(le + 'I', data, p)[0]
                p += 4
                lo = cu.dwarfinfo.get_addr(cu, i0)
                hi = lo + ln if ln < 0x80000000 else lo       # GCC writes -1 for an empty range
            elif kind == 4:                       # offset pair (relative to the base)
                lo = struct.unpack_from(le + 'I', data, p)[0]
                hi = struct.unpack_from(le + 'I', data, p + 4)[0]
                p += 8
                n = struct.unpack_from(le + 'H', data, p)[0]
                expr = list(data[p + 2:p + 2 + n])
                p += 2 + n
                out.append(LocationEntry(start, p - start, lo, hi, expr, False))
                continue
            else:
                break
            n = struct.unpack_from(le + 'H', data, p)[0]
            expr = list(data[p + 2:p + 2 + n])
            p += 2 + n
            out.append(LocationEntry(start, p - start, lo, hi, expr, True))
        return out

    def loc_parser_for(self, cu):
        info = cu.dwarfinfo
        if info is self.dw:
            return self.loc_parser
        if id(info) not in self._per_info:
            self._per_info[id(info)] = (LocationParser(info.location_lists()), info.range_lists())
        return self._per_info[id(info)][0]

    def range_lists_for(self, cu):
        info = cu.dwarfinfo
        if info is self.dw:
            return self.range_lists
        self.loc_parser_for(cu)
        return self._per_info[id(info)][1]

    @staticmethod
    def skel(cu):
        return getattr(cu, '_rs_skel', None) or cu

    # --- addresses ---------------------------------------------------------
    @staticmethod
    def addr(cu, attr):
        # pyelftools already resolves DW_FORM_addrx* through .debug_addr
        return attr.value

    def cu_base(self, cu):
        top = cu.get_top_DIE()
        if 'DW_AT_low_pc' not in top.attributes and getattr(cu, '_rs_skel', None) is not None:
            top = cu._rs_skel.get_top_DIE()
            cu = cu._rs_skel
        a = top.attributes.get('DW_AT_low_pc')
        return self.addr(cu, a) if a else 0

    def ranges(self, die):
        """List of (lo, hi) address ranges covered by a DIE, or []."""
        cu, a = die.cu, die.attributes
        if 'DW_AT_low_pc' in a and 'DW_AT_high_pc' in a:
            lo = self.addr(cu, a['DW_AT_low_pc'])
            hp = a['DW_AT_high_pc']
            hi = self.addr(cu, hp) if hp.form.startswith('DW_FORM_addr') else lo + hp.value
            return [(lo, hi)]
        rl = self.range_lists_for(cu) if 'DW_AT_ranges' in a else None
        rcu, off_add = cu, 0
        if getattr(cu, '_rs_gnu', False):
            rl, rcu, off_add = self.range_lists, cu._rs_skel, cu._rs_ranges_base
        if 'DW_AT_ranges' in a and rl is not None:
            off = a['DW_AT_ranges'].value + off_add   # pyelftools resolves DW_FORM_rnglistx to a section offset
            out, base = [], self.cu_base(cu)
            for e in rl.get_range_list_at_offset(off, cu=rcu):
                if isinstance(e, RangeBaseEntry):
                    base = e.base_address
                elif isinstance(e, RangeEntry):
                    lo, hi = (e.begin_offset, e.end_offset) if e.is_absolute else \
                             (base + e.begin_offset, base + e.end_offset)
                    if hi > lo:
                        out.append((lo, hi))
            return out
        return []

    def scope_ranges(self, die):
        """Ranges of the nearest enclosing DIE that has code ranges."""
        d = die
        while d is not None:
            r = self.ranges(d)
            if r:
                return r
            d = d.get_parent()
        return []

    # --- names -------------------------------------------------------------
    @staticmethod
    def attr_via_origin(die, key):
        d, seen = die, 0
        while d is not None and seen < 8:
            if key in d.attributes:
                return d.attributes[key].value
            nxt = None
            for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
                if k in d.attributes:
                    nxt = d.get_DIE_from_attribute(k)
                    break
            d, seen = nxt, seen + 1
        return None

    def decl_file(self, die):
        """Full path of the file a DIE was declared in, following abstract_origin/specification. The file
        number belongs to the unit of the DIE that carries it: with LTO, concrete functions live in link-time
        units while their declarations stay in compile-time units with other file tables."""
        d, seen, last = die, 0, die
        while d is not None and seen < 8:
            if 'DW_AT_decl_file' in d.attributes:
                return self.file_name(d.cu, d.attributes['DW_AT_decl_file'].value)
            nxt = None
            for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
                if k in d.attributes:
                    nxt = d.get_DIE_from_attribute(k)
                    break
            last, d, seen = d, nxt, seen + 1
        # GCC gives a lambda's operator() no file; the closure type it is a member of has one
        par = last.get_parent() if last is not None else None
        if par is not None and par.tag in ('DW_TAG_structure_type', 'DW_TAG_class_type') and \
                'DW_AT_decl_file' in par.attributes:
            return self.file_name(par.cu, par.attributes['DW_AT_decl_file'].value)
        return None

    def name(self, die):
        v = self.attr_via_origin(die, 'DW_AT_name')
        return v.decode(errors='replace') if isinstance(v, bytes) else (v or '(unnamed)')

    def linkage_name(self, die):
        v = self.attr_via_origin(die, 'DW_AT_linkage_name') or \
            self.attr_via_origin(die, 'DW_AT_MIPS_linkage_name')
        return v.decode(errors='replace') if isinstance(v, bytes) else v

    # --- source files & lines ---------------------------------------------
    def _file_table(self, cu):
        key = (id(cu.dwarfinfo), cu.cu_offset)
        if key in self._files:
            return self._files[key]
        if getattr(cu, '_rs_skel', None) is not None:
            lp = None
            if cu.dwarfinfo.debug_line_sec is not None:
                try:
                    lp = cu.dwarfinfo._parse_line_program_at_offset(0, cu.structs)
                except Exception:
                    lp = None
            if lp is None:
                table = self._file_table(cu._rs_skel)
                self._files[key] = table
                return table
            cu_for_dir = cu._rs_skel
        else:
            lp = self.dw.line_program_for_CU(cu)
            cu_for_dir = cu
        table = {}
        if lp is not None:
            v5 = lp.header.version >= 5
            dirs = [d.decode(errors='replace') if isinstance(d, bytes) else d
                    for d in lp.header.include_directory]
            comp_dir = cu_for_dir.get_top_DIE().attributes.get('DW_AT_comp_dir')
            comp_dir = comp_dir.value.decode(errors='replace') if comp_dir else ''
            for i, fe in enumerate(lp.header.file_entry):
                name = fe.name.decode(errors='replace') if isinstance(fe.name, bytes) else fe.name
                di = fe.dir_index
                if v5:
                    d = dirs[di] if di < len(dirs) else ''
                else:
                    d = comp_dir if di == 0 else (dirs[di - 1] if di - 1 < len(dirs) else '')
                if d and not os.path.isabs(d) and comp_dir:
                    d = os.path.join(comp_dir, d)
                full = name if os.path.isabs(name) else os.path.join(d, name)
                table[i if v5 else i + 1] = full
        self._files[key] = table
        return table

    def file_name(self, cu, idx):
        return self._file_table(cu).get(idx)

    def _line_table(self, cu):
        cu = self.skel(cu)                   # the address -> line table lives with the skeleton
        if cu.cu_offset in self._lines:
            return self._lines[cu.cu_offset]
        rows = []
        lp = self.dw.line_program_for_CU(cu)
        if lp is not None:
            files = self._file_table(cu)
            for e in lp.get_entries():
                s = e.state
                if s is None or s.end_sequence:
                    continue
                rows.append((s.address, files.get(s.file, '?'), s.line))
        rows.sort(key=lambda r: r[0])
        table = ([r[0] for r in rows], rows)
        self._lines[cu.cu_offset] = table
        return table

    def line_at(self, cu, addr):
        """-> (full_path, line) for an address, or None."""
        keys, rows = self._line_table(cu)
        i = bisect.bisect_right(keys, addr) - 1
        if i < 0:
            return None
        _, f, ln = rows[i]
        return f, ln

    def src_str(self, cu, addr):
        r = self.line_at(cu, addr)
        return f'{os.path.basename(r[0])}:{r[1]}' if r else None

    substitutions = ()      # [(old_prefix, new_prefix)] like GDB's `set substitute-path`
    source_dirs = ()        # extra directories to look for a source file by name

    def local_path(self, path):
        """Where a source file recorded in the debug info can be read on this machine."""
        if not path:
            return None
        cands = [path]
        for old, new in self.substitutions:
            if path.startswith(old):
                cands.insert(0, new + path[len(old):])
        parts = path.replace('\\', '/').split('/')
        for d in self.source_dirs:
            for i in range(max(0, len(parts) - 4), len(parts)):       # try the last 1-4 path components
                cands.append(os.path.join(d, *parts[i:]))
        for c in cands:
            if os.path.isfile(c):
                return c
        return None

    def source_text(self, path, line):
        """The text of a source line, if the file is readable from here."""
        if path not in self._src_cache:
            lp = self.local_path(path)
            try:
                with open(lp, encoding='utf-8', errors='replace') as fh:
                    self._src_cache[path] = fh.read().splitlines()
            except (OSError, TypeError):
                self._src_cache[path] = None
        lines = self._src_cache[path]
        if lines and 0 < line <= len(lines):
            return lines[line - 1].rstrip()
        return None


class Frames:
    """CFA rules from .eh_frame / .debug_frame, to turn 'frame base + N' into 'rsp + M'."""

    def __init__(self, code_elf, dwarf_elf):
        self.fdes = []
        self.error = None
        entries = []
        # .eh_frame is only real in the binary that has the code (NOBITS in a .debug file). If that file's
        # DWARF cannot be read (zstd-compressed .debug_* sections), its decompressed copy has the same .eh_frame.
        for elf in (code_elf, dwarf_elf):
            try:
                eh = elf.get_section_by_name('.eh_frame')
                if eh is not None and eh['sh_type'] != 'SHT_NOBITS':
                    entries += elf.get_dwarf_info().EH_CFI_entries()
                    self.error = None
                    break
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
        try:
            df = dwarf_elf.get_section_by_name('.debug_frame')
            if df is not None and df['sh_type'] != 'SHT_NOBITS':
                entries += dwarf_elf.get_dwarf_info().CFI_entries()
        except Exception:
            pass
        for e in entries:
            if not isinstance(e, FDE):
                continue
            try:
                lo = e.header['initial_location']
                hi = lo + e.header['address_range']
                rows = [(r['pc'], r['cfa'].reg, r['cfa'].offset) for r in e.get_decoded().table
                        if r.get('cfa') is not None and r['cfa'].reg is not None]
                if rows:
                    self.fdes.append((lo, hi, rows))
            except Exception:
                continue
        self.fdes.sort(key=lambda t: t[0])
        self._los = [f[0] for f in self.fdes]

    def cfa(self, pc):
        """-> (regno, offset) such that CFA = reg + offset at pc, or None."""
        i = bisect.bisect_right(self._los, pc) - 1
        while i >= 0:
            lo, hi, rows = self.fdes[i]
            if lo <= pc < hi:
                j = bisect.bisect_right([r[0] for r in rows], pc) - 1
                if j >= 0:
                    return rows[j][1], rows[j][2]
                return None
            if hi <= pc and lo < pc - 0x100000:
                break
            i -= 1
        return None


def frame_base(cls, fdie):
    """Decode DW_AT_frame_base: ('cfa',) or ('reg', regno, off) or None."""
    a = fdie.attributes.get('DW_AT_frame_base')
    if a is None or not isinstance(a.value, list):
        return None
    try:
        ops = cls.parse(a.value)
    except Exception:
        return None
    if not ops:
        return None
    n = ops[0].op_name
    if n == 'DW_OP_call_frame_cfa':
        return ('cfa',)
    if n.startswith('DW_OP_reg') and n[9:].isdigit():
        return ('reg', int(n[9:]), 0)
    if n.startswith('DW_OP_breg') and n[10:].isdigit():
        return ('reg', int(n[10:]), ops[0].args[0])
    return None


# --------------------------------------------------------------------------
# Separate debug info (objcopy --only-keep-debug + --add-gnu-debuglink, or build-id)
# --------------------------------------------------------------------------
DEBUG_SECTIONS = ('.debug_info', '.zdebug_info')


def has_debug_info(elf):
    sec = next((elf.get_section_by_name(n) for n in DEBUG_SECTIONS if elf.get_section_by_name(n)), None)
    return sec is not None and sec['sh_type'] != 'SHT_NOBITS' and sec['sh_size'] > 0


def zstd_compressed(elf):
    """True if the debug sections use zstd compression, which pyelftools can't read."""
    for sec in elf.iter_sections():
        if sec.name.startswith('.debug_') and sec['sh_flags'] & 0x800:   # SHF_COMPRESSED
            elf.stream.seek(sec['sh_offset'])
            ch_type = int.from_bytes(elf.stream.read(4), 'little' if elf.little_endian else 'big')
            return ch_type == 2                                            # ELFCOMPRESS_ZSTD
    return False


def decompressed_copy(path):
    """Write a copy of `path` with decompressed debug sections (via objcopy); -> temp path."""
    objcopy = shutil.which('objcopy') or shutil.which('llvm-objcopy')
    if not objcopy:
        sys.exit(f'{path}: debug sections are zstd-compressed and objcopy was not found to decompress them')
    fd, tmp = tempfile.mkstemp(suffix='.debug')
    os.close(fd)
    r = subprocess.run([objcopy, '--decompress-debug-sections', path, tmp], capture_output=True, text=True)
    if r.returncode != 0:
        os.unlink(tmp)
        sys.exit(f'{path}: could not decompress zstd debug sections: {r.stderr.strip()}')
    return tmp


def _unlink_quietly(p):
    try:
        if p and os.path.exists(p):
            os.unlink(p)
    except OSError:
        pass   # e.g. Windows won't delete an open file; cleaned up in the finally block instead


def build_id(elf):
    for sec in elf.iter_sections():
        if sec['sh_type'] == 'SHT_NOTE':
            try:
                for note in sec.iter_notes():
                    if note['n_type'] == 'NT_GNU_BUILD_ID':
                        return note['n_desc']
            except Exception:
                continue
    return None


def debuglink(elf):
    """-> (file name, crc32) from .gnu_debuglink, or (None, None)."""
    sec = elf.get_section_by_name('.gnu_debuglink')
    if sec is None:
        return None, None
    data = sec.data()
    end = data.find(b'\0')
    if end <= 0:
        return None, None
    name = data[:end].decode(errors='replace')
    off = (end + 4) & ~3
    order = 'little' if elf.little_endian else 'big'
    crc = int.from_bytes(data[off:off + 4], order) if len(data) >= off + 4 else None
    return name, crc


def _file_crc(path):
    crc = 0
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xffffffff


def find_debug_file(path, elf, debug_dirs):
    """Find the separate debug file for `path` the way GDB does. -> (path or None, notes)."""
    notes = []
    dirs = list(debug_dirs) + ['/usr/lib/debug']
    bid = build_id(elf)
    real = os.path.realpath(path)
    bdir = os.path.dirname(real)
    if bid and len(bid) > 2:
        for d in dirs:
            c = os.path.join(d, '.build-id', bid[:2], bid[2:] + '.debug')
            if os.path.isfile(c):
                with open(c, 'rb') as fh:
                    if build_id(ELFFile(fh)) == bid:
                        return c, notes
                notes.append(f'{c}: build-id does not match, skipped')
    name, crc = debuglink(elf)
    if name:
        cands = [os.path.join(bdir, name), os.path.join(bdir, '.debug', name)]
        for d in dirs:
            cands += [os.path.join(d, bdir.lstrip('/'), name), os.path.join(d, name)]
        for c in cands:
            if not os.path.isfile(c) or os.path.realpath(c) == real:
                continue
            if crc is not None and _file_crc(c) != crc:
                notes.append(f'{c}: CRC does not match the debuglink, skipped (stale debug file?)')
                continue
            return c, notes
        notes.append(f'debuglink names "{name}": no matching file next to the binary, in .debug/, '
                     f'or under {", ".join(dirs)}')
    elif not bid:
        notes.append('no .gnu_debuglink or build-id to locate separate debug info')
    return None, notes


# --------------------------------------------------------------------------
# Variable analysis
# --------------------------------------------------------------------------
class VarInfo:
    def __init__(self, name, line, inl, is_param):
        self.name, self.line, self.inlined_from, self.is_param = name, line, inl, is_param
        self.entries = []          # (lo, hi, Loc); lo/hi None = whole scope
        self.size = None
        self.vector = None
        self.bytes = defaultdict(int)
        self.scope = []

    @property
    def status(self):
        k = {kk for kk, v in self.bytes.items() if v > 0}
        if REG in k and STACK in k:
            return 'SPILL'
        if STACK in k:
            return 'STACK'
        if REG in k:
            return 'REG'
        if MEM in k:
            return 'MEM'
        if VALUE in k:
            return 'VALUE'
        return 'GONE'

    def percentages(self):
        total = sum(self.bytes.values()) or 1
        return {k: 100 * self.bytes.get(k, 0) / total for k in KIND_ORDER if self.bytes.get(k, 0)}

    def breakdown(self):
        parts = []
        for k, pct in self.percentages().items():
            parts.append(color(f'{k} {pct:.0f}%' if pct >= 1 else f'{k} <1%', k))
        return '  '.join(parts)

    def _build_index(self):
        iv = []
        for i, (lo, hi, _) in enumerate(self.entries):
            if lo is None:
                iv += [(slo, shi, i) for slo, shi in self.scope]
            else:
                iv.append((lo, hi, i))
        iv.sort()
        pmax, m = [], -1
        for t in iv:
            m = max(m, t[1])
            pmax.append(m)
        self._iv, self._los, self._pmax = iv, [t[0] for t in iv], pmax
        self.span = (iv[0][0], pmax[-1]) if iv else (0, 0)

    def entry_at(self, addr):
        """Index of the first location entry covering addr, or -1 (binary search over sorted ranges)."""
        if getattr(self, '_iv', None) is None:
            self._build_index()
        if not self._iv or addr < self.span[0] or addr >= self.span[1]:
            return -1
        best = -1
        j = bisect.bisect_right(self._los, addr) - 1
        while j >= 0 and self._pmax[j] > addr:
            lo, hi, i = self._iv[j]
            if lo <= addr < hi and (best < 0 or i < best):
                best = i
            j -= 1
        return best


def type_size(die):
    """Byte size of a variable's type (arrays multiplied out), or None."""
    d, seen = die, 0
    while d is not None and 'DW_AT_type' not in d.attributes and seen < 8:
        nxt = None
        for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
            if k in d.attributes:
                nxt = d.get_DIE_from_attribute(k)
                break
        d, seen = nxt, seen + 1
    if d is None or 'DW_AT_type' not in d.attributes:
        return None
    try:
        t, mult = d.get_DIE_from_attribute('DW_AT_type'), 1
        for _ in range(24):
            if t.tag == 'DW_TAG_array_type':
                for sub in t.iter_children():
                    if sub.tag == 'DW_TAG_subrange_type':
                        a = sub.attributes
                        if 'DW_AT_count' in a:
                            mult *= a['DW_AT_count'].value
                        elif 'DW_AT_upper_bound' in a:
                            mult *= a['DW_AT_upper_bound'].value + 1
                        else:
                            return None
            elif 'DW_AT_byte_size' in t.attributes:
                return mult * t.attributes['DW_AT_byte_size'].value
            if 'DW_AT_type' not in t.attributes:
                return None
            t = t.get_DIE_from_attribute('DW_AT_type')
    except Exception:
        return None
    return None


def vector_type(die):
    """For a SIMD vector variable (__m256, a GCC vector_size type, ...): (type name, lanes, element
    type name, byte size); else None."""
    d, seen = die, 0
    while d is not None and 'DW_AT_type' not in d.attributes and seen < 8:
        nxt = None
        for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
            if k in d.attributes:
                nxt = d.get_DIE_from_attribute(k)
                break
        d, seen = nxt, seen + 1
    if d is None or 'DW_AT_type' not in d.attributes:
        return None
    try:
        t, tname = d.get_DIE_from_attribute('DW_AT_type'), None
        for _ in range(12):
            if t.tag == 'DW_TAG_typedef' and tname is None and 'DW_AT_name' in t.attributes:
                tname = t.attributes['DW_AT_name'].value.decode(errors='replace')
            if t.tag == 'DW_TAG_array_type':
                if 'DW_AT_GNU_vector' not in t.attributes:
                    return None
                lanes = None
                for sub in t.iter_children():
                    a = sub.attributes
                    if sub.tag == 'DW_TAG_subrange_type':
                        lanes = a['DW_AT_count'].value if 'DW_AT_count' in a else \
                            (a['DW_AT_upper_bound'].value + 1 if 'DW_AT_upper_bound' in a else None)
                e = t.get_DIE_from_attribute('DW_AT_type') if 'DW_AT_type' in t.attributes else None
                while e is not None and e.tag in ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type') \
                        and 'DW_AT_type' in e.attributes:
                    e = e.get_DIE_from_attribute('DW_AT_type')
                ename = e.attributes['DW_AT_name'].value.decode(errors='replace') \
                    if e is not None and 'DW_AT_name' in e.attributes else '?'
                esz = e.attributes['DW_AT_byte_size'].value if e is not None and 'DW_AT_byte_size' in e.attributes else 0
                return (tname, lanes, ename, (lanes or 0) * esz)
            if t.tag not in ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type') or \
                    'DW_AT_type' not in t.attributes:
                return None
            t = t.get_DIE_from_attribute('DW_AT_type')
    except Exception:
        return None
    return None


def _peel(t):
    while t is not None and t.tag in ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type') \
            and 'DW_AT_type' in t.attributes:
        t = t.get_DIE_from_attribute('DW_AT_type')
    return t


def array_shape(die):
    """For an array variable (T x[N], std::array<T, N>): (N, element bytes, element type name, element is a
    SIMD vector); else None. Multi-dimensional arrays count all elements."""
    try:
        t = _type_of(die)
        if t is None:
            return None
        for _ in range(12):
            if t.tag == 'DW_TAG_typedef' and 'DW_AT_type' in t.attributes:
                t = t.get_DIE_from_attribute('DW_AT_type')
            elif t.tag in ('DW_TAG_const_type', 'DW_TAG_volatile_type') and 'DW_AT_type' in t.attributes:
                t = t.get_DIE_from_attribute('DW_AT_type')
            else:
                break
        if t.tag in ('DW_TAG_structure_type', 'DW_TAG_class_type'):     # std::array: one member, _M_elems
            mem = [c for c in t.iter_children() if c.tag == 'DW_TAG_member']
            if len(mem) != 1 or 'DW_AT_type' not in mem[0].attributes:
                return None
            t = _peel(mem[0].get_DIE_from_attribute('DW_AT_type'))
        if t is None or t.tag != 'DW_TAG_array_type' or 'DW_AT_GNU_vector' in t.attributes:
            return None
        n = 1
        for sub in t.iter_children():
            if sub.tag == 'DW_TAG_subrange_type':
                a = sub.attributes
                c = a['DW_AT_count'].value if 'DW_AT_count' in a else \
                    (a['DW_AT_upper_bound'].value + 1 if 'DW_AT_upper_bound' in a else None)
                if not isinstance(c, int):
                    return None
                n *= c
        e = t.get_DIE_from_attribute('DW_AT_type')
        ename = None
        while e is not None and e.tag in ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type'):
            if ename is None and e.tag == 'DW_TAG_typedef' and 'DW_AT_name' in e.attributes:
                ename = e.attributes['DW_AT_name'].value.decode(errors='replace')
            e = e.get_DIE_from_attribute('DW_AT_type') if 'DW_AT_type' in e.attributes else None
        if e is None:
            return None
        isvec = e.tag == 'DW_TAG_array_type' and 'DW_AT_GNU_vector' in e.attributes
        esz = e.attributes['DW_AT_byte_size'].value if 'DW_AT_byte_size' in e.attributes else None
        if esz is None and isvec:
            base = _peel(e.get_DIE_from_attribute('DW_AT_type'))
            lanes = 0
            for sub in e.iter_children():
                if sub.tag == 'DW_TAG_subrange_type':
                    a = sub.attributes
                    lanes = a['DW_AT_count'].value if 'DW_AT_count' in a else a.get('DW_AT_upper_bound').value + 1
            esz = lanes * base.attributes['DW_AT_byte_size'].value
        if ename is None and isvec:
            base = _peel(e.get_DIE_from_attribute('DW_AT_type'))
            bn = base.attributes['DW_AT_name'].value.decode(errors='replace') if 'DW_AT_name' in base.attributes else '?'
            lanes = esz // max(1, base.attributes.get('DW_AT_byte_size').value if 'DW_AT_byte_size' in base.attributes else 1)
            ename = _VEC_TYPE_NAMES.get((re.sub(r'^(?:unsigned |signed )?(long long|float|double)(?: int)?$', r'\1', bn), lanes),
                                        f'{bn} x {lanes}')
        if ename is None:
            ename = e.attributes['DW_AT_name'].value.decode(errors='replace') if 'DW_AT_name' in e.attributes else '?'
        return (n, esz, ename, isvec) if n >= 2 and esz else None
    except Exception:
        return None


def vec_reg(name, size):
    """DWARF names only xmm registers; a 32/64-byte vector in one is really in ymm/zmm."""
    m = re.fullmatch(r'xmm(\d+)', name or '')
    if m and size:
        return ('zmm' if size >= 64 else 'ymm' if size >= 32 else 'xmm') + m.group(1)
    return name


def analyze_var(dw, cls, die, scope_die, inlined_from):
    info = _analyze_var(dw, cls, die, scope_die, inlined_from)
    if info.vector and (info.size or 0) >= 32:       # name ymm/zmm, not the xmm DWARF calls them
        info.entries = [(lo, hi, Loc(l.kind, vec_reg(l.desc, info.size), l.targets) if l is not None and
                         l.kind == REG and re.fullmatch(r'xmm\d+', l.desc) else l) for lo, hi, l in info.entries]
    return info


def _analyze_var(dw, cls, die, scope_die, inlined_from):
    cu = die.cu
    info = VarInfo(dw.name(die), dw.attr_via_origin(die, 'DW_AT_decl_line'), inlined_from,
                   die.tag == 'DW_TAG_formal_parameter')
    scope = dw.scope_ranges(scope_die)
    info.scope = scope
    info.size = type_size(die)
    info.vector = vector_type(die)
    scope_size = sum(hi - lo for lo, hi in scope)

    attr = die.attributes.get('DW_AT_location')
    if attr is None:
        if 'DW_AT_const_value' in die.attributes:
            info.entries.append((None, None, Loc(VALUE, 'constant (folded away)', [])))
            info.bytes[VALUE] = scope_size or 1
        else:
            info.entries.append((None, None, Loc(GONE, 'optimized out', [])))
            info.bytes[GONE] = scope_size or 1
        return info

    loc = dw.parse_location(attr, die)
    if isinstance(loc, LocationExpr):
        l = cls.classify(cls.parse(loc.loc_expr))
        info.entries.append((None, None, l))
        info.bytes[l.kind] = scope_size or 1
        return info

    base = dw.cu_base(cu)
    covered, span_lo, span_hi = 0, None, None
    for e in loc:
        if isinstance(e, BaseAddressEntry):
            base = e.base_address
            continue
        if not isinstance(e, LocationEntry):
            continue  # view pairs etc.
        if e.begin_offset == -1:      # DW_LLE_default_location
            lo, hi = None, None
        elif e.is_absolute:
            lo, hi = e.begin_offset, e.end_offset
        else:
            lo, hi = base + e.begin_offset, base + e.end_offset
        l = cls.classify(cls.parse(e.loc_expr))
        if lo is not None and hi is not None and hi - lo > 0x1000000 and scope:
            # an absurd range (a -1 length in GCC's split DWARF 4, a broken list) must not turn into gigabytes of
            # "gone" or of register: clip it to the variable's scope
            slo, shi = min(a for a, _ in scope), max(b for _, b in scope)
            lo, hi = max(lo, slo), min(hi, shi)
            if hi <= lo:
                continue
        info.entries.append((lo, hi, l))
        if lo is not None and hi > lo:
            info.bytes[l.kind] += hi - lo
            covered += hi - lo
            span_lo = lo if span_lo is None else min(span_lo, lo)
            span_hi = hi if span_hi is None else max(span_hi, hi)
    # Percentages are measured over the variable's live span (first to last described
    # address, within its scope), so code before it is assigned / after its last use doesn't
    # count as "optimized out". Holes inside the span do.
    if span_lo is None:
        info.bytes[GONE] = 1
    else:
        if scope:
            span = sum(max(0, min(hi, span_hi) - max(lo, span_lo)) for lo, hi in scope)
        else:
            span = span_hi - span_lo
        if span > covered:
            info.bytes[GONE] += span - covered
    # lo=None (default location) first so it acts as fallback only after specific ranges
    info.entries.sort(key=lambda t: (t[0] is None, t[0] or 0))
    return info


def walk_vars(dw, die, inline_chain):
    """Yield (var_die, scope_die, inline_chain) for all locals/params under a function."""
    for child in die.iter_children():
        tag = child.tag
        if tag in ('DW_TAG_variable', 'DW_TAG_formal_parameter'):
            yield child, die, inline_chain
        elif tag == 'DW_TAG_lexical_block':
            yield from walk_vars(dw, child, inline_chain)
        elif tag == 'DW_TAG_inlined_subroutine':
            yield from walk_vars(dw, child, inline_chain + [child])


def demangle_all(names):
    names = [n for n in set(names) if n]
    exe = shutil.which('c++filt') or shutil.which('llvm-cxxfilt')
    if not names or not exe:
        return {}
    try:
        out = subprocess.run([exe], input='\n'.join(names), capture_output=True,
                             text=True, timeout=30).stdout.splitlines()
        return {n: pretty_vector_types(o) for n, o in zip(names, out)} if len(out) == len(names) else {}
    except Exception:
        return {}


_VEC_TYPE_NAMES = {('long long', 2): '__m128i', ('long long', 4): '__m256i', ('long long', 8): '__m512i',
                   ('float', 4): '__m128', ('float', 8): '__m256', ('float', 16): '__m512',
                   ('double', 2): '__m128d', ('double', 4): '__m256d', ('double', 8): '__m512d'}


def pretty_vector_types(name):
    """c++filt spells __m256i as `long long __vector(4)`: use the intrinsic type names."""
    return re.sub(r'(long long|float|double) __vector\((\d+)\)',
                  lambda m: _VEC_TYPE_NAMES.get((m.group(1), int(m.group(2))), m.group(0)), name)


SYSTEM_PREFIXES = ('/usr/', '/opt/', '/Library/', '/Applications/Xcode')


def is_system(path):
    return bool(path) and path.startswith(SYSTEM_PREFIXES)


def user_inline(dw, fdie):
    """The outermost inlined call of non-system code inside a (system) function, or None."""
    todo = [fdie]
    while todo:
        nxt = []
        for d in todo:
            for c in d.iter_children():
                if c.tag == 'DW_TAG_inlined_subroutine':
                    p = dw.decl_file(c)
                    if p and not is_system(p):
                        return c
                    nxt.append(c)
                elif c.tag == 'DW_TAG_lexical_block':
                    nxt.append(c)
        todo = nxt
    return None


def inlined_names(dw, fdie):
    """Names of all functions inlined anywhere into fdie."""
    out, todo = set(), [fdie]
    while todo:
        d = todo.pop()
        for c in d.iter_children():
            if c.tag == 'DW_TAG_inlined_subroutine':
                out.add(dw.name(c))
                todo.append(c)
            elif c.tag == 'DW_TAG_lexical_block':
                todo.append(c)
    return out


def strip_templates(name):
    """std::thread::_State_impl<...>::_M_run() -> std::thread::_State_impl::_M_run()"""
    out, depth = [], 0
    for ch in name:
        if ch == '<':
            depth += 1
        elif ch == '>' and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return ''.join(out)


def collect_functions(dw, include_system):
    funcs = []
    for cu in dw.iter_CUs():
        for die in cu.get_top_DIE().iter_children():
            stack = [die]
            while stack:   # functions can sit inside namespaces / classes
                d = stack.pop()
                if d.tag == 'DW_TAG_subprogram':
                    r = dw.ranges(d)
                    if r:  # concrete code, not just a declaration / abstract instance
                        path = dw.decl_file(d)
                        if include_system or not is_system(path):
                            funcs.append((d, r, path))
                        else:
                            # library code that runs your code: std::thread/std::function/algorithm bodies with
                            # a lambda or functor of yours inlined. Kept, under your code's file.
                            u = user_inline(dw, d)
                            if u is not None:
                                funcs.append((d, r, dw.decl_file(u)))
                if d.tag in ('DW_TAG_namespace', 'DW_TAG_class_type', 'DW_TAG_structure_type',
                             'DW_TAG_union_type'):
                    stack.extend(d.iter_children())
    return funcs


# --------------------------------------------------------------------------
# Disassembly
# --------------------------------------------------------------------------
def make_disassembler(elf):
    try:
        import capstone as cs
    except ImportError:
        sys.exit("--asm/--html need capstone:  pip install capstone")
    m = elf['e_machine']
    a64 = getattr(cs, 'CS_ARCH_AARCH64', None) or getattr(cs, 'CS_ARCH_ARM64')
    table = {
        'EM_X86_64': (cs.CS_ARCH_X86, cs.CS_MODE_64),
        'EM_386': (cs.CS_ARCH_X86, cs.CS_MODE_32),
        'EM_AARCH64': (a64, cs.CS_MODE_ARM),
        'EM_ARM': (cs.CS_ARCH_ARM, cs.CS_MODE_ARM),
        'EM_RISCV': (cs.CS_ARCH_RISCV, cs.CS_MODE_RISCV64 | cs.CS_MODE_RISCVC),
    }
    if m not in table:
        sys.exit(f'--asm/--html: unsupported architecture {m}')
    return cs.Cs(*table[m])


def code_bytes(elf, lo, hi):
    rel = elf['e_type'] == 'ET_REL'
    for sec in elf.iter_sections():
        if not sec['sh_flags'] & 0x4:   # SHF_EXECINSTR
            continue
        if rel and sec.name != '.text':
            continue
        start = sec['sh_addr']
        if start <= lo and hi <= start + sec['sh_size']:
            return sec.data()[lo - start:hi - start]
    return b''


def print_asm(dw, md, func_die, ranges, vars_):
    events = defaultdict(list)
    for v in vars_:
        label = v.name if not v.inlined_from else f'{v.name}@{v.inlined_from}'
        starts = {lo for lo, _, _ in v.entries if lo is not None}
        for lo, hi, loc in v.entries:
            if lo is None:
                continue
            events[lo].append(color(f'{label} -> {loc.desc}', loc.kind))
            if hi not in starts:
                events[hi].append(color(f'{label} -> (no location)', GONE))
    for v in vars_:
        for lo, _, loc in v.entries:
            if lo is None:
                print(color(f'    ; {v.name}: {loc.desc} for its whole scope', loc.kind))
    last_line = None
    for lo, hi in sorted(ranges):
        code = code_bytes(dw.elf, lo, hi)
        if not code:
            print(color(f'    ; (no code bytes found for 0x{lo:x}-0x{hi:x})', 'dim'))
            continue
        for insn in md.disasm(code, lo):
            src = dw.src_str(func_die.cu, insn.address)
            if src and src != last_line and not src.endswith(':0'):
                print(color(f'  // {src}', 'dim'))
                last_line = src
            for ev in events.get(insn.address, []):
                print(f'{"":22}; {ev}')
            print(f'    0x{insn.address:x}:  {insn.mnemonic:<8} {insn.op_str}')
            # Changes that start mid-instruction (GCC uses call_end-1 for "after this call")
            for a in range(insn.address + 1, insn.address + insn.size):
                for ev in events.get(a, []):
                    print(f'{"":22}; {ev}  (after this instruction)')


# ==========================================================================
# Symbols: function names, PLT stubs, GOT slots, sections (for call targets, perf, cold parts)
# ==========================================================================
class Symbols:
    def __init__(self, code_elf, dwarf_elf):
        self.by_addr = {}           # address -> mangled name (functions)
        self.by_name = {}           # mangled name -> address
        self.sizes = {}             # address -> size
        self.got = {}               # GOT slot address -> symbol name (for call [rip+x] with -fno-plt)
        self.sections = []          # (lo, hi, name) for executable sections
        for elf in {id(code_elf): code_elf, id(dwarf_elf): dwarf_elf}.values():
            for secname in ('.symtab', '.dynsym'):
                sec = elf.get_section_by_name(secname)
                if sec is None or sec['sh_type'] == 'SHT_NOBITS':
                    continue
                try:
                    for sym in sec.iter_symbols():
                        if sym['st_info']['type'] != 'STT_FUNC' or not sym['st_value'] or not sym.name:
                            continue
                        a = sym['st_value']
                        self.by_addr.setdefault(a, sym.name)
                        self.by_name.setdefault(sym.name, a)
                        if sym['st_size']:
                            self.sizes.setdefault(a, sym['st_size'])
                except Exception:
                    continue
        for sec in code_elf.iter_sections():
            if sec['sh_flags'] & 0x4 and sec['sh_addr']:
                self.sections.append((sec['sh_addr'], sec['sh_addr'] + sec['sh_size'], sec.name))
        self._plt(code_elf)
        self._sorted = sorted(self.by_addr)

    def _plt(self, elf):
        try:
            rela = elf.get_section_by_name('.rela.plt')
            if rela is not None and elf['e_machine'] == 'EM_X86_64':
                dynsym = elf.get_section(rela['sh_link'])
                names = [dynsym.get_symbol(r['r_info_sym']).name for r in rela.iter_relocations()]
                psec = elf.get_section_by_name('.plt.sec')
                if psec is not None:
                    base, first = psec['sh_addr'], 0
                else:
                    psec = elf.get_section_by_name('.plt')
                    base, first = (psec['sh_addr'], 1) if psec is not None else (None, 0)
                if base is not None:
                    for i, n in enumerate(names):
                        a = base + 16 * (i + first)
                        self.by_addr[a] = n + '@plt'
                        self.by_name.setdefault(n + '@plt', a)
                        self.sizes.setdefault(a, 16)
            for secname in ('.rela.dyn', '.rela.plt'):
                sec = elf.get_section_by_name(secname)
                if sec is None:
                    continue
                dynsym = elf.get_section(sec['sh_link'])
                for r in sec.iter_relocations():
                    if r['r_info_sym']:
                        n = dynsym.get_symbol(r['r_info_sym']).name
                        if n:
                            self.got.setdefault(r['r_offset'], n)
        except Exception:
            pass

    def name_at(self, addr):
        return self.by_addr.get(addr)

    def containing(self, addr):
        i = bisect.bisect_right(self._sorted, addr) - 1
        if i < 0:
            return None, 0
        a = self._sorted[i]
        size = self.sizes.get(a)
        if size and addr >= a + size:
            return None, 0
        return self.by_addr[a], addr - a

    def section_of(self, addr):
        for lo, hi, n in self.sections:
            if lo <= addr < hi:
                return n
        return None


_DEMANGLE_CACHE = {}


def demangle(names):
    """Batch-demangle into a shared cache; -> function name -> pretty name."""
    todo = [n for n in set(names) if n and n not in _DEMANGLE_CACHE]
    if todo:
        _DEMANGLE_CACHE.update({n: n for n in todo})
        _DEMANGLE_CACHE.update(demangle_all(todo))
    return lambda n: _DEMANGLE_CACHE.get(n, n) if n else n


# ==========================================================================
# Instruction operands
# ==========================================================================
_SIZES = {'byte': 1, 'word': 2, 'dword': 4, 'qword': 8, 'xmmword': 16, 'ymmword': 32,
          'zmmword': 64, 'tbyte': 10, 'fword': 6}
_X86_MEMOP = re.compile(r'(?:(byte|word|dword|qword|xmmword|ymmword|zmmword|tbyte|fword) ptr )?'
                        r'(?:([a-z]s):)?\[([^\]]*)\]')
_ARM_MEMOP = re.compile(r'\[([a-z0-9]+)(?:, #(-?(?:0x[0-9a-f]+|\d+)))?\](!)?')
_NUM = re.compile(r'-?(?:0x[0-9a-f]+|\d+)')
X86_READ_DEST = ('cmp', 'test', 'bt', 'push', 'ucomis', 'comis', 'ptest', 'vptest', 'vucomis', 'vcomis')
X86_RMW = ('add', 'sub', 'and', 'or', 'xor', 'adc', 'sbb', 'inc', 'dec', 'neg', 'not', 'shl', 'shr', 'sar',
           'sal', 'rol', 'ror', 'rcl', 'rcr', 'lock', 'xchg', 'xadd', 'cmpxchg', 'bts', 'btr', 'btc')
NO_MEM_ACCESS = ('lea', 'nop', 'prefetch', 'endbr', 'clflush', 'clwb', 'adr')
_ARM_RW = {'w': 4, 's': 4, 'x': 8, 'd': 8, 'q': 16, 'b': 1, 'h': 2, 'v': 16}


class MemOp:
    __slots__ = ('start', 'end', 'base', 'index', 'disp', 'width', 'seg', 'write', 'read', 'cfa', 'cfa_idx')

    def __init__(self, **kw):
        self.cfa = None
        self.cfa_idx = None      # indexed access ([rbp + rdi*4]): CFA offset of the base, index unknown
        for k, v in kw.items():
            setattr(self, k, v)


def parse_memops(machine, mn, ops):
    out = []
    if machine in ('EM_X86_64', 'EM_386'):
        first_end = len(ops.split(', ', 1)[0])
        none = mn.startswith(NO_MEM_ACCESS)
        for m in _X86_MEMOP.finditer(ops):
            size, seg, inner = m.groups()
            base = index = None
            disp, sign = 0, 1
            for tok in re.split(r' ([+-]) ', inner.strip()):
                if tok == '+':
                    sign = 1
                elif tok == '-':
                    sign = -1
                elif '*' in tok:
                    index = tok.split('*')[0]
                elif _NUM.fullmatch(tok):
                    disp += sign * int(tok, 0)
                elif base is None:
                    base = tok
                else:
                    index = tok
            is_dest = m.start() < first_end
            write = (not none) and is_dest and not mn.startswith(X86_READ_DEST)
            read = (not none) and (not is_dest or mn.startswith(X86_RMW) or mn.startswith(X86_READ_DEST))
            if mn.startswith(('mov', 'vmov', 'stos', 'set', 'cmov')) and is_dest:
                read = False
            out.append(MemOp(start=m.start(), end=m.end(), base=base, index=index, disp=disp,
                             width=_SIZES.get(size), seg=seg, write=write, read=read))
    elif machine in ('EM_AARCH64', 'EM_ARM'):
        first = ops.split(',', 1)[0].strip()
        width = _ARM_RW.get(first[:1]) if first else None
        if width and mn.startswith(('ldp', 'stp')):
            width *= 2
        for m in _ARM_MEMOP.finditer(ops):
            out.append(MemOp(start=m.start(), end=m.end(), base=m.group(1), index=None,
                             disp=int(m.group(2), 0) if m.group(2) else 0, width=width, seg=None,
                             write=mn.startswith('st'), read=mn.startswith('ld')))
    return out


# ==========================================================================
# Control flow: basic blocks, dominators, natural loops
# ==========================================================================
class CFG:
    """Instruction- and block-level control flow graph of one function."""

    def __init__(self, objs, blk_of, machine, fam):
        import capstone as cs
        n = len(objs)
        self.n = n
        index = {o.address: k for k, o in enumerate(objs)}
        clobber = CALL_CLOBBERS.get(machine, set())
        self.succ, self.writes, self.kind, self.target = [], [], [], []
        for k, o in enumerate(objs):
            try:
                w = {fam.get(o.reg_name(r), o.reg_name(r)) for r in o.regs_access()[1]}
            except Exception:
                w = None
            nxt = [k + 1] if k + 1 < n and blk_of[k + 1] == blk_of[k] else []
            hexes = re.findall(r'0x[0-9a-f]+', o.op_str)
            direct = bool(hexes) and '[' not in o.op_str and len(o.op_str.split(',')) <= 2 and \
                re.fullmatch(r'(?:[a-z0-9]+, )?#?0x[0-9a-f]+', o.op_str.strip()) is not None
            tgt = int(hexes[-1], 16) if direct else None
            if o.group(cs.CS_GRP_CALL):
                kind = 'call' if direct else 'icall'
                if w is not None:
                    w |= clobber
                s = nxt
            elif o.group(cs.CS_GRP_RET) or o.group(cs.CS_GRP_IRET):
                kind, s = 'ret', []
            elif o.group(cs.CS_GRP_JUMP):
                cond = o.mnemonic not in UNCOND_JUMPS
                kind = ('cjump' if cond else 'jump') if direct else 'ijump'
                s = ([index[tgt]] if tgt in index else []) + (nxt if cond else [])
            else:
                kind, s = None, nxt
            self.succ.append(s)
            self.writes.append(w)
            self.kind.append(kind)
            self.target.append(tgt)
        self.preds = [[] for _ in range(n)]
        for k, ss in enumerate(self.succ):
            for t in ss:
                self.preds[t].append(k)
        # basic blocks
        leaders = {0} if n else set()
        for k in range(n):
            if k and blk_of[k] != blk_of[k - 1]:
                leaders.add(k)
            if self.kind[k] in ('jump', 'cjump', 'ijump', 'ret'):
                if k + 1 < n:
                    leaders.add(k + 1)
                for t in self.succ[k]:
                    leaders.add(t)
        starts = sorted(leaders)
        self.blocks = [(s, (starts[i + 1] if i + 1 < len(starts) else n) - 1) for i, s in enumerate(starts)]
        self.block_of = [0] * n
        for b, (s, e) in enumerate(self.blocks):
            for k in range(s, e + 1):
                self.block_of[k] = b
        self.bsucc = [sorted({self.block_of[t] for t in self.succ[e]}) for s, e in self.blocks]
        self.bpred = [[] for _ in self.blocks]
        for b, ss in enumerate(self.bsucc):
            for t in ss:
                self.bpred[t].append(b)
        self._loops()

    def _dominators(self):
        nb = len(self.blocks)
        order, seen, stack = [], set(), [(0, iter(self.bsucc[0]))] if nb else []
        if nb:
            seen.add(0)
        while stack:
            b, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                order.append(b)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(self.bsucc[nxt])))
        rpo = order[::-1]
        pos = {b: i for i, b in enumerate(rpo)}
        idom = {0: 0} if nb else {}

        def intersect(a, b):
            while a != b:
                while pos[a] > pos[b]:
                    a = idom[a]
                while pos[b] > pos[a]:
                    b = idom[b]
            return a
        changed = True
        while changed:
            changed = False
            for b in rpo[1:]:
                ps = [p for p in self.bpred[b] if p in idom]
                if not ps:
                    continue
                new = ps[0]
                for p in ps[1:]:
                    new = intersect(p, new)
                if idom.get(b) != new:
                    idom[b] = new
                    changed = True
        return idom, pos

    def dominates(self, a, b, idom):
        while True:
            if a == b:
                return True
            if b == 0 or b not in idom or idom[b] == b:
                return a == b
            b = idom[b]

    def _loops(self):
        idom, pos = self._dominators()
        bodies = {}
        for b in range(len(self.blocks)):
            if b not in idom:
                continue
            for h in self.bsucc[b]:
                if h not in idom:
                    continue
                if self.dominates(h, b, idom):
                    body = {h, b}
                    work = [b] if b != h else []        # a self-loop's body is just its block
                    while work:
                        x = work.pop()
                        for p in self.bpred[x]:
                            if p not in body and p in idom:
                                body.add(p)
                                work.append(p)
                    bodies.setdefault(h, set()).update(body)
                elif pos.get(h, 1 << 30) <= pos.get(b, -1):
                    # retreating edge into a non-dominating block: irreducible; approximate by address
                    lo, hi = self.blocks[h][0], self.blocks[b][1]
                    body = {x for x, (s, e) in enumerate(self.blocks) if lo <= s and e <= hi}
                    bodies.setdefault(h, set()).update(body | {h, b})
        loops = [{'header': h, 'blocks': bs} for h, bs in bodies.items()]
        loops.sort(key=lambda L: len(L['blocks']))
        for i, L in enumerate(loops):
            L['parent'] = None
            for j in range(i + 1, len(loops)):
                if L['blocks'] < loops[j]['blocks'] or (L['blocks'] <= loops[j]['blocks'] and L['header'] != loops[j]['header']):
                    L['parent'] = j
                    break
        for L in loops:
            d, p = 1, L['parent']
            while p is not None:
                d += 1
                p = loops[p]['parent']
            L['depth'] = d
            L['inner'] = not any(M['parent'] is not None and loops[M['parent']] is L for M in loops)
        self.loops = loops
        self.depth = [0] * self.n
        self.loop_of = [None] * self.n     # innermost loop index per instruction
        for li in sorted(range(len(loops)), key=lambda i: loops[i]['depth']):
            for b in loops[li]['blocks']:
                s, e = self.blocks[b]
                for k in range(s, e + 1):
                    if loops[li]['depth'] >= self.depth[k]:
                        self.depth[k] = loops[li]['depth']
                        self.loop_of[k] = li

    def insns_of_loop(self, li):
        out = []
        for b in sorted(self.loops[li]['blocks']):
            s, e = self.blocks[b]
            out.extend(range(s, e + 1))
        return out


def must_dataflow(cfg, entry, transfer):
    """Forward must-analysis over the instruction CFG. Facts are dicts; meet keeps entries that
    are equal on every incoming path. -> IN facts per instruction (None if unreachable)."""
    n = cfg.n
    IN, OUT = [None] * n, [None] * n
    work = list(range(n))
    inq = [True] * n
    while work:
        k = work.pop(0)
        inq[k] = False
        if k == 0:
            cur = dict(entry)
        else:
            ins = [OUT[p] for p in cfg.preds[k] if OUT[p] is not None]
            if not ins:
                continue        # not reached (yet), or only via indirect jumps / landing pads: no facts flow
            else:
                cur = dict(ins[0])
                for o in ins[1:]:
                    cur = {r: c for r, c in cur.items() if o.get(r, _MISSING) == c}
        out = transfer(k, cur)
        if IN[k] != cur or OUT[k] != out:
            IN[k], OUT[k] = cur, out
            for s in cfg.succ[k]:
                if not inq[s]:
                    inq[s] = True
                    work.append(s)
    return IN


_MISSING = object()


# ==========================================================================
# Stack addresses: every stack memory operand as an offset from the CFA
# ==========================================================================
ASP_BASE = 1 << 40        # symbolic anchor: the stack pointer right after `and rsp, -N` (stack realignment)
ASP_HALF = 1 << 39


def is_local_slot(c):
    """A stack offset inside this function's frame: below the CFA, or in a realigned area."""
    return c is not None and (c < 0 or c >= ASP_HALF)


SP_NAME = {'EM_X86_64': 'rsp', 'EM_386': 'esp', 'EM_AARCH64': 'sp', 'EM_ARM': 'sp', 'EM_RISCV': 'x2'}
ENTRY_SP = {'EM_X86_64': -8, 'EM_386': -4, 'EM_AARCH64': 0, 'EM_ARM': 0, 'EM_RISCV': 0}


class StackModel:
    """Resolves registers to 'CFA + c' at each instruction, from the unwind info plus a dataflow
    over lea/mov/add/sub/push/pop. Then every stack memory operand gets a CFA offset, so the same
    slot matches no matter which register (rsp, rbp, a lea'd pointer) the code uses to reach it."""

    def __init__(self, machine, regnames, fam, frames, cfg, objs, memops):
        self.machine, self.fam, self.frames, self.objs = machine, fam, frames, objs
        self.regnames = regnames
        self.sp = SP_NAME.get(machine, 'sp')
        x86 = machine in ('EM_X86_64', 'EM_386')
        word = 8 if machine != 'EM_386' else 4
        cfi_cache = {}

        def cfi(pc):
            if pc not in cfi_cache:
                c = frames.cfa(pc) if frames else None
                cfi_cache[pc] = (regnames.get(c[0], f'reg{c[0]}'), c[1]) if c else None
            return cfi_cache[pc]
        self.cfi = cfi

        def base_c(reg, pc, facts):
            f = fam.get(reg, reg)
            c = cfi(pc)
            if c and fam.get(c[0], c[0]) == f:
                return -c[1]
            return facts.get(f)

        def transfer(k, facts):
            o = objs[k]
            mn, ops = o.mnemonic, o.op_str
            out = dict(facts)
            parts = [p.strip() for p in ops.split(', ')] if ops else []
            dst = fam.get(parts[0]) if parts else None
            handled = set()
            if x86:
                if mn == 'push':
                    if self.sp in out:
                        out[self.sp] -= word
                    handled.add(self.sp)
                elif mn == 'pop':
                    if self.sp in out:
                        out[self.sp] += word
                    handled.add(self.sp)
                elif mn == 'lea' and dst and memops[k] and memops[k][0].index is None and memops[k][0].base:
                    c = base_c(memops[k][0].base, o.address, facts)
                    if c is not None:
                        out[dst] = c + memops[k][0].disp
                        handled.add(dst)
                elif mn == 'mov' and dst and len(parts) == 2 and fam.get(parts[1]) and \
                        parts[1] in (fam.get(parts[1]),) and parts[0] in (dst,):
                    c = base_c(parts[1], o.address, facts)
                    if c is not None:
                        out[dst] = c
                        handled.add(dst)
                elif mn in ('add', 'sub') and dst and len(parts) == 2 and _NUM.fullmatch(parts[1]) and dst in facts:
                    out[dst] = facts[dst] + (int(parts[1], 0) if mn == 'add' else -int(parts[1], 0))
                    handled.add(dst)
                elif mn == 'leave':
                    c = base_c('rbp' if machine == 'EM_X86_64' else 'ebp', o.address, facts)
                    if c is not None:
                        out[self.sp] = c + word
                        handled.add(self.sp)
                elif mn in ('call', 'ret'):
                    handled.add(self.sp)
                elif mn == 'and' and dst == self.sp and len(parts) == 2 and _NUM.fullmatch(parts[1]):
                    out[self.sp] = ASP_BASE           # realigned: track rsp from the aligned point on
                    handled.add(self.sp)
            else:
                if mn in ('add', 'sub') and len(parts) == 3 and parts[2].startswith('#') and \
                        _NUM.fullmatch(parts[2][1:]) and fam.get(parts[1]) is not None:
                    c = base_c(parts[1], o.address, facts)
                    if c is not None and dst:
                        out[dst] = c + (1 if mn == 'add' else -1) * int(parts[2][1:], 0)
                        handled.add(dst)
                elif mn == 'and' and len(parts) == 3 and dst and fam.get(parts[1]) == self.sp:
                    out[dst] = ASP_BASE
                    handled.add(dst)
                elif mn == 'mov' and len(parts) == 2 and dst and fam.get(parts[1]) is not None:
                    c = base_c(parts[1], o.address, facts)
                    if c is not None:
                        out[dst] = c
                        handled.add(dst)
                for mo in memops[k]:     # pre/post-index writeback ([sp, #-16]!)
                    if '!' in ops[mo.start:mo.end + 1] and fam.get(mo.base) in out:
                        out[fam.get(mo.base)] += mo.disp
                        handled.add(fam.get(mo.base))
            w = cfg.writes[k]
            if w is None:
                return {r: c for r, c in out.items() if r in handled or r == self.sp}
            for r in w:
                if r not in handled:
                    out.pop(r, None)
            return out

        self.IN = must_dataflow(cfg, {self.sp: ENTRY_SP.get(machine, 0)}, transfer)
        # resolve memory operands
        for k, mos in enumerate(memops):
            facts = self.IN[k] or {}
            for mo in mos:
                if mo.seg or not mo.base or mo.base in ('rip', 'eip', 'pc'):
                    continue
                c = base_c(mo.base, objs[k].address, facts)
                if c is not None:
                    if mo.index is None:
                        mo.cfa = c + mo.disp
                    else:
                        mo.cfa_idx = c + mo.disp
        self._base_c = base_c
        # the instruction where the frame is fully allocated: labels are written as the body sees them
        sps = [(self.sp_cfa(k), k) for k in range(len(objs))]
        sps = [t for t in sps if t[0] is not None]
        aligned = [t for t in sps if t[0] >= ASP_HALF]
        self.realigned = bool(aligned)
        self.body_k = min(aligned)[1] if aligned else (min(sps)[1] if sps else 0)

    def reg_cfa(self, regno, pc, k):
        """CFA offset of DWARF register `regno` at instruction k, or None."""
        name = self.regnames.get(regno)
        if name is None:
            return None
        return self._base_c(name, pc, self.IN[k] or {})

    def sp_cfa(self, k):
        """CFA offset of the stack pointer before instruction k (None if unknown)."""
        return self._base_c(self.sp, self.objs[k].address, self.IN[k] or {})

    def fmt(self, cfa_off, k=None):
        """Show a CFA offset as the operand the asm would use ([rsp + 0x10]), by default as seen from the
        function body (frame fully allocated), else at instruction k."""
        if k is None:
            k = self.body_k
        if cfa_off >= ASP_HALF:                        # realigned area: relative to the aligned stack pointer
            s = self.sp_cfa(k)
            if s is not None and s >= ASP_HALF:
                return fmt_mem(self.machine, self.sp, cfa_off - s)
            return f'[aligned sp{cfa_off - ASP_BASE:+d}]'
        c = self.cfi(self.objs[k].address)
        if c:
            return fmt_mem(self.machine, c[0], cfa_off + c[1])
        s = self.sp_cfa(k)
        if s is not None:
            return fmt_mem(self.machine, self.sp, cfa_off - s)
        return f'[CFA{cfa_off:+d}]'


# ==========================================================================
# Hazards: instructions and calls that cost latency
# ==========================================================================
SEV_W = {'high': 3.0, 'medium': 2.0, 'low': 1.0, 'info': 0.3}

HEAVY_CALLS = [
    (r'(malloc|calloc|realloc|free|aligned_alloc|posix_memalign|_Zn[wa]m\w*|_Zd[la]Pv\w*)', 'alloc', 'high',
     'heap allocation or free: unpredictable latency, may lock or make a system call'),
    (r'(memcpy|memmove|memset|memcmp|bcmp|strlen|strcmp|strncmp|__memcpy_chk|__memmove_chk|__memset_chk)',
     'libc-mem', 'medium', 'out-of-line libc call; a fixed-size copy the compiler can see is usually inlined'),
    (r'__tls_get_addr', 'tls-call', 'medium',
     'thread-local access through __tls_get_addr (global-dynamic TLS); -ftls-model=initial-exec avoids the call'),
    (r'__cxa_guard_(acquire|release)', 'static-init', 'medium',
     'function-local static: its initialisation guard is checked (and may lock) here'),
    (r'(pthread_mutex_\w+|pthread_spin_\w+|pthread_cond_\w+|pthread_rwlock_\w+|sem_\w+)', 'lock-call', 'high',
     'lock or condition-variable call'),
    (r'(printf|fprintf|sprintf|snprintf|vsnprintf|vfprintf|puts|fputs|putchar|fwrite|fflush|write|read|'
     r'__\w*printf_chk|_IO_\w+|_ZNSo\w*|_ZStls\w*)', 'io', 'high', 'formatting or I/O call: slow, may lock or make a system call'),
    (r'(__cxa_throw|__cxa_allocate_exception|_Unwind_\w+|__cxa_begin_catch|__cxa_end_catch|__cxa_rethrow)',
     'exception', 'low', 'exception handling (normally a cold path)'),
    (r'(clock_gettime|gettimeofday|time|clock)', 'clock', 'low', 'clock read through the vDSO (tens of ns)'),
    (r'(__dynamic_cast)', 'rtti', 'medium', 'dynamic_cast walks type information at run time'),
    (r'(syscall|sched_yield|nanosleep|usleep|sleep|poll|epoll_wait|epoll_pwait|select|futex)', 'syscall-call',
     'high', 'system call'),
    (r'(_ZNSt\w*_M_\w*|_ZSt\d+__throw_\w+|__stack_chk_fail|__assert_fail|abort)', 'cold-call', None, None),
]
_HEAVY_RE = [(re.compile(r'^(?:' + p + r')$'), k, s, m) for p, k, s, m in HEAVY_CALLS]


def classify_call(mangled):
    base = (mangled or '').split('@')[0]
    for rx, kind, sev, msg in _HEAVY_RE:
        if rx.match(base):
            return kind, sev, msg
    return None, None, None


X86_INT_DIV = {'div', 'idiv'}
X86_FP_DIV = re.compile(r'^v?(div|sqrt|rsqrt\d*|rcp\d*)[sp][sd]$|^v?(div|sqrt)(ps|pd|ss|sd|ph|sh)$|^fdivr?p?$|^fsqrt$')
ARM_INT_DIV = {'sdiv', 'udiv'}
ARM_FP_DIV = re.compile(r'^f(div|sqrt)$')


JCC_CPUS = {'skylake', 'skylake-avx512', 'cascadelake', 'cooperlake', 'kabylake', 'coffeelake', 'whiskeylake',
            'cometlake', 'amberlake'}


def jcc_mode(cpu):
    """'on' if the target CPU is Skylake-derived, 'off' if it is known not to be, else 'unknown'."""
    if not cpu:
        return 'unknown'
    return 'on' if cpu.lower() in JCC_CPUS else 'off'


def find_hazards(machine, objs, cfg, memops, call_names, sm, pretty=None, jcc='unknown'):
    """Per-instruction latency hazards. -> list of dicts {k, kind, sev, msg}."""
    out = []
    pretty = pretty or {}
    x86 = machine in ('EM_X86_64', 'EM_386')
    has_wide = any(re.search(r'\b[yz]mm\d+', o.op_str) for o in objs) if x86 else False
    sse_flagged = False
    canary_done = False
    for k, o in enumerate(objs):
        mn, ops = o.mnemonic, o.op_str
        kind = cfg.kind[k]

        def add(kd, sev, msg):
            out.append({'k': k, 'kind': kd, 'sev': sev, 'msg': msg})
        if x86:
            if mn in X86_INT_DIV:
                add('div', 'medium', 'integer division: roughly 15-90 cycles latency depending on width and CPU')
            elif X86_FP_DIV.match(mn):
                add('fp-div', 'low', 'floating-point divide/sqrt: long latency, not fully pipelined')
            if mn.startswith('lock') or (mn == 'xchg' and memops[k]) or mn.startswith(('xadd', 'cmpxchg')):
                add('atomic', 'medium', 'locked read-modify-write: acts as a full barrier; ~20+ cycles, and the '
                    'cache line must be owned exclusively')
            if mn == 'mfence':
                add('fence', 'high', 'mfence: waits for all earlier stores to drain')
            elif mn == 'lfence':
                add('fence', 'medium', 'lfence: stops later instructions from starting early')
            elif mn == 'sfence':
                if any(_WEAK_STORE.match(objs[j].mnemonic) for j in range(k)):
                    add('fence', 'info', 'sfence: orders the earlier non-temporal/direct stores before later '
                        'stores (needed before publishing them)')
                else:
                    add('fence', 'low', 'sfence: orders stores')
            if mn in ('cpuid', 'serialize'):
                add('serialize', 'high', f'{mn}: fully serialising, hundreds of cycles')
            if mn in ('rdtsc', 'rdtscp', 'rdpmc'):
                add('tsc', 'info', f'{mn}: timestamp read (~20-40 cycles)')
            if mn in ('syscall', 'sysenter', 'int', 'int3'):
                add('syscall', 'high', f'{mn}: transition into the kernel')
            if mn == 'pause':
                add('pause', 'info', 'pause: spin-wait hint (~40-140 cycles on recent Intel cores)')
            if mn == 'or' and ops.startswith('qword ptr [rsp') and ops.endswith(', 0'):
                add('stack-probe', 'low', 'stack-clash probe: touches each new stack page as the frame grows')
            if has_wide and not sse_flagged and not mn.startswith('v') and re.search(r'\bxmm\d+', ops) and \
                    mn not in ('vzeroupper',):
                add('avx-sse-mix', 'medium', 'legacy SSE instruction in a function that also uses 256/512-bit '
                    'registers: can cause AVX-SSE transition penalties without vzeroupper')
                sse_flagged = True
        else:
            if mn in ARM_INT_DIV:
                add('div', 'medium', 'integer division: long latency')
            elif ARM_FP_DIV.match(mn):
                add('fp-div', 'low', 'floating-point divide/sqrt: long latency')
            if re.match(r'^(ld[a]?xr|st[l]?xr|ldadd|ldclr|ldset|swp|cas)', mn):
                add('atomic', 'medium', 'atomic memory operation')
            if mn in ('dmb', 'dsb', 'isb'):
                add('fence', 'high' if mn != 'dmb' else 'medium', f'{mn}: memory barrier')
            if mn in ('svc',):
                add('syscall', 'high', 'svc: transition into the kernel')
        for mo in memops[k]:
            if mo.seg in ('fs', 'gs'):
                if mo.disp in (0x28, 0x14) and not canary_done:
                    add('stack-protector', 'info', 'stack protector: canary loaded and checked before return')
                    canary_done = True
                elif mo.disp not in (0x28, 0x14):
                    add('tls', 'info', 'thread-local variable access')
        if kind == 'icall':
            nm = call_names.get(k)
            if nm:
                add('call', 'info', f'call through GOT to {pretty.get(k, nm)}')
            else:
                add('indirect-call', 'low', 'indirect call (virtual / function pointer / std::function): '
                    'relies on the branch predictor and blocks inlining')
        elif kind == 'ijump':
            add('indirect-jump', 'low', 'indirect jump (switch jump table or pointer tail call)')
        if kind in ('call', 'icall') and call_names.get(k):
            ck, csev, cmsg = classify_call(call_names[k])
            if ck and csev:
                add('heavy-call', csev, f'call {pretty.get(k, call_names[k])}: {cmsg}')
        # Intel JCC erratum (Skylake-derived cores): a jump that crosses or ends on a 32-byte boundary
        if x86 and jcc != 'off' and kind in ('jump', 'cjump', 'ijump', 'call', 'icall', 'ret'):
            start = o.address
            if kind == 'cjump' and k and objs[k - 1].address + objs[k - 1].size == o.address and \
                    objs[k - 1].mnemonic.split()[0] in ('cmp', 'test', 'add', 'sub', 'and', 'inc', 'dec'):
                start = objs[k - 1].address
            end = o.address + o.size
            if start // 32 != (end - 1) // 32 or end % 32 == 0:
                if jcc == 'on':
                    add('jcc-erratum', 'low', 'branch crosses or ends on a 32-byte boundary: on this Skylake-derived '
                        'target the JCC-erratum microcode serves it from the slower legacy decoders '
                        '(GCC/binutils: -Wa,-mbranches-within-32B-boundaries)')
                else:
                    add('jcc-erratum', 'info', 'branch crosses or ends on a 32-byte boundary; this only costs on '
                        'Skylake-derived Intel cores (pass --mcpu to say which CPU you target)')
    return out


def store_forwarding(objs, cfg, memops, owner_of):
    """Stores followed closely by loads of the same stack bytes. -> hazards."""
    out = []
    n = len(objs)
    for k in range(n):
        for st in memops[k]:
            if not st.write or st.cfa is None or not st.width or objs[k].mnemonic.startswith(('push', 'call')):
                continue
            s0, s1 = st.cfa, st.cfa + st.width
            for j in range(k + 1, min(n, k + 24)):
                if cfg.kind[j - 1] in ('jump', 'ijump', 'ret', 'call', 'icall'):
                    break
                stop = False
                for ld in memops[j]:
                    if ld.cfa is None or not ld.width:
                        continue
                    l0, l1 = ld.cfa, ld.cfa + ld.width
                    if l1 <= s0 or l0 >= s1:
                        continue
                    if ld.read:
                        who = owner_of(s0)
                        what = f' ({who})' if who else ''
                        if l0 >= s0 and l1 <= s1:
                            out.append({'k': j, 'kind': 'sf-trip', 'sev': 'low', 'src_k': k,
                                        'msg': f'reads back bytes stored {j - k} instruction(s) earlier at '
                                               f'0x{objs[k].address:x}{what}: store-to-load forwarding adds ~4-6 '
                                               f'cycles to this dependency chain'})
                        else:
                            out.append({'k': j, 'kind': 'sf-stall', 'sev': 'high', 'src_k': k,
                                        'msg': f'{ld.width}-byte load partly overlaps the {st.width}-byte store '
                                               f'at 0x{objs[k].address:x}{what}: store forwarding fails, ~10-15 cycle stall'})
                    if ld.write and l0 <= s0 and l1 >= s1:
                        stop = True
                if stop:
                    break
    return out


# ==========================================================================
# SIMD (x86): vector width per instruction and per loop, and vector-specific hazards
# ==========================================================================
_VREG = re.compile(r'\b([xyz])mm(\d+)\b')
_SCALAR_FP = re.compile(r'^v?(?:add|sub|mul|div|min|max|sqrt|rcp\d*|rsqrt\d*|round|range|getexp|getmant|scalef|'
                        r'reduce|cmp\w*|f(?:n)?m(?:add|sub)\d{3})(?:ss|sd|sh)$')
_SCALAR_MOVE = re.compile(r'^v?(?:mov(?:ss|sd|sh|d|q)|cvt\w*|u?comis[sdh]|p(?:extr|insr)[bwdq]|extractps|insertps|'
                          r'movmskp[sd]|pmovmskb)$')
_GATHER = re.compile(r'^vp?gather')
_SCATTER = re.compile(r'^vp?scatter')
_XLANE = re.compile(r'^v(?:perm(?:2f128|2i128|d|ps|q|pd|w|b|t2\w+|i2\w+)|pbroadcast[bwdq]|broadcasts[sd]|'
                    r'insert[fi](?:128|32x4|64x2|32x8|64x4)|extract[fi](?:128|32x4|64x2|32x8|64x4)|'
                    r'shuf[fi](?:32x4|64x2)|pcompress[bwdq]|compressp[sd]|pexpand[bwdq]|expandp[sd])$')
_FP_ACC = re.compile(r'^v?(add|sub|mul|min|max|f(?:n)?m(?:add|sub)\d{3})(?:ps|pd|ss|sd|ph|sh)$')
_INLANE_SHUF = re.compile(r'^v?(?:shufp[sd]|unpck[lh]p[sd]|pshuf[bdhlw]w?|palignr|permilp[sd]|insertps|movhlps|'
                          r'movlhps|pack[su]s\w+|punpck\w+|pslldq|psrldq|blendp[sd]|pblend[wd]|blendvp[sd]|pblendvb)$')
_HORIZ = re.compile(r'^v?p?h(?:add|sub)(?:ps|pd|w|d|sw)$')
_COMPRESS = re.compile(r'^v(?:pcompress[bwdq]|compressp[sd])$')
AVX512_FREQ_CPUS = {'skylake-avx512', 'cascadelake', 'cooperlake'}
AVX512_CPUS = {'skylake-avx512', 'cascadelake', 'cooperlake', 'cannonlake', 'icelake-client', 'icelake-server',
               'tigerlake', 'rocketlake', 'sapphirerapids', 'emeraldrapids', 'graniterapids', 'graniterapids-d',
               'diamondrapids', 'znver4', 'znver5', 'x86-64-v4', 'knl', 'knm'}
NO_AVX512_CPUS = {'haswell', 'broadwell', 'skylake', 'kabylake', 'coffeelake', 'cometlake', 'whiskeylake',
                  'amberlake', 'alderlake', 'raptorlake', 'meteorlake', 'arrowlake', 'arrowlake-s', 'lunarlake',
                  'pantherlake', 'gracemont', 'sierraforest', 'grandridge', 'clearwaterforest', 'znver1', 'znver2',
                  'znver3', 'x86-64-v3', 'x86-64-v2', 'x86-64', 'sandybridge', 'ivybridge', 'nehalem', 'westmere',
                  'silvermont', 'goldmont', 'goldmont-plus', 'tremont', 'btver2', 'bdver1', 'bdver2', 'bdver3',
                  'bdver4', 'core2'}
NO_AVX2_CPUS = {'sandybridge', 'ivybridge', 'nehalem', 'westmere', 'x86-64', 'x86-64-v2', 'silvermont', 'goldmont',
                'goldmont-plus', 'tremont', 'btver2', 'bdver1', 'core2'}
ZEN4_CPUS = {'znver4', 'znver5'}
GATHER_SLOW_CPUS = {'haswell', 'broadwell', 'skylake', 'skylake-avx512', 'cascadelake', 'cooperlake', 'kabylake',
                    'coffeelake', 'cometlake', 'whiskeylake', 'amberlake', 'cannonlake', 'icelake-client',
                    'icelake-server', 'tigerlake', 'rocketlake', 'znver1', 'znver2', 'znver3', 'btver2', 'bdver4'}
_AVX_FLAGS = re.compile(r'-mavx|-march=\S*(?:haswell|broadwell|skylake|cannonlake|icelake|tigerlake|cascadelake|'
                        r'cooperlake|sapphirerapids|emeraldrapids|graniterapids|alderlake|raptorlake|meteorlake|'
                        r'arrowlake|lunarlake|rocketlake|znver|x86-64-v[34]|bdver|btver2|sierraforest|grandridge)')


_WEAK_STORE = re.compile(r'^(?:v?movnt(?:ps|pd|dq|i)|movnti|movntq|movntsd|movntss|v?maskmovdqu|movdiri|movdir64b)$')
_FENCE_INSN = re.compile(r'^(?:sfence|mfence|serialize|cpuid|xchg|lock\b.*|lock .*)$')
_CRYPTO = re.compile(r'^v?(aes(?:enc|dec)(?:last)?|pclmul\w*qdq)$')
_FEAT_CACHE = {}
FEATURE_NAMES = {'AVX512F': 'AVX-512', 'VPCLMULQDQ': 'VPCLMULQDQ', 'SSE4_2': 'SSE4.2', 'SSE4_1': 'SSE4.1',
                 'AVXVNNI': 'AVX-VNNI'}
# what happens when a CPU without the extension meets the instruction (default: #UD -> SIGILL)
FEATURE_CONSEQUENCE = {'LZCNT': 'runs as bsr there and returns a different result (no fault)'}


def insn_feature(mn, ops):
    """The instruction-set extension one x86 instruction needs (compiler macro name without underscores,
    e.g. 'AVX2', 'VAES', 'MOVDIRI'), or None for baseline x86-64 (SSE2)."""
    regs = _VREG.findall(ops)
    wide = any(r[0] in 'yz' for r in regs)
    if any(r[0] == 'z' for r in regs) or '{k' in ops or re.match(r'^k(?:mov|and|or|xor|not|shift|test|unpck|add)', mn) \
            or any(int(n) >= 16 for _, n in regs):
        return 'AVX512F'
    m = _CRYPTO.match(mn)
    if m:
        if m.group(1).startswith('aes'):
            return 'VAES' if wide else 'AES'
        return 'VPCLMULQDQ' if wide else 'PCLMUL'
    if mn in ('aesimc', 'vaesimc', 'aeskeygenassist', 'vaeskeygenassist'):
        return 'AES'
    # tzcnt is not listed: its encoding is `rep bsf`, which older CPUs run as bsf (GCC emits it on purpose)
    simple = {'movdiri': 'MOVDIRI', 'movdir64b': 'MOVDIR64B', 'popcnt': 'POPCNT', 'lzcnt': 'LZCNT',
              'andn': 'BMI', 'bextr': 'BMI', 'blsi': 'BMI', 'blsmsk': 'BMI', 'blsr': 'BMI',
              'bzhi': 'BMI2', 'pdep': 'BMI2', 'pext': 'BMI2', 'mulx': 'BMI2', 'rorx': 'BMI2', 'sarx': 'BMI2',
              'shlx': 'BMI2', 'shrx': 'BMI2', 'adcx': 'ADX', 'adox': 'ADX', 'movbe': 'MOVBE', 'crc32': 'SSE4_2',
              'tpause': 'WAITPKG', 'umwait': 'WAITPKG', 'umonitor': 'WAITPKG', 'serialize': 'SERIALIZE',
              'clwb': 'CLWB', 'clflushopt': 'CLFLUSHOPT', 'rdseed': 'RDSEED', 'rdrand': 'RDRND',
              'vcvtph2ps': 'F16C', 'vcvtps2ph': 'F16C', 'enqcmd': 'ENQCMD', 'enqcmds': 'ENQCMD'}
    if mn in simple:
        return simple[mn]
    if mn.startswith(('sha1', 'sha256')) or mn.startswith(('vsha1', 'vsha256')):
        return 'SHA'
    if 'gf2p8' in mn:
        return 'GFNI'
    if re.match(r'^vf(?:n)?m(?:add|sub)|^vfmaddsub|^vfmsubadd', mn):
        return 'FMA'
    if mn in ('vpdpbusd', 'vpdpbusds', 'vpdpwssd', 'vpdpwssds'):
        return 'AVXVNNI'
    if re.match(r'^v?pcmp[ei]str[im]$', mn):
        return 'SSE4_2'
    if not mn.startswith('v'):                # legacy-encoded SSE3..SSE4.2 (not part of baseline x86-64)
        if re.match(r'^(?:pcmpgtq)$', mn):
            return 'SSE4_2'
        if re.match(r'^(?:ptest|pblend(?:w|vb)|blendv?p[sd]|pmulld|pmuldq|pmin(?:sb|sd|ud|uw)|pmax(?:sb|sd|ud|uw)|'
                    r'pinsr[bdq]|pextr[bdq]|pmov[sz]x\w+|round[ps][sd]|dpp[sd]|mpsadbw|phminposuw|insertps|'
                    r'extractps|packusdw|pcmpeqq|movntdqa)$', mn):
            return 'SSE4_1'
        if re.match(r'^(?:pshufb|palignr|ph(?:add|sub)(?:w|d|sw)|pabs[bwd]|psign[bwd]|pmaddubsw|pmulhrsw)$', mn):
            return 'SSSE3'
        if re.match(r'^(?:h(?:add|sub)p[sd]|addsubp[sd]|lddqu|movddup|movshdup|movsldup|monitor|mwait)$', mn):
            return 'SSE3'
    if not mn.startswith('v') or not regs and 'ymmword' not in ops and 'xmmword' not in ops:
        return None
    if _GATHER.match(mn) or re.match(r'^v(?:perm2i128|inserti128|extracti128|pbroadcast|broadcasti128|permd|permq|'
                                     r'permpd|permps|ps[lr][la]vd|ps[lr]lvq|psravd|pmaskmov|pblendd)', mn):
        return 'AVX2'
    if mn in ('vbroadcastss', 'vbroadcastsd') and len(regs) == 2:
        return 'AVX2'                                   # broadcast from a register
    if mn.startswith('vp') and wide:
        return 'AVX2'                                   # 256-bit integer
    return 'AVX'


def cpu_features(cpu):
    """Instruction-set extensions of -march=cpu as the installed compiler defines it (Clang first, then GCC),
    as a set of macro names ('AVX2', 'VAES', ...); None if no compiler knows the CPU."""
    if not cpu:
        return None
    if cpu not in _FEAT_CACHE:
        _FEAT_CACHE[cpu] = None
        for cc in ('clang', 'gcc', 'cc'):
            exe = shutil.which(cc)
            if not exe:
                continue
            try:
                r = subprocess.run([exe, f'-march={cpu}', '-E', '-dM', '-x', 'c', os.devnull],
                                   capture_output=True, text=True, timeout=20)
            except Exception:
                continue
            if r.returncode == 0:
                f = set(re.findall(r'#define __([A-Z0-9_]+)__ 1\b', r.stdout))
                _FEAT_CACHE[cpu] = (f, os.path.basename(exe))
                break
    return _FEAT_CACHE[cpu]


def function_isa(objs):
    """Extensions used by a function -> {feature: first instruction index}."""
    out = {}
    for k, o in enumerate(objs):
        f = insn_feature(o.mnemonic, o.op_str)
        if f and f not in out:
            out[f] = k
    return out


FEATURE_ORDER = ['AVX512F', 'AVX2', 'FMA', 'AVX', 'F16C', 'AVXVNNI', 'VAES', 'AES', 'VPCLMULQDQ', 'PCLMUL', 'SHA',
                 'GFNI', 'SSE4_2', 'SSE4_1', 'SSSE3', 'SSE3', 'POPCNT', 'LZCNT', 'BMI', 'BMI2', 'ADX', 'MOVBE', 'MOVDIRI', 'MOVDIR64B', 'ENQCMD',
                 'WAITPKG', 'SERIALIZE', 'CLWB', 'CLFLUSHOPT', 'RDRND', 'RDSEED']


_IMPLIES = {'AVX512F': {'AVX2', 'AVX', 'FMA', 'F16C'}, 'AVX2': {'AVX'}, 'FMA': {'AVX'}, 'VAES': {'AES'},
            'VPCLMULQDQ': {'PCLMUL'}, 'AVX': {'SSE4_2', 'SSE4_1', 'SSSE3', 'SSE3'}, 'SSE4_2': {'SSE4_1', 'SSSE3', 'SSE3'},
            'SSE4_1': {'SSSE3', 'SSE3'}, 'SSSE3': {'SSE3'}}


def implied_away(fs):
    """Drop extensions implied by others in the set (AVX when AVX2 is there), for display."""
    fs = set(fs)
    return {f for f in fs if not any(f in _IMPLIES.get(g, ()) for g in fs if g != f)}


def sorted_features(fs):
    return sorted(fs, key=lambda f: (FEATURE_ORDER.index(f) if f in FEATURE_ORDER else 99, f))


def feature_label(f):
    return FEATURE_NAMES.get(f, f.replace('_', '.'))


def simd_class(mn, ops, mops):
    """-> None (no vector work) or (kind, bits): kind in 'packed', 'sfp' (scalar FP math), 'scalar' (scalar
    moves/conversions in vector registers), 'mask', 'zeroupper'; bits = widest vector register or operand."""
    if mn in ('vzeroupper', 'vzeroall'):
        return ('zeroupper', 0)
    if mn in ('movdiri', 'movdir64b', 'enqcmd', 'enqcmds'):
        return None
    regs = _VREG.findall(ops)
    mw = max((m.width for m in mops if m.width and m.width >= 16), default=0)
    if not regs and not mw:
        return ('mask', 0) if re.match(r'^k(?:mov|and|or|xor|not|shift|test|unpck|add|ortest)', mn) else None
    bits = max([{'x': 128, 'y': 256, 'z': 512}[r[0]] for r in regs] + [mw * 8])
    if _SCALAR_FP.match(mn):
        return ('sfp', bits)
    if _SCALAR_MOVE.match(mn):
        return ('scalar', bits)
    return ('packed', bits)


_VMOVE = re.compile(r'^v?(?:mov(?:aps|apd|ups|upd|dqa|dqu|dqa32|dqa64|dqu8|dqu16|dqu32|dqu64|ntps|ntpd|ntdq|ntdqa|'
                    r'hps|lps|hpd|lpd|lhps|hlps|ddup|shdup|sldup))$')
_ZERO_IDIOM = re.compile(r'^v?p?xor(?:ps|pd|d|q)?$|^v?pxor[dq]?$')


def _vreads_writes(o):
    """Vector register numbers an instruction reads and writes (by operand position; Intel syntax)."""
    ops = [x.strip() for x in o.op_str.split(',')]
    reads, writes = set(), set()
    if not ops or not ops[0]:
        return reads, writes
    m0 = _VREG.fullmatch(ops[0].split(' {')[0])
    for x in ops[1:]:
        for _, n in _VREG.findall(x):
            reads.add(int(n))
    if m0:
        writes.add(int(m0.group(2)))
        mn = o.mnemonic
        two_op = len(ops) == 2 and not mn.startswith('v') and not re.match(r'^(?:mov|cvt|pmov|ptest|u?comi)', mn)
        if two_op or re.match(r'^vf(?:n)?m(?:add|sub)|^vfmaddsub|^vfmsubadd|^vp(?:dpbusd|dpwssd)|^vpermt2|^vpternlog', mn) \
                or ' {k' in ops[0]:
            reads.add(int(m0.group(2)))       # read-modify-write destination
    elif '[' in ops[0]:
        for _, n in _VREG.findall(ops[0]):
            reads.add(int(n))
    return reads, writes


def carried_vregs(objs, ks, hdr):
    """Vector registers whose value flows from one iteration into the next: in body order from the
    header, the first access is a read and the loop also writes them."""
    order = sorted(ks, key=lambda k: objs[k].address)
    if hdr in order:
        i = order.index(hdr)
        order = order[i:] + order[:i]
    first, written = {}, set()
    for k in order:
        r, w = _vreads_writes(objs[k])
        for n in r:
            first.setdefault(n, 'r')
        for n in w:
            first.setdefault(n, 'w')
            written.add(n)
    return {n for n, a in first.items() if a == 'r' and n in written}


def loop_simd(objs, memops, ks, hdr=None):
    """Vector profile of a loop: SIMD width and math, scalar FP math, gathers, vector spills ... -> dict or None."""
    c = defaultdict(int)
    vregs = set()
    width = move_width = 0
    st_slots, ld_slots = defaultdict(int), defaultdict(int)
    for k in ks:
        o = objs[k]
        sc = simd_class(o.mnemonic, o.op_str, memops[k])
        if sc is None:
            continue
        kind, bits = sc
        regs = _VREG.findall(o.op_str)
        for _, n in regs:
            vregs.add(int(n))
        mn = o.mnemonic
        if kind == 'packed':
            ops = [x.strip() for x in o.op_str.split(',')]
            if _VMOVE.match(mn) or (mn.startswith(('vbroadcast', 'vpbroadcast')) and memops[k]):
                c['vmove'] += 1
                move_width = max(move_width, bits)
            elif _ZERO_IDIOM.match(mn) and len(set(ops)) == 1 + (len(ops) > 2) - (len(ops) > 2):
                pass                       # xor reg, reg: zeroing, not math
            else:
                c['packed'] += 1
                width = max(width, bits)
        elif kind == 'sfp':
            c['scalar_fp'] += 1
        if _GATHER.match(mn):
            c['gather'] += 1
        if _SCATTER.match(mn):
            c['scatter'] += 1
        if _XLANE.match(mn) and not (mn.startswith(('vbroadcast', 'vpbroadcast')) and memops[k]):
            c['lane_crossing'] += 1
        if _HORIZ.match(mn):
            c['horizontal'] += 1
        if _INLANE_SHUF.match(mn) and kind == 'packed':
            c['shuffles'] += 1
        if '{k' in o.op_str:
            c['masked'] += 1
        # vector values going to / coming from stack slots (spills of vectors)
        if regs and not mn.startswith(('push', 'pop', 'call')):
            for m in memops[k]:
                if m.cfa is not None and (m.width or 0) >= 16:
                    (st_slots if m.write else ld_slots)[m.cfa] += 1
    # loop-carried FP chains: several add/FMA per iteration into the same register, which nothing else in the
    # loop redefines (so it is one accumulator carried around the loop)
    acc, other_def, names = defaultdict(int), set(), {}
    for k in ks:
        o = objs[k]
        ops = [x.strip() for x in o.op_str.split(',')]
        m0 = _VREG.fullmatch(ops[0]) if ops else None
        if not m0:
            continue
        rn = int(m0.group(2))
        m = _FP_ACC.match(o.mnemonic)
        if m and ' {' not in o.op_str and (m.group(1).startswith(('fm', 'fnm')) or len(ops) == 2 or
                                            (len(ops) >= 3 and ops[0] in ops[1:3])):
            acc[rn] += 1
            names[rn] = ops[0]
        elif not re.match(r'^v?(?:cmp|u?comi|ptest|test)', o.mnemonic):
            other_def.add(rn)
    for k in ks:          # a reduction's accumulator is only read by its own adds (a recurrence like z = z*z + c is not)
        o = objs[k]
        m = _FP_ACC.match(o.mnemonic)
        ops = [x.strip() for x in o.op_str.split(',')]
        is_acc = m and ops and _VREG.fullmatch(ops[0]) and int(_VREG.fullmatch(ops[0]).group(2)) in acc
        if is_acc:
            srcs = ops[1:]
            if len(ops) >= 3 and ops[0] in ops[1:3]:
                srcs = [x for x in ops[1:] if x != ops[0]][:len(ops) - 2]
            reads = {int(n) for x in srcs for _, n in _VREG.findall(x)}
        else:
            reads = _vreads_writes(o)[0]
        for rn in reads:
            other_def.add(rn) if rn in acc else None
    for rn in other_def:
        acc.pop(rn, None)
    # crypto chains: AES rounds / carry-less multiplies whose state is carried in only one or two registers
    written = set()
    for k in ks:
        ops = [x.strip() for x in objs[k].op_str.split(',')]
        m0 = _VREG.fullmatch(ops[0]) if ops else None
        if m0:
            written.add(int(m0.group(2)))
    carried = carried_vregs(objs, ks, hdr if hdr is not None else min(ks, key=lambda k: objs[k].address))
    crypto_ops, states, ckind = 0, set(), None
    for k in ks:
        o = objs[k]
        m = _CRYPTO.match(o.mnemonic)
        if not m:
            continue
        crypto_ops += 1
        ckind = ckind or ('aes' if m.group(1).startswith('aes') else 'clmul')
        ops = [x.strip() for x in o.op_str.split(',')]
        srcs = ops[1:3] if len(ops) >= 3 else ops[:2]
        for x in srcs:
            mm = _VREG.fullmatch(x)
            if mm and int(mm.group(2)) in carried:
                states.add(int(mm.group(2)))      # state carried from the previous iteration
    spill_slots = set(st_slots) & set(ld_slots)
    if not c and not vregs:
        return None
    out = {'width': width, 'packed': c['packed'], 'scalar_fp': c['scalar_fp'], 'vector_moves': c['vmove'],
           'vregs': len(vregs),
           'vregs_max': 32 if (width == 512 or c['masked'] or any(n >= 16 for n in vregs)) else 16}
    if move_width and not width:
        out['move_width'] = move_width
    for key in ('gather', 'scatter', 'lane_crossing', 'shuffles', 'horizontal', 'masked'):
        if c[key]:
            out[key] = c[key]
    if spill_slots:
        out['vector_spill_slots'] = len(spill_slots)
        out['vector_stack'] = sum(st_slots[s_] + ld_slots[s_] for s_ in spill_slots)
    if acc:
        rn, cnt = max(acc.items(), key=lambda t: t[1])
        if cnt >= 2:
            out['chain'] = {'reg': names[rn], 'ops': cnt, 'accumulators': len(acc)}
    if crypto_ops:
        out['crypto'] = {'kind': ckind, 'ops': crypto_ops, 'streams': len(states)}   # streams = carried states
    out['_st'], out['_ld'] = dict(st_slots), dict(ld_slots)
    out['summary'] = simd_summary(out)
    return out


def simd_summary(v):
    if not v:
        return ''
    if v['packed'] == 0:
        if v['scalar_fp']:
            s = f'scalar FP ({v["scalar_fp"]} op{"s" if v["scalar_fp"] != 1 else ""}), not vectorised'
        elif v.get('move_width'):
            s = f'{v["move_width"]}-bit vector moves only (copies), no SIMD math'
        else:
            s = 'no SIMD math'
    else:
        s = f'{v["width"]}-bit SIMD ({v["packed"]} vector op{"s" if v["packed"] != 1 else ""}' + \
            (f', {v["scalar_fp"]} scalar FP' if v['scalar_fp'] else '') + ')'
    if v.get('crypto'):
        cr = v['crypto']
        s += f', {cr["ops"]} {("AES round" + ("s" if cr["ops"] != 1 else "")) if cr["kind"] == "aes" else ("carry-less multipl" + ("ies" if cr["ops"] != 1 else "y"))} ' + \
             (f'on {cr["streams"]} carried stream{"s" if cr["streams"] != 1 else ""}' if cr['streams'] else
              'on independent blocks')
    extra = [f'{v[k]} {lbl}' for k, lbl in (('gather', 'gather'), ('scatter', 'scatter'),
                                            ('lane_crossing', 'lane-crossing'), ('shuffles', 'in-lane shuffle/blend'),
                                            ('horizontal', 'horizontal'),
                                            ('masked', 'masked'), ('vector_stack', 'vector spill/reload'),
                                            ('vector_array', 'vector array accesses'))
             if v.get(k)]
    regs = f', {v["vregs"]}/{v["vregs_max"]} vector regs' if v['vregs'] and v['packed'] else ''
    return s + (', ' + ', '.join(extra) if extra else '') + regs


def simd_hazards(objs, cfg, memops, call_names, pretty, cpu, binary_avx, returns_vector, vector_abi,
                 legacy_sse=lambda a: None):
    """Vector-specific hazards in one function (x86). -> list of {k, kind, sev, msg}."""
    out = []
    n = len(objs)
    cpu = (cpu or '').lower()
    cls = [simd_class(o.mnemonic, o.op_str, memops[k]) for k, o in enumerate(objs)]

    def add(k, kd, sev, msg):
        out.append({'k': k, 'kind': kd, 'sev': sev, 'msg': msg})
    for k, o in enumerate(objs):
        mn = o.mnemonic
        if _GATHER.match(mn):
            if cpu in GATHER_SLOW_CPUS:
                add(k, 'gather', 'medium', f'{mn}: a gather does one load per element, and on this target it is slow '
                    '(microcoded on AMD Zen 1-3; on Intel Skylake through Ice Lake/Tiger Lake much slower with the '
                    'Downfall/GDS microcode mitigation)')
            else:
                add(k, 'gather', 'info' if cpu else 'low', f'{mn}: a gather does one load per element. Slow on AMD Zen '
                    '1-3 and on Intel Skylake through Ice Lake/Tiger Lake (Downfall/GDS microcode mitigation)' +
                    ('' if cpu else '; pass --mcpu to say which CPU you target'))
        elif _SCATTER.match(mn):
            add(k, 'scatter', 'low', f'{mn}: a scatter does one store per element; slow on every current core')
        elif _COMPRESS.match(mn) and any(m.write for m in memops[k]):
            sev = 'high' if cpu in ZEN4_CPUS else ('info' if cpu and not cpu.startswith('znver') else 'low')
            add(k, 'compress-store', sev, f'{mn} straight to memory is microcoded and very slow on AMD Zen 4'
                + ('' if cpu in ZEN4_CPUS else ' (fine on Intel)') + '; compress into a register, then store it')
        elif _HORIZ.match(mn) and cfg.depth[k]:
            add(k, 'horizontal', 'low', f'{mn}: horizontal add/sub is 3 uops (2 shuffles + 1 add) in a loop')
    # code the target CPU cannot run
    feats = cpu_features(cpu)
    if feats is not None:
        have, compiler = feats
        for f, k in function_isa(objs).items():
            if f not in have:
                what = FEATURE_CONSEQUENCE.get(f, 'faults (SIGILL) on such a CPU')
                add(k, 'isa', 'medium', f'{feature_label(f)} instruction `{objs[k].mnemonic} {objs[k].op_str}`, but '
                    f'-march={cpu} (as {compiler} defines it) has no {feature_label(f)}: it {what} unless this code '
                    'is only reached behind a run-time CPU check')
    elif cpu in NO_AVX512_CPUS:
        k5 = next((k for k, o in enumerate(objs) if cls[k] and (cls[k][0] == 'mask' or re.search(r'\bzmm\d', o.op_str) or
                                                                 '{k' in o.op_str or re.search(r'[xy]mm(1[6-9]|2\d|3[01])\b', o.op_str))), None)
        if k5 is not None:
            add(k5, 'isa', 'medium', f'AVX-512 instruction `{objs[k5].mnemonic} {objs[k5].op_str}` but the target '
                f'CPU ({cpu}) has no AVX-512: it faults (SIGILL) there unless this code is only reached behind a '
                'run-time CPU check')
    if feats is None and cpu in NO_AVX2_CPUS:
        k2 = next((k for k, o in enumerate(objs) if cls[k] and cls[k][0] == 'packed' and (
            (o.mnemonic.startswith('vp') and 'ymm' in o.op_str) or o.mnemonic.startswith(('vfmadd', 'vfmsub', 'vfnm'))
            or _GATHER.match(o.mnemonic))), None)
        if k2 is not None:
            add(k2, 'isa', 'medium', f'AVX2/FMA instruction `{objs[k2].mnemonic}` but the target CPU ({cpu}) lacks '
                'AVX2/FMA: it faults (SIGILL) there unless only reached behind a run-time CPU check')
    # 512-bit frequency licence on Skylake-SP family
    kz = next((k for k, o in enumerate(objs) if re.search(r'\bzmm\d', o.op_str) and cls[k] and cls[k][0] == 'packed'),
              None)
    if kz is not None and (not cpu or cpu in AVX512_FREQ_CPUS):
        add(kz, 'avx512-freq', 'low' if cpu else 'info',
            '512-bit instructions: on Skylake-SP/Cascade Lake/Cooper Lake sustained 512-bit work lowers the core '
            'clock for a while (licence levels), also for the scalar code around it; little or no effect on Ice '
            'Lake and later or AMD Zen 4/5' + ('' if cpu else ' (pass --mcpu to say which CPU you target)'))
    # dirty upper halves (ymm0-15 / zmm0-15) reaching a call or return without vzeroupper
    dirty_in = [None] * n
    dirty_in[0] = False
    work = [0] if any(re.search(r'\b[yz]mm\d', o.op_str) for o in objs) else []
    while work:
        k = work.pop()
        d = dirty_in[k]
        c = cls[k]
        if c and c[0] == 'zeroupper':
            d = False
        elif c and objs[k].mnemonic.startswith('v') and \
                any(w in 'yz' and int(i) < 16 for w, i in _VREG.findall(objs[k].op_str)):
            d = True
        for t in cfg.succ[k]:
            if t is None or t >= n:
                continue
            nd = bool(dirty_in[t]) or d
            if dirty_in[t] is None or nd != dirty_in[t]:
                dirty_in[t] = nd
                work.append(t)
    flagged = set()
    inside = {o.address for o in objs}
    for k, o in enumerate(objs):
        kind = cfg.kind[k]
        if kind == 'jump' and cfg.target[k] is not None and cfg.target[k] not in inside:
            kind = 'call'         # tail call
        if not dirty_in[k] or kind not in ('call', 'icall', 'ret'):
            continue
        if kind == 'ret':
            if returns_vector:
                continue
            what = 'return'
        else:
            if cfg.target[k] is not None and vector_abi(cfg.target[k]):
                continue          # the callee takes or returns 256/512-bit vectors: no vzeroupper by design
            if cfg.target[k] is not None and legacy_sse(cfg.target[k]) is False:
                continue          # callee in this binary uses only VEX encodings: no transition (GCC omits it too)
            what = f'call to {pretty.get(k, call_names.get(k, "an unknown target"))}'
            if COLD_CALL_RE.match((call_names.get(k) or '').split('@')[0]) or \
                    COLD_CALL_RE.match(pretty.get(k, '').split('@')[0]):
                continue          # error paths (__stack_chk_fail, throw, abort): not worth a vzeroupper
        if what in flagged:
            continue
        flagged.add(what)
        add(k, 'vzeroupper', 'medium', f'{what} with the upper halves of ymm/zmm registers dirty (no vzeroupper on '
            'some path): legacy SSE code after it pays a state transition (pre-Skylake) or false dependencies '
            '(Skylake and later)')
    # slow vector instructions in loops
    for k, o in enumerate(objs):
        mn = o.mnemonic
        if not cfg.depth[k]:
            continue
        if re.match(r'^v?dpp[sd]$', mn):
            add(k, 'slow-simd-op', 'low', f'{mn}: dot-product instruction is 4+ uops with ~11-13 cycle latency; '
                'multiplies plus vertical adds (reduce once after the loop) are usually faster')
        elif re.match(r'^v?pcmp[ei]str[im]$', mn):
            add(k, 'slow-simd-op', 'low', f'{mn}: SSE4.2 string compare is several uops with ~10+ cycle latency; '
                'vpcmpeqb + vpmovmskb over 32 bytes (AVX2) is usually faster')
        elif re.match(r'^v?pmulld$', mn):
            add(k, 'slow-simd-op', 'info', f'{mn}: 32-bit multiply is 2 uops with ~10-cycle latency on Intel '
                '(vpmuludq / vpmullw are about half)')
        elif re.match(r'^v(?:p)?maskmov[dqps]+$', mn) and any(m.write for m in memops[k]):
            amd = cpu.startswith('znver')
            add(k, 'slow-simd-op', 'low' if amd else 'info',
                f'{mn} store: AVX2 masked stores are slow on AMD Zen (many uops)' +
                ('' if amd else ' (fine on recent Intel)') + '; for a loop tail, an overlapping unaligned store '
                'of the last full vector is often cheaper')
    # non-temporal / direct stores and the fence that must follow them before publishing
    weak = [k for k, o in enumerate(objs) if _WEAK_STORE.match(o.mnemonic)]
    if weak:
        k0 = weak[0]
        mn0 = objs[k0].mnemonic
        if mn0.startswith('movdir'):
            add(k0, 'direct-store', 'info', f'{mn0}: direct store, bypasses the caches (write-combining'
                + (', one atomic 64-byte write' if mn0 == 'movdir64b' else '') + '); meant for device doorbells/'
                'portals; weakly ordered against other stores. Each one is a separate uncached write: back to back, '
                'they can cost hundreds of cycles each, which llvm-mca does not model')
        else:
            add(k0, 'nt-store', 'info', f'{mn0}: non-temporal store bypasses the cache: right for large write-once '
                'buffers, costly if the data is read again soon (it comes back from memory); weakly ordered')
        weak_loops = {cfg.loop_of[k] for k in weak if cfg.loop_of[k] is not None}
        pend = [False] * n
        work = list(weak)
        for k in weak:
            pend[k] = True
        seen_out = [False] * n
        while work:
            k = work.pop()
            for t in cfg.succ[k]:
                if t is None or t >= n:
                    continue
                o = objs[t]
                clears = _FENCE_INSN.match(o.mnemonic) and (o.mnemonic != 'xchg' or memops[t]) or \
                    cfg.kind[t] in ('call', 'icall')
                if not seen_out[t]:
                    seen_out[t] = True
                    pend[t] = True
                    if not clears:
                        work.append(t)
        flagged = False
        for k, o in enumerate(objs):
            if flagged or not pend[k] or _WEAK_STORE.match(o.mnemonic) or o.mnemonic.startswith(('push', 'call')):
                continue
            if _FENCE_INSN.match(o.mnemonic):
                continue
            if any(m.write and m.cfa is None and m.cfa_idx is None for m in memops[k]) and \
                    cfg.loop_of[k] not in weak_loops:
                add(k, 'nt-order', 'medium', f'plain store after the {objs[k0].mnemonic} store(s) at '
                    f'0x{objs[k0].address:x} with no sfence in between: other cores can see this store first. If it '
                    'publishes the data (a ready flag, a ring tail), put _mm_sfence() before it')
                flagged = True
    # legacy (non-VEX) SSE in a binary that uses AVX
    if binary_avx and not any(c and c[1] >= 256 for c in cls if c):
        k = next((k for k, o in enumerate(objs) if cls[k] and cls[k][0] != 'zeroupper' and
                  not o.mnemonic.startswith('v') and not o.mnemonic.startswith('k') and 'xmm' in o.op_str), None)
        if k is not None:
            add(k, 'sse-legacy', 'low', f'legacy (non-VEX) SSE instruction `{objs[k].mnemonic}` in a binary built '
                'with AVX: if it runs while ymm upper halves are dirty it pays an AVX-SSE transition or false '
                'dependency; it is also limited to 128 bits')
    return out


def loop_simd_findings(loops, cfg, any_vectorised, _unused=None):
    """Loop-level SIMD findings. -> hazards."""
    out = []
    for L in loops:
        v = L.get('simd')
        if not v:
            continue
        k = L['_hk']
        if L['inner'] and v['packed'] == 0 and v['scalar_fp'] >= 1:
            sev = 'info' if any_vectorised else 'low'
            out.append({'k': k, 'kind': 'scalar-loop', 'sev': sev, 'loop': L['id'],
                        'msg': f'inner loop does scalar floating-point math ({v["scalar_fp"]} ops) and no packed '
                               'SIMD: it was not vectorised' + (' (another loop here is: if this is its remainder, '
                                                                'ignore it)' if any_vectorised else '')})
        ch = v.get('chain')
        if L['inner'] and ch:
            out.append({'k': k, 'kind': 'fp-chain', 'sev': 'low', 'loop': L['id'],
                        'msg': f'{ch["ops"]} floating-point add/FMA/min/max operations per iteration accumulate into '
                               f'{ch["reg"]}: one serial dependency chain, so the loop runs at ~{ch["ops"]} x the '
                               f'add latency (~3-4 cycles) per iteration instead of at throughput' +
                               (f' ({ch["accumulators"]} accumulators in total; keeping two FMA/add units busy at '
                                f'4-cycle latency takes ~8)' if ch['accumulators'] > 1 else '')})
        cr = v.get('crypto')
        if L['inner'] and cr and cr['ops'] >= 2 and 1 <= cr['streams'] <= 2:
            lat = 'aesenc/aesdec ~3-4 cycles' if cr['kind'] == 'aes' else 'pclmulqdq ~3-7 cycles'
            out.append({'k': k, 'kind': 'crypto-chain', 'sev': 'medium', 'loop': L['id'],
                        'msg': f'{cr["ops"]} {"AES rounds" if cr["kind"] == "aes" else "carry-less multiplies"} per '
                               f'iteration all work on {"one value" if cr["streams"] <= 1 else "two values"} carried around the loop: each '
                               f'waits for the previous one ({lat} latency), so the units sit mostly idle'})
        shuf = v.get('shuffles', 0) + v.get('lane_crossing', 0)
        if L['inner'] and v['packed'] and shuf >= 8 and shuf * 10 >= v['packed'] * 4:
            out.append({'k': k, 'kind': 'shuffle-bound', 'sev': 'low', 'loop': L['id'],
                        'msg': f'{shuf} of {v["packed"]} vector ops are shuffles/permutes/blends'
                               f' ({v.get("lane_crossing", 0)} lane-crossing): Intel cores run most of them on one port '
                               '(1 per cycle), so the loop may be shuffle-bound'})
        if v.get('vector_array'):
            out.append({'k': k, 'kind': 'vector-array', 'sev': 'high' if v['packed'] >= 2 else 'medium',
                        'loop': L['id'],
                        'msg': f'`{v["vector_array_var"]}` ({v["vector_array_size"]} bytes) is stored and loaded '
                               f'through memory {v["vector_array"]} time(s) per iteration: an array of vectors '
                               'indexed with values the compiler cannot resolve at compile time stays in memory'})
        vs = v.get('vector_stack', 0)
        simd_loop = v['packed'] >= 2 or (v['packed'] and v['width'] >= 256)
        if vs and simd_loop and (v['vregs'] >= v['vregs_max'] - 2 or L['calls']):
            why = (f'the loop calls {", ".join(L["calls"][:2])} and the SysV ABI has no callee-saved vector registers, '
                   'so every live vector is saved and restored around the call') if L['calls'] else \
                f'{v["vregs"]} of {v["vregs_max"]} vector registers are in use'
            out.append({'k': k, 'kind': 'vector-pressure', 'sev': 'high' if not L['calls'] else 'medium', 'loop': L['id'],
                        'msg': f'{vs} vector spill store(s)/reload(s) per iteration ({v["vector_spill_slots"]} '
                               f'stack slot(s)): {why}'})
    return out


# ==========================================================================
# llvm-mca: cycles per iteration for loops
# ==========================================================================
class MCA:
    TRIPLES = {'EM_X86_64': 'x86_64-unknown-linux-gnu', 'EM_386': 'i386-unknown-linux-gnu',
               'EM_AARCH64': 'aarch64-unknown-linux-gnu'}

    def __init__(self, exe, mcpu):
        self.exe = exe
        self.mcpu = mcpu or 'native'
        self.runs = 0
        self.cpu_name = self.mcpu
        if self.mcpu == 'native':
            try:
                v = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=10).stdout
                m = re.search(r'Host CPU:\s*(\S+)', v)
                if m:
                    self.cpu_name = f'native ({m.group(1)})'
            except Exception:
                pass

    def run(self, machine, objs, ks, cfg, budget):
        if machine not in self.TRIPLES or self.runs >= budget:
            return None
        lines = []
        for k in sorted(ks, key=lambda k: objs[k].address):
            o = objs[k]
            mn, ops = o.mnemonic, o.op_str
            if cfg.kind[k] in ('jump', 'cjump', 'call') and cfg.target[k] is not None:
                ops = re.sub(r'#?0x[0-9a-f]+$', '.Ltop', ops)
            lines.append(f'{mn} {ops}'.strip())
        header = ['.intel_syntax noprefix'] if machine in ('EM_X86_64', 'EM_386') else []
        dropped = []
        for _attempt in range(8):
            src = '\n'.join(header + ['.Ltop:'] + lines) + '\n'
            try:
                r = subprocess.run([self.exe, f'-mtriple={self.TRIPLES[machine]}', f'-mcpu={self.mcpu}',
                                    '-iterations=200', '-bottleneck-analysis', '-'],
                                   input=src, capture_output=True, text=True, timeout=60)
            except Exception as e:
                return {'error': str(e)}
            self.runs += 1
            if r.returncode == 0:
                break
            m = re.search(r'<stdin>:(\d+):', r.stderr)
            if not m:
                u = re.search(r'unsupported instruction.*?\n\s*note: instruction:\s*(.+)', r.stderr, re.S)
                if u:
                    ins = ' '.join(u.group(1).split())
                    return {'error': f'-mcpu={self.mcpu} does not support `{ins}`: this loop needs a newer ISA '
                                     f'than the target CPU has'}
                return {'error': r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'llvm-mca failed'}
            bad = int(m.group(1)) - 1 - len(header) - 1
            if not 0 <= bad < len(lines):
                return {'error': r.stderr.strip().splitlines()[0]}
            dropped.append(lines.pop(bad))
        else:
            return {'error': 'llvm-mca could not parse the loop body'}
        txt = r.stdout

        def num(label):
            m = re.search(rf'^{label}:\s*([\d.]+)', txt, re.M)
            return float(m.group(1)) if m else None
        it, cyc = num('Iterations'), num('Total Cycles')
        res = {'cycles_per_iter': round(cyc / it, 2) if it and cyc else None,
               'ipc': num('IPC'), 'uops_per_cycle': num('uOps Per Cycle'),
               'block_rthroughput': num('Block RThroughput'), 'instructions': len(lines),
               'cpu': self.cpu_name}
        bn = []
        m = re.search(r'^Cycles with backend pressure increase.*?(?=\n\n\S|\Z)', txt, re.M | re.S)
        if m:
            bn = [l.rstrip() for l in m.group(0).splitlines() if l.strip()][:14]
        elif 'No resource or data dependency bottlenecks discovered' in txt:
            bn = ['No resource or data dependency bottlenecks discovered.']
        res['bottleneck'] = bn
        if dropped:
            res['dropped'] = dropped
        return res


# ==========================================================================
# Per-function analysis model (feeds HTML, text, JSON, Markdown, checks, diff)
# ==========================================================================
def _plain_reg(text, fam):
    t = text.strip()
    return fam.get(t) if re.fullmatch(r'[a-z][a-z0-9]*', t) else None


def track_copies(machine, regnames, fam, cfg, objs, insns, events, out_vars):
    """Debug info gives each variable one home. When that home is a stack slot the compiler may still
    work on the value in a register: a reload (`mov esi, [rsp+0x1c]`) or the register it was just
    stored from. Follow those registers through the control flow until they are overwritten,
    clobbered by a call, or the slot gets a new value. Adds 'cp' segments to each variable."""
    n = len(objs)
    if not n:
        return
    x86 = machine in ('EM_X86_64', 'EM_386')
    gen, killv, shown = defaultdict(set), defaultdict(set), {}
    for e in events:
        k, o = e['_i'], objs[e['_i']]
        if e['k'] == 'store':
            killv[k].add(e['v'])
        if not e.get('_w') or (out_vars[e['v']].get('sz') or 0) > 16:
            continue
        mn = o.mnemonic
        movish = mn.startswith(('mov', 'vmov')) if x86 else mn.startswith(('ldr', 'ldur', 'str', 'stur', 'lw', 'sw', 'ld', 'sd'))
        if not movish:
            continue
        ops = o.op_str.split(', ')
        if x86:
            reg = _plain_reg(ops[0], fam) if e['k'] == 'load' else (_plain_reg(ops[1], fam) if len(ops) > 1 else None)
        else:
            reg = _plain_reg(ops[0], fam)
        if reg:
            gen[k].add((e['v'], reg))
            shown[(k, reg)] = (ops[0] if (not x86 or e['k'] == 'load') else ops[1]).strip()

    # register-to-register moves carry a copy along (mov rdi, rax after a reload into rax)
    moves = {}
    for k, o in enumerate(objs):
        mn = o.mnemonic
        if (x86 and mn in ('mov', 'movq', 'movd', 'movaps', 'movapd', 'movdqa', 'vmovaps', 'vmovapd', 'vmovdqa',
                           'movsd', 'movss')) or (not x86 and mn in ('mov', 'fmov')):
            ops = [x.strip() for x in o.op_str.split(', ')]
            if len(ops) == 2:
                d, s_ = _plain_reg(ops[0], fam), _plain_reg(ops[1], fam)
                if d and s_ and d != s_ and not (x86 and mn in ('movsd', 'movss') and '[' in o.op_str):
                    moves[k] = (d, s_, ops[0])

    def transfer(k, facts):
        w = cfg.writes[k]
        out = {f: 1 for f in facts if f[0] not in killv[k] and (w is not None and f[1] not in w)}
        mv = moves.get(k)
        if mv:
            for (v, r) in facts:
                if r == mv[1] and v not in killv[k]:
                    out[(v, mv[0])] = 1
        for g in gen[k]:
            out[g] = 1
        return out
    IN = must_dataflow(cfg, {}, transfer)
    for k, (d, _src, txt) in moves.items():
        shown.setdefault((k, d), txt)

    gens_by_var = defaultdict(list)
    for e in events:
        if gen[e['_i']]:
            gens_by_var[e['v']].append(e)
    # facts per instruction, grouped by variable (computed once, not once per variable)
    facts_by_var = defaultdict(dict)
    for k in range(n):
        for (x, r) in (IN[k] or {}):
            facts_by_var[x].setdefault(k, []).append(r)
    for vi, v in enumerate(out_vars):
        if vi not in facts_by_var:
            v['cp'] = []              # never reloaded into / kept in a register: nothing to follow
            continue
        stack_rows = []
        for s in v['segs']:
            if s['k'] == STACK:
                stack_rows.append((s['r0'], s['r1']))
        vf = facts_by_var[vi]
        cps, cur = [], None
        for k in sorted(vf):
            ri = insns[k][0]
            regs = sorted(vf[k]) if any(a <= ri <= b for a, b in stack_rows) else []
            if regs and cur and cur['_regs'] == regs and cur['_k'] == k - 1:
                cur['r1'], cur['_k'] = ri, k
                continue
            if not regs:
                cur = None
                continue
            srcs = [e for e in gens_by_var[vi] if e['_i'] < k and any((vi, r) in gen[e['_i']] for r in regs)]
            src = max(srcs, key=lambda e: e['_i']) if srcs else None
            if src is None:
                srcs_any = [e for e in gens_by_var[vi] if e['_i'] < k]
                src = max(srcs_any, key=lambda e: e['_i']) if srcs_any else None

            def name_for(r):
                defs = [m for m, mv in moves.items() if m < k and mv[0] == r] + \
                       [e['_i'] for e in gens_by_var[vi] if e['_i'] < k and (vi, r) in gen[e['_i']]]
                return shown.get((max(defs), r), r) if defs else r
            names = [name_for(r) for r in regs]
            cur = {'r0': ri, 'r1': ri, 'regs': names, '_regs': regs, '_k': k, '_k0': k,
                   'hl': sorted({a for r in regs for a in reg_aliases(machine, r)}),
                   'from': f'{objs[src["_i"]].address:x}' if src else None,
                   'how': src['k'] if src else None}
            cps.append(cur)
        v['cp'] = cps


def analyze_function(ctx, fdie, franges, fname, linkage, path, vars_):
    """Build the full model of one function. ctx: binary-wide context (see Binary)."""
    dw, md, frames, machine = ctx.dw, ctx.md, ctx.frames, ctx.machine
    cls = ctx.cls_for(fdie)
    regnames, fam, syms = ctx.regnames, ctx.fam, ctx.syms
    x86 = machine in ('EM_X86_64', 'EM_386')

    # ---- rows and instructions
    rows, insns, objs, blk_of, ranges_info = [], [], [], [], []
    last_src = None
    entry = fdie.attributes.get('DW_AT_entry_pc')
    entry = entry.value if entry is not None and isinstance(entry.value, int) else None
    first = next((r for r in franges if entry is not None and r[0] <= entry < r[1]), franges[0])
    ordered = [first] + sorted(r for r in franges if r != first)
    for bi, (lo, hi) in enumerate(ordered):
        code = code_bytes(dw.elf, lo, hi)
        sec = syms.section_of(lo)
        symn = syms.name_at(lo)
        cold = bool((sec and ('unlikely' in sec or 'cold' in sec)) or (symn and '.cold' in symn))
        label = ''
        if bi:
            label = (f'cold part of the function ({symn or hex(lo)} in {sec}): moved out of the hot path by the compiler'
                     if cold else f'separate code range at 0x{lo:x}' + (f' ({symn})' if symn else ''))
            rows.append({'t': 'g', 'x': label, 'cold': cold})
        ranges_info.append({'lo': lo, 'hi': hi, 'section': sec, 'symbol': symn, 'cold': cold})
        for insn in md.disasm(code, lo):
            src = dw.line_at(fdie.cu, insn.address)
            if src and src[1] and src != last_src:
                rows.append({'t': 's', 'f': os.path.basename(src[0]), 'l': src[1],
                             'x': dw.source_text(*src) or ''})
                last_src = src
            insns.append((len(rows), insn.address, insn.mnemonic, insn.op_str, bi))
            objs.append(insn)
            blk_of.append(bi)
            row = {'t': 'i', 'a': f'{insn.address:x}', 'm': insn.mnemonic, 'o': insn.op_str}
            if cold:
                row['cold'] = 1
            rows.append(row)
    n = len(objs)
    memops = [parse_memops(machine, o.mnemonic, o.op_str) for o in objs]
    cfg = CFG(objs, blk_of, machine, fam)
    sm = StackModel(machine, regnames, fam, frames, cfg, objs, memops)
    fb = frame_base(cls, fdie)
    src_of = [dw.line_at(fdie.cu, o.address) for o in objs]

    def src_str(k):
        s = src_of[k]
        return f'{os.path.basename(s[0])}:{s[1]}' if s and s[1] else None

    def src_text(k):
        s = src_of[k]
        return (dw.source_text(*s) or '').strip() if s and s[1] else ''

    # call targets
    call_names = {}
    for k, o in enumerate(objs):
        if cfg.kind[k] == 'call' and cfg.target[k] is not None:
            nm = syms.name_at(cfg.target[k])
            if nm:
                call_names[k] = nm
        elif cfg.kind[k] in ('icall', 'ijump'):
            for mo in memops[k]:
                if mo.base in ('rip',) and mo.index is None:
                    nm = syms.got.get(o.address + o.size + mo.disp)
                    if nm:
                        call_names[k] = nm
    dem = demangle([nm.split('@')[0] for nm in call_names.values()])
    for k, nm in call_names.items():
        pretty = dem(nm.split('@')[0]) + ('@plt' if nm.endswith('@plt') else '')
        rows[insns[k][0]]['cn'] = pretty

    # ---- where each variable lives, in CFA terms
    def cfa_ranges(loc, k, size):
        out = []
        for t in loc.targets:
            c = None
            if t[0] == 'fb' and fb:
                if fb[0] == 'cfa':
                    c = t[1]
                else:
                    b = sm.reg_cfa(fb[1], objs[k].address, k)
                    c = b + fb[2] + t[1] if b is not None else None
            elif t[0] == 'mem':
                kk = k
                if regnames.get(t[1]) == sm.sp and k < sm.body_k:
                    kk = sm.body_k        # an sp-relative home only means something once the frame is set up
                b = sm.reg_cfa(t[1], objs[kk].address, kk)
                c = b + t[2] if b is not None else None
            if c is not None:
                out.append([c, size or 1])
        return out

    def hits(k, rngs):
        o = objs[k]
        if o.mnemonic.startswith(('push', 'pop', 'call', 'ret')):
            return []
        out = []
        for mo in memops[k]:
            if mo.cfa is None:
                if mo.cfa_idx is not None:       # array element with a run-time index
                    for c, sz in rngs:
                        if sz > 1 and c <= mo.cfa_idx < c + sz:
                            out.append((mo.write, mo.read, False))
                continue
            w = mo.width or 1
            for c, sz in rngs:
                if mo.cfa < c + sz and c < mo.cfa + w:
                    out.append((mo.write, mo.read, mo.cfa == c and (mo.width or sz) >= sz))
        return out

    out_vars, events = [], []
    var_ranges = []          # (vi, cfa, size) for every stack home ever used
    by_addr = sorted((o.address, k) for k, o in enumerate(objs))
    addr_keys = [a for a, _ in by_addr]
    for vi, v in enumerate(vars_):
        segs, cur = [], None
        v.entry_at(0)                                     # builds the sorted range index
        # instruction -> first location entry covering it, visiting only covered instructions
        ent_of = {}
        for lo, hi, i in sorted(v._iv, key=lambda t: -t[2]):     # later entries first, earlier ones win
            for _, kk in by_addr[bisect.bisect_left(addr_keys, lo):bisect.bisect_left(addr_keys, hi)]:
                ent_of[kk] = i
        for k in sorted(ent_of):
            ri, addr, mn, ops, blk = insns[k]
            ei = ent_of[k]
            loc = v.entries[ei][2] if ei >= 0 else None
            if loc is None or loc.kind == GONE:
                cur = None
                continue
            if cur and cur['_e'] == ei and cur['_blk'] == blk and cur['_k'] == k - 1:
                cur['r1'], cur['_k'] = ri, k
                continue
            cr = cfa_ranges(loc, k, v.size) if loc.kind in (STACK, MEM) else []
            if loc.kind == MEM and cr:
                loc = Loc(STACK, loc.desc.replace('memory', 'stack'), loc.targets, loc.pieces)   # pointer that is really sp/fp-based
            elif loc.kind == STACK and not cr and loc.targets and all(t[0] == 'mem' for t in loc.targets):
                # rbp/x29 used as an ordinary register (no frame pointer): memory through a pointer, not the stack
                loc = Loc(MEM, loc.desc.replace('stack', 'memory'), loc.targets, loc.pieces)
            slots = [sm.fmt(c) for c, _ in cr]
            regs = [regnames.get(t[1], f'reg{t[1]}') for t in loc.targets if t[0] == 'reg']
            if getattr(v, 'vector', None) and len(regs) == 1:
                regs = [vec_reg(regs[0], v.size)]
            if loc.kind == REG or (regs and not slots):
                label = regs[0] if len(regs) == 1 else '{' + ','.join(regs) + '}'
            elif slots:
                label = ' '.join(s.replace(' ', '') for s in slots) + (' +' + ','.join(regs) if regs else '')
            elif loc.kind == VALUE:
                label = '= ' + loc.desc.replace('computed = ', '').replace('constant (folded away)', 'const')
                if len(label) > 40 or '(' in label and ')' not in label:
                    label = '= (computed from other values)' if len(label) > 40 else label
            else:
                label = loc.desc
            cur = {'r0': ri, 'r1': ri, 'k': loc.kind, 'lab': label, 'd': loc.desc,
                   'hl': sorted({a for r in regs for a in reg_aliases(machine, r)}),
                   'sl': slots, 'cr': cr, '_e': ei, '_blk': blk, '_k': k, '_k0': k, '_loc': loc,
                   **({'pc': [[pk, pd, pn] for pk, pd, pn in loc.pieces]} if loc.pieces else {})}
            segs.append(cur)
            for c, sz in cr:
                if is_local_slot(c):
                    var_ranges.append((vi, c, sz))

        for si, s in enumerate(segs):
            prev = segs[si - 1] if si and segs[si - 1]['_k'] == s['_k0'] - 1 else None
            if s['k'] == STACK and s['cr'] and (prev is None or prev['k'] != STACK or prev['cr'] != s['cr']):
                lookback = 60 if prev and prev['k'] == REG else 12
                for k in range(s['_k0'] - 1, max(-1, s['_k0'] - 1 - lookback), -1):
                    hh = [h for h in hits(k, s['cr']) if h[0]]
                    if hh:
                        events.append({'v': vi, 'k': 'store', '_i': k, '_w': any(h[2] for h in hh)})
                        break
            if prev and prev['k'] == STACK and prev['cr'] and s['k'] == REG and s['hl']:
                pat = re.compile(r'\b(' + '|'.join(map(re.escape, s['hl'])) + r')\b')
                for k in range(s['_k0'], max(-1, s['_k0'] - 12), -1):
                    dest, srcop = _dest_src(machine, objs[k].mnemonic, objs[k].op_str)
                    hh = [h for h in hits(k, prev['cr']) if h[1]]
                    if hh and pat.search(dest if x86 else objs[k].op_str):
                        events.append({'v': vi, 'k': 'load', '_i': k, '_w': any(h[2] for h in hh)})
                        break
        for s in segs:
            if s['k'] != STACK or not s['cr']:
                continue
            for k in range(s['_k0'], s['_k'] + 1):
                hh = hits(k, s['cr'])
                if any(h[0] for h in hh):
                    events.append({'v': vi, 'k': 'store', '_i': k, '_w': any(h[2] for h in hh if h[0])})
                if any(h[1] for h in hh):
                    events.append({'v': vi, 'k': 'load', '_i': k, '_w': any(h[2] for h in hh if h[1])})
        pct = v.percentages()
        vt = getattr(v, 'vector', None)
        ash = array_shape(v.die) if getattr(v, 'die', None) is not None else None
        out_vars.append({'n': v.name, 'inl': v.inlined_from, 'p': v.is_param, 'line': v.line, 'sz': v.size,
                         **({'vec': f'{vt[0] + " = " if vt[0] else ""}{vt[1]} x {vt[2]}'} if vt else {}),
                         **({'arr': list(ash)} if ash and v.size in (None, ash[0] * ash[1]) else {}),
                         'st': v.status, 'bd': {kk: round(p, 1) for kk, p in pct.items()}, 'segs': segs,
                         '_die': getattr(v, 'die', None)})

    # ---- canary slot and compiler temporaries (stack slots no variable owns)
    canary_slots = set()
    for k, o in enumerate(objs):
        if any(mo.seg in ('fs', 'gs') and mo.disp in (0x28, 0x14) for mo in memops[k]):
            reg = o.op_str.split(', ')[0]
            for j in range(k + 1, min(n, k + 4)):
                if objs[j].op_str.endswith(', ' + reg):
                    for mo in memops[j]:
                        if mo.write and mo.cfa is not None:
                            canary_slots.add(mo.cfa)
                if objs[j].op_str.startswith(reg + ', ') or objs[j].op_str.startswith(reg[1:] + ', '):
                    for mo in memops[j]:
                        if mo.read and mo.cfa is not None:
                            canary_slots.add(mo.cfa)

    def owned(c, w):
        return any(c < vc + vs and vc < c + w for _, vc, vs in var_ranges)
    slots = defaultdict(lambda: {'w': [], 'r': [], 'width': 0})
    for k, o in enumerate(objs):
        if o.mnemonic.startswith(('push', 'pop', 'call', 'ret', 'leave', 'enter')):
            continue
        for mo in memops[k]:
            if not is_local_slot(mo.cfa) or not mo.width or mo.cfa in canary_slots:
                continue
            if owned(mo.cfa, mo.width):
                continue
            sl = slots[mo.cfa]
            sl['width'] = max(sl['width'], mo.width)
            if mo.write:
                sl['w'].append(k)
            if mo.read:
                sl['r'].append(k)
    tmp_n = 0
    for c in sorted(slots, reverse=True):
        sl = slots[c]
        if not sl['w'] or not sl['r']:
            continue
        tmp_n += 1
        vi = len(out_vars)
        stores = sorted(set(sl['w']))
        loads = sorted(set(sl['r']))
        segs = []
        for i, ks in enumerate(stores):
            nxt = stores[i + 1] if i + 1 < len(stores) else n
            lds = [kl for kl in loads if ks < kl <= nxt]
            if not lds:
                continue
            k0, k1 = ks + 1, max(lds)
            lab = sm.fmt(c)
            segs.append({'r0': insns[k0][0], 'r1': insns[k1][0], 'k': STACK, 'lab': lab.replace(' ', ''),
                         'd': f'compiler temporary at {lab} (CFA{c:+d}); no source variable',
                         'hl': [], 'sl': [lab], 'cr': [[c, sl['width']]], '_k0': k0, '_k': k1})
        for ks in stores:
            events.append({'v': vi, 'k': 'store', '_i': ks, '_w': True})
        for kl in loads:
            events.append({'v': vi, 'k': 'load', '_i': kl, '_w': True})
        out_vars.append({'n': f'tmp{tmp_n}', 'tmp': True, 'inl': None, 'p': False, 'line': None,
                         'sz': sl['width'], 'st': 'STACK', 'bd': {STACK: 100.0}, 'segs': segs,
                         'slot': c})

    track_copies(machine, regnames, fam, cfg, objs, insns, events, out_vars)

    # ---- de-duplicate events, attach rows
    seen, evs = set(), []
    for e in sorted(events, key=lambda e: (e['_i'], e['v'], e['k'])):
        key = (e['_i'], e['v'], e['k'])
        if key not in seen:
            seen.add(key)
            e['r'] = insns[e['_i']][0]
            evs.append(e)
    events = evs

    def owner_of(c):
        for v in out_vars:
            for s in v['segs']:
                for cc, sz in s.get('cr', []):
                    if cc <= c < cc + sz:
                        return v['n'] if not v.get('tmp') else f'compiler temporary {v["n"]}'
        return None

    pretty = {k: rows[insns[k][0]].get('cn', nm) for k, nm in call_names.items()}
    hazards = find_hazards(machine, objs, cfg, memops, call_names, sm, pretty, jcc_mode(ctx.target_cpu))
    hazards += store_forwarding(objs, cfg, memops, owner_of)
    if machine == 'EM_X86_64':
        rv = vector_type(fdie)
        hazards += simd_hazards(objs, cfg, memops, call_names, pretty, ctx.target_cpu, ctx.binary_avx(),
                                bool(rv and rv[3] >= 32), ctx.vector_abi, ctx.legacy_sse_at)

    # ---- frame
    sp_offs = [sm.sp_cfa(k) for k in range(n)]
    known = [x for x in sp_offs if x is not None and x < ASP_HALF]
    known_al = [x for x in sp_offs if x is not None and x >= ASP_HALF]
    frame_bytes = -min(known) if known else None
    realign = None
    for o in objs:
        if o.mnemonic == 'and' and o.op_str.startswith(SP_NAME.get(machine, 'rsp') + ', '):
            try:
                realign = -int(o.op_str.split(', ')[1], 0) if int(o.op_str.split(', ')[1], 0) < 0 else \
                    (1 << 64) - int(o.op_str.split(', ')[1], 0)
            except ValueError:
                pass
    if known_al:
        # pushes above the realignment point + up to (alignment-1) padding + the aligned area
        frame_bytes = (frame_bytes or 0) + (ASP_BASE - min(known_al)) + ((realign or 16) - 1)
    has_calls = any(cfg.kind[k] in ('call', 'icall') for k in range(n))
    layout = []
    if x86 and machine == 'EM_X86_64':
        layout.append({'what': 'return address', 'off': -8, 'size': 8})
    saved = {}
    for k in range(n):        # callee-saved pushes, wherever shrink-wrapping put them
        if objs[k].mnemonic == 'push' and sp_offs[k] is not None and objs[k].op_str in fam and \
                (sp_offs[k] - 8) not in saved:
            saved[sp_offs[k] - 8] = objs[k].op_str
    for off, reg in saved.items():
        layout.append({'what': f'saved {reg}', 'off': off, 'size': 8})
    for v in out_vars:
        rs = {(c, sz) for s in v['segs'] for c, sz in s.get('cr', []) if is_local_slot(c)}
        for c, sz in sorted(rs):
            ent = {'what': ('compiler temporary ' if v.get('tmp') else '') + v['n'], 'off': c, 'size': sz, 'var': True}
            if c >= ASP_HALF:
                ent.update(off=c - ASP_BASE, base='aligned sp')
            layout.append(ent)
    for c in sorted(canary_slots):
        ent = {'what': 'stack-protector canary', 'off': c, 'size': 8}
        if c >= ASP_HALF:
            ent.update(off=c - ASP_BASE, base='aligned sp')
        layout.append(ent)
    for e in layout:
        if e.get('base'):
            e['what'] += ' (realigned area: offset from the aligned stack pointer)'
    layout.sort(key=lambda e: (e.get('base') is not None, -e['off']))
    red_zone = False
    if not has_calls:
        for k in range(n):
            if sp_offs[k] is None:
                continue
            if any(mo.cfa is not None and mo.cfa < sp_offs[k] for mo in memops[k]):
                red_zone = True
                break
    frame = {'realign': realign, 'bytes': frame_bytes, 'pages': (frame_bytes + 4095) // 4096 if frame_bytes else 0,
             'lines': (frame_bytes + 63) // 64 + (1 if frame_bytes and frame_bytes % 64 else 0) if frame_bytes else 0,
             'pushes': sum(1 for e in layout if e['what'].startswith('saved ')),
             'leaf': not has_calls, 'red_zone': red_zone, 'layout': layout,
             'canary': bool(canary_slots)}
    if frame_bytes and frame_bytes > 4096:
        hazards.append({'k': 0, 'kind': 'large-frame', 'sev': 'medium',
                        'msg': f'{frame_bytes}-byte stack frame spans {frame["pages"]} pages: a cold call can '
                               f'take page faults and TLB misses touching it'})

    # ---- loops
    loops = []
    backedge_rows = set()
    for li, L in enumerate(cfg.loops):
        ks = cfg.insns_of_loop(li)
        hdr_k = cfg.blocks[L['header']][0]
        for k in ks:
            for t in cfg.succ[k]:
                if t == hdr_k:
                    backedge_rows.add(insns[k][0])
        nbytes = sum(objs[k].size for k in ks)
        calls = sorted({rows[insns[k][0]].get('cn', '?') for k in ks if cfg.kind[k] in ('call', 'icall')})
        lo_addr = min(objs[k].address for k in ks)
        line_k = hdr_k if src_str(hdr_k) else next(
            (k for k in sorted(ks, key=lambda k: objs[k].address) if src_str(k)), hdr_k)
        loops.append({'id': li, 'header': f'{objs[hdr_k].address:x}', 'hdr_row': insns[hdr_k][0],
                      'depth': L['depth'], 'parent': L['parent'], 'inner': L['inner'],
                      'insns': len(ks), 'bytes': nbytes, 'line': src_str(line_k), 'src': src_text(line_k),
                      'calls': calls, 'align': objs[hdr_k].address % 64,
                      'lines64': (lo_addr + nbytes - 1) // 64 - lo_addr // 64 + 1,
                      '_ks': ks, '_hk': hdr_k})
        loops[-1]['rows'] = sorted(insns[k][0] for k in ks)
        if x86:
            sv = loop_simd(objs, memops, ks, hdr_k)
            if sv:
                loops[-1]['simd'] = sv
    # A stack home that no instruction of a call-free loop reads or writes: inside that loop the variable is
    # either unused or worked on in registers the debug info does not describe (GCC keeps an addressable
    # array's DWARF location on its stack copy while the loop runs on ymm copies of the elements).
    for v in out_vars:
        if v.get('tmp'):
            continue
        for L in loops:
            if L['calls']:
                continue
            hr = L['hdr_row']
            seg = next((sg for sg in v['segs'] if sg['k'] == STACK and sg['cr'] and sg['r0'] <= hr <= sg['r1']), None)
            if seg is not None and not any(hits(k, seg['cr']) for k in L['_ks']):
                v.setdefault('idle', []).append(L['id'])
    if x86:
        # who owns the vector-sized stack slots each loop touches: spills/temporaries (register pressure) vs a
        # source array of vectors that stays in memory
        def slot_var(c):
            for v in out_vars:
                for sg in v['segs']:
                    for cc, sz in sg.get('cr', []):
                        if cc <= c < cc + sz:
                            return v
            return None
        for L in loops:
            sv = L.get('simd')
            if not sv:
                continue
            st, ld = sv.pop('_st'), sv.pop('_ld')
            press, arr = {}, defaultdict(int)
            for c in set(st) | set(ld):
                v = slot_var(c)
                if v is not None and not v.get('tmp') and not v.get('vec') and (v.get('sz') or 0) > 16:
                    if c in st and c in ld:
                        arr[v['n']] += st[c] + ld[c]
                    continue
                if c in ld and (c in st or v is None or v.get('tmp') or v.get('vec')):
                    press[c] = st.get(c, 0) + ld[c]          # spilled, or a spilled invariant reloaded
            sv.pop('vector_stack', None)
            sv.pop('vector_spill_slots', None)
            if press:
                sv['vector_stack'] = sum(press.values())
                sv['vector_spill_slots'] = len(press)
            if arr:
                name = max(arr, key=arr.get)
                sv['vector_array'], sv['vector_array_var'] = arr[name], name
                sv['vector_array_size'] = next((v.get('sz') for v in out_vars if v['n'] == name), None)
            sv['summary'] = simd_summary(sv)
        hazards += loop_simd_findings(loops, cfg, any(L.get('simd') and L['simd']['packed'] for L in loops), None)
    for L in loops:
        if L['inner'] and L['bytes'] <= 64 and L['align'] % 16 and x86:
            hazards.append({'k': cfg.blocks[cfg.loops[L['id']]['header']][0], 'kind': 'loop-align', 'sev': 'info',
                            'msg': f'{L["bytes"]}-byte inner loop starts at offset {L["align"]} within a 64-byte line '
                                   f'and spans {L["lines64"]} lines; -falign-loops=32/64 may help a tiny hot loop'})
    if ctx.mca:
        for L in sorted(loops, key=lambda L: (-L['depth'], L['id'])):
            if (L['inner'] or ctx.mca_all) and L['insns'] <= 600:
                res = ctx.mca.run(machine, objs, L['_ks'], cfg, ctx.mca_budget)
                if res:
                    L['mca'] = res
                    notes = []
                    if L['calls']:
                        notes.append('loop calls ' + ', '.join(L['calls'][:4]) + ': time inside callees is not included')
                    if any(_WEAK_STORE.match(objs[k].mnemonic) for k in L['_ks']):
                        notes.append('the loop has non-temporal/direct stores: llvm-mca models them as ordinary '
                                     'cached stores, so the real cost (memory bandwidth, write-combining) is higher')
                    if any(_GATHER.match(objs[k].mnemonic) or _SCATTER.match(objs[k].mnemonic) for k in L['_ks']):
                        notes.append('gathers/scatters: llvm-mca does not include microcode mitigations (Downfall/GDS)')
                    if notes:
                        res['note'] = '; '.join(notes)

    # per-row loop info for the gutter
    for k in range(n):
        d = cfg.depth[k]
        if d:
            r = rows[insns[k][0]]
            r['d'] = d
            r['L'] = cfg.loop_of[k]
    for L in loops:
        rows[L['hdr_row']]['lh'] = L['id']
    for r in backedge_rows:
        rows[r]['be'] = 1

    # ---- memory operands per row (for highlighting), hazards per row
    for k in range(n):
        mo = [[m.start, m.end, m.cfa if m.cfa is not None else m.cfa_idx, m.width or 1]
              for m in memops[k] if m.cfa is not None or m.cfa_idx is not None]
        if mo:
            rows[insns[k][0]]['mo'] = mo
    for h in hazards:
        h['r'] = insns[h['k']][0]

    # ---- heat
    heat = None
    if ctx.heat:
        counts = [ctx.heat.counts.get(o.address, 0) for o in objs]
        tot = sum(counts)
        for k, c in enumerate(counts):
            if c:
                rows[insns[k][0]]['h'] = c
        heat = {'total': tot, 'share': (100.0 * tot / ctx.heat.total_bin) if ctx.heat.total_bin else 0.0,
                'unit': ctx.heat.unit, 'max': max(counts) if counts else 0, 'bin_total': ctx.heat.total_bin}
        for L in loops:
            L['heat'] = sum(counts[k] for k in L['_ks'])
            own = [k for k in L['_ks'] if cfg.loop_of[k] == L['id']]     # not counting nested loops
            L['heat_self'], L['insns_self'] = sum(counts[k] for k in own), len(own)
    inl_map = InlineMap(dw, fdie)
    for L in loops:
        del L['_ks']
        hk = L.pop('_hk')
        # a loop header inside an inlined library/intrinsic header: name the user's line too
        lk = hk if src_of[hk] and src_of[hk][1] else next(
            (k for k in sorted(range(n), key=lambda k: objs[k].address)
             if cfg.loop_of[k] is not None and src_of[k] and src_of[k][1] and objs[k].address >= objs[hk].address), hk)
        u = inl_map.at(objs[lk].address, src_of[lk])
        if u and u.get('user_src') and u['user_src'] != L['line']:
            L['lib_line'], L['line'], L['src'] = L['line'], u['user_src'], u['user_text']

    F = {'name': fname, 'linkage': linkage, 'file': os.path.basename(path) if path else '', 'path': path,
         'line': dw.attr_via_origin(fdie, 'DW_AT_decl_line'), 'addr': f'{ordered[0][0]:x}',
         'size': sum(hi - lo for lo, hi in franges), 'rows': rows, 'vars': out_vars, 'ev': events,
         'loops': loops, 'hz': hazards, 'frame': frame, 'heat': heat, 'ranges': ranges_info,
         'isa': [feature_label(f) for f in sorted_features(implied_away(function_isa(objs)))] if x86 else [],
         'producer': ctx.producer_of(fdie)}
    F['_objs'], F['_insns'], F['_cfg'], F['_src'], F['_srctext'] = objs, insns, cfg, src_str, src_text
    F['_dw_line'] = lambda k: src_of[k]
    F['_inl'] = inl_map
    F['findings'] = make_findings(F, ctx)
    return F


# ==========================================================================
# Inline chains: from an instruction in inlined std:: code back to the user's own call site
# ==========================================================================
def _qual_func_name(die):
    """Namespace/class-qualified name of a function DIE (following abstract_origin)."""
    d, seen = die, 0
    while d is not None and 'DW_AT_name' not in d.attributes and seen < 8:
        nxt = None
        for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
            if k in d.attributes:
                nxt = d.get_DIE_from_attribute(k)
                break
        d, seen = nxt, seen + 1
    if d is None:
        return '?'
    # a member function's definition may hang off the CU; its declaration sits in the class
    if 'DW_AT_specification' in d.attributes:
        try:
            d = d.get_DIE_from_attribute('DW_AT_specification')
        except Exception:
            pass
    name = d.attributes['DW_AT_name'].value.decode(errors='replace') if 'DW_AT_name' in d.attributes else '?'
    parts = [name]
    p = d.get_parent()
    while p is not None and p.tag != 'DW_TAG_compile_unit':
        if p.tag in ('DW_TAG_namespace', 'DW_TAG_class_type', 'DW_TAG_structure_type', 'DW_TAG_union_type'):
            n = p.attributes.get('DW_AT_name')
            parts.append(n.value.decode(errors='replace') if n else '(anonymous)')
        p = p.get_parent()
    return '::'.join(reversed(parts))


def short_name(name):
    """Drop template arguments: std::priority_queue<std::pair<...>, ...>::push -> std::priority_queue::push."""
    out, depth = [], 0
    for ch in name or '':
        if ch == '<':
            depth += 1
        elif ch == '>' and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return ''.join(out).replace('operator', 'operator ').replace('operator  ', 'operator ').strip()


def where_str(f, with_text=True):
    """'stl_heap.h:231 (from your code at workload.cpp:87 `pq.pop();`, inlined via std::priority_queue::pop
    → std::pop_heap)' for a finding; just its source when it is already in user code."""
    src = f.get('src') or ('0x' + f['addr'])
    if not f.get('user_src') or f.get('user_src') == f.get('src'):
        return src
    via = ' → '.join(reversed(f.get('inlined_via') or []))
    txt = f' `{f["user_text"]}`' if with_text and f.get('user_text') else ''
    return f'{src} (your code: {f["user_src"]}{txt}' + (f'; inlined via {via}' if via else '') + ')'


class InlineMap:
    """For any address in a function: the chain of inlined calls it sits in, innermost first, and
    the first source location that is in the user's own code (not a system header)."""

    def __init__(self, dw, fdie):
        self.dw = dw
        self.frames = []        # (lo, hi, depth, callee, call_path, call_line)

        def walk(die, depth):
            for c in die.iter_children():
                if c.tag == 'DW_TAG_inlined_subroutine':
                    cf, cl = c.attributes.get('DW_AT_call_file'), c.attributes.get('DW_AT_call_line')
                    path = dw.file_name(c.cu, cf.value) if cf is not None else None
                    name = short_name(_qual_func_name(c))
                    for lo, hi in dw.ranges(c):
                        self.frames.append((lo, hi, depth, name, path, cl.value if cl is not None else None))
                    walk(c, depth + 1)
                elif c.tag == 'DW_TAG_lexical_block':
                    walk(c, depth)
        walk(fdie, 0)
        self._cache = {}

    def at(self, addr, here):
        """here = (path, line) from the line table. -> {'user_src', 'via': [callee, ...]} (innermost
        first) or None when the instruction is already in user code and not inlined."""
        if addr in self._cache:
            return self._cache[addr]
        chain = sorted((f for f in self.frames if f[0] <= addr < f[1]), key=lambda f: -f[2])
        res = None
        if chain:
            via, loc = [], here
            user = None
            if loc and loc[0] and not is_system(loc[0]):
                user = loc
            for f in chain:
                if user:
                    break
                via.append(f[3])
                if f[4] and f[5] and not is_system(f[4]):
                    user = (f[4], f[5])
            via = [v for i, v in enumerate(via) if i == 0 or v != via[i - 1]]
            res = {'via': via,
                   'user_src': f'{os.path.basename(user[0])}:{user[1]}' if user else None,
                   'user_text': (self.dw.source_text(*user) or '').strip() if user else ''}
            if not via:
                res = None
        self._cache[addr] = res
        return res


# ==========================================================================
# Findings: everything worth a look, ranked
# ==========================================================================
def make_findings(F, ctx):
    objs, insns, cfg = F['_objs'], F['_insns'], F['_cfg']
    rows = F['rows']
    out = []
    heat_tot = F['heat']['total'] if F['heat'] else 0

    loops = F['loops']

    def base(k, kind, sev, msg, **kw):
        d = {'kind': kind, 'sev': sev, 'addr': f'{objs[k].address:x}', 'row': insns[k][0],
             'src': F['_src'](k), 'line_text': F['_srctext'](k), 'depth': cfg.depth[k], 'msg': msg,
             'asm': f'{objs[k].mnemonic} {objs[k].op_str}'.strip()}
        if cfg.loop_of[k] is not None:
            d['loop'] = cfg.loop_of[k]
        inl = F['_inl'].at(objs[k].address, F['_dw_line'](k))
        if inl:
            d['inlined_via'] = inl['via']
            if inl['user_src']:
                d['user_src'] = inl['user_src']
                d['user_text'] = inl['user_text']
        h = rows[insns[k][0]].get('h', 0)
        if F['heat']:
            if kw.get('loop') is not None:      # a finding about a whole loop: the loop's samples
                LL = loops[kw['loop']]
                h = LL.get('heat_self', LL.get('heat', 0)) if not LL.get('inner') else LL.get('heat', 0)
            d['heat'] = h
            d['heat_pct'] = round(100.0 * h / heat_tot, 1) if heat_tot else 0.0
            # samples skid between neighbouring instructions: inside a loop, rank by at least the loop's
            # average per instruction, so a reload in a hot loop is not buried because no sample hit it exactly
            L = loops[d['loop']] if d.get('loop') is not None and d['loop'] < len(loops) else None
            d['_rank_heat'] = max(h, (L.get('heat_self', L.get('heat', 0)) / max(1, L.get('insns_self', L['insns'])))
                                  if L else 0)
        d.update(kw)
        out.append(d)

    # spills / reloads of variables and temporaries
    for e in F['ev']:
        v = F['vars'][e['v']]
        k = e['_i']
        if (v.get('sz') or 0) > 16 and not v.get('tmp') and not v.get('vec'):
            continue          # element traffic of arrays/structs is normal memory access (SIMD vectors are values)
        slot = next((s['sl'][0] for s in v['segs'] if s.get('sl') and s['r0'] <= e['r'] <= s['r1']),
                    next((s['sl'][0] for s in v['segs'] if s.get('sl')), 'its stack slot'))
        mo = rows[insns[k][0]].get('mo')
        if mo:      # quote the operand exactly as this instruction spells it ([rbp - 0xf0], not [rsp + 0x1a0])
            op = objs[k].op_str
            slot = op[mo[0][0]:mo[0][1]] if 0 <= mo[0][0] < mo[0][1] <= len(op) else slot
        who = f'compiler temporary {v["n"]} (no source variable)' if v.get('tmp') else f'`{v["n"]}`'
        d = cfg.depth[k]
        if e['k'] == 'load':
            kind = 'reload-in-loop' if d else 'reload'
            sev = 'high' if d else 'info'
            msg = f'{who} reloaded from {slot}' + (f' inside a loop (depth {d})' if d else '')
        else:
            kind = 'spill-in-loop' if d else 'spill'
            sev = 'medium' if d else 'info'
            msg = f'{who} stored to {slot}' + (f' inside a loop (depth {d})' if d else '')
        extra = {}
        lp = cfg.loop_of[k]
        lsimd = F['loops'][lp].get('simd') if lp is not None and lp < len(F['loops']) else None
        if (v.get('vec') and (v.get('sz') or 0) >= 16) or \
                (v.get('tmp') and (v.get('sz') or 0) >= 16 and lsimd and
                 (lsimd['packed'] >= 2 or (lsimd['packed'] and lsimd['width'] >= 256))):
            extra['hint'] = HINTS['vector-pressure']
        base(k, kind, sev, msg, var=v['n'], tmp=bool(v.get('tmp')), **extra)
    for h in F['hz']:
        k = h['k']
        sev = h['sev']
        d = cfg.depth[k]
        if d and sev in ('low', 'medium') and h['kind'] in ('div', 'atomic', 'heavy-call', 'sf-trip', 'sf-stall',
                                                              'indirect-call', 'jcc-erratum', 'fp-div', 'tls',
                                                              'gather', 'scatter', 'compress-store'):
            sev = {'low': 'medium', 'medium': 'high'}[sev]
        msg = h['msg'] + (f' [in a loop, depth {d}]' if d and h.get('loop') is None else '')
        base(k, h['kind'], sev, msg, **({'loop': h['loop']} if h.get('loop') is not None else {}))
    for k in range(len(objs)):
        if cfg.kind[k] in ('call', 'icall') and cfg.depth[k]:
            nm = rows[insns[k][0]].get('cn')
            base(k, 'call-in-loop', 'medium', f'call to {nm or "an unknown target"} inside a loop (depth '
                 f'{cfg.depth[k]}): caller-saved registers die here, so live values must be spilled or kept '
                 f'in callee-saved registers')
    rl = [f for f in out if f['kind'] in ('reload-in-loop', 'spill-in-loop')]
    if len(rl) >= 40:
        per_var = defaultdict(int)
        for f in rl:
            per_var[f.get('var')] += 1
        top = sorted(per_var.items(), key=lambda t: -t[1])[:6]
        nvars = len(per_var)
        base(0, 'pressure-hotspot', 'high',
             f'register pressure throughout this function: {len(rl)} spills/reloads inside loops across {nvars} '
             f'variables/temporaries in {len(F["loops"])} loops ({F["size"]} bytes of code). Most affected: ' +
             ', '.join(f'`{n}` ({c})' for n, c in top) +
             '. Individual issues below are symptoms of the same cause')
    for L in F['loops']:
        m = L.get('mca')
        if m and m.get('cycles_per_iter') is not None:
            k = next(i for i, t in enumerate(insns) if t[0] == L['hdr_row'])
            base(k, 'loop-estimate', 'info',
                 f'loop at {L["line"] or L["header"]} ({L["insns"]} instructions): ~{m["cycles_per_iter"]} cycles/iteration '
                 f'on {m["cpu"]} (llvm-mca, assumes L1 hits and perfect prediction)', loop=L['id'])
    bin_tot = F['heat']['bin_total'] if F['heat'] else 0
    for f in out:
        if bin_tot:
            # with a profile, what actually runs dominates: cold code sinks, hot code rises
            f['heat_all_pct'] = round(100.0 * f.get('heat', 0) / bin_tot, 2)
            w = SEV_W[f['sev']] * (1 + 0.5 * f['depth']) * \
                (0.2 + 20 * math.sqrt(f.get('_rank_heat', f.get('heat', 0)) / bin_tot))
        else:
            w = SEV_W[f['sev']] * (1 + f['depth'])
        f['score'] = round(w, 3)
    hot = [f for f in out if f['kind'] == 'pressure-hotspot']
    if hot:     # the summary ranks just above the strongest of its symptoms
        hot[0]['score'] = round(1.6 * max(f['score'] for f in out if f['kind'] in ('reload-in-loop', 'spill-in-loop')), 3)
    out.sort(key=lambda f: (-f['score'], int(f['addr'], 16)))
    return out


# ==========================================================================
# Heat: perf samples or callgrind instruction counts
# ==========================================================================
class Heat:
    def __init__(self, unit, source):
        self.counts = defaultdict(int)     # file address -> count
        self.unit, self.source = unit, source
        self.total_all = 0                 # everything in the profile
        self.total_bin = 0                 # what landed in this binary and was resolved
        self.notes = []


_PERF_RE = re.compile(r'(?:^|\s)([0-9a-f]+)\s+(\S+?)\+0x([0-9a-f]+)\s+\(([^)]*)\)')


def heat_from_perf_script(text, binary, syms, source, name=None):
    """Parse `perf script` output. Needs the sym+offset and dso fields (the default format has them);
    run with --no-demangle so C++ names have no spaces. With call chains (-g), only the first frame of
    each sample counts."""
    h = Heat('samples', source)
    blocks = [b for b in re.split(r'\n\s*\n', text) if b.strip()]
    callchains = len(blocks) > 1
    base = name or os.path.basename(binary)
    real = os.path.realpath(binary)
    unresolved = 0
    seen = defaultdict(int)
    for b in blocks:
        ms = [m for line in b.splitlines() for m in [_PERF_RE.search(line)] if m]
        if callchains:
            ms = ms[:1]
        for m in ms:
            h.total_all += 1
            dso = m.group(4).strip()
            if os.path.basename(dso) != base and os.path.realpath(dso) != real:
                seen[os.path.basename(dso)] += 1
                continue
            addr = syms.by_name.get(m.group(2))
            if addr is None:
                unresolved += 1
                continue
            h.counts[addr + int(m.group(3), 16)] += 1
            h.total_bin += 1
    if unresolved:
        h.notes.append(f'{unresolved} samples in this binary had symbols regspill could not match '
                       f'(was perf script run with --no-demangle?)')
    if not h.total_all:
        h.notes.append('no samples with "symbol+offset (dso)" fields found; generate with: '
                       'perf script --no-demangle -F ip,sym,symoff,dso')
    elif not h.total_bin:
        top = ', '.join(f'{k} ({v})' for k, v in sorted(seen.items(), key=lambda t: -t[1])[:5])
        h.notes.append(f'no samples matched "{base}"; the profile has samples in: {top}. '
                       f'If the profiled binary had another name, pass --profile-name')
    return h


def heat_from_perf_data(path, binary, syms, perf_exe, name=None):
    exe = perf_exe or shutil.which('perf')
    if not exe:
        sys.exit('--perf: perf not found. Install it, pass --perf-bin, or give text from '
                 '`perf script --no-demangle -F ip,sym,symoff,dso` with --perf-script')
    r = subprocess.run([exe, 'script', '-i', path, '--no-demangle', '-G', '-F', 'ip,sym,symoff,dso'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'--perf: perf script failed: {r.stderr.strip()[:400]}')
    h = heat_from_perf_script(r.stdout, binary, syms, f'perf ({os.path.basename(path)})', name)
    try:
        ev = subprocess.run([exe, 'evlist', '-i', path], capture_output=True, text=True, timeout=30).stdout.split()
    except Exception:
        ev = []
    if ev:
        h.source += ', event ' + ','.join(ev)
        if not any(re.search(r':\w*[pP]', e) for e in ev):
            h.notes.append(f'profile event {",".join(ev)} is not precise: samples can land a few instructions after '
                           f'the one that was slow. For instruction-level heat record with -e cycles:pp (Intel) or '
                           f'-e cycles:p (AMD), where the hardware supports it')
    return h


_CG_NAME = re.compile(r'^\((\d+)\)(?:\s+(.*))?$')


def heat_from_callgrind(path, binary, syms, name=None):
    """Parse callgrind.out written with --dump-instr=yes (and ideally --demangle=no)."""
    h = Heat('instructions executed', f'callgrind ({os.path.basename(path)})')
    positions = ['line']
    names = {'ob': {}, 'fl': {}, 'fn': {}}
    space = {'ob': 'ob', 'cob': 'ob', 'fl': 'fl', 'fi': 'fl', 'fe': 'fl', 'cfi': 'fl', 'cfl': 'fl',
             'fn': 'fn', 'cfn': 'fn'}
    cur_ob = cur_fn = None
    last = None
    skip = False
    base = name or os.path.basename(binary)
    raw = defaultdict(int)
    fn_min = {}
    seen = defaultdict(int)
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line or line.startswith('#'):
                continue
            if line.startswith('positions:'):
                positions = line.split(':', 1)[1].split()
                last = [0] * len(positions)
                continue
            c0 = line[0]
            if c0.isalpha():
                key, _, val = line.partition('=')
                if key in space:
                    m = _CG_NAME.match(val.strip())
                    if m:
                        nm = names[space[key]].setdefault(m.group(1), m.group(2) or '')
                        if m.group(2):
                            names[space[key]][m.group(1)] = nm = m.group(2)
                    else:
                        nm = val.strip()
                    if key == 'ob':
                        cur_ob = nm
                    elif key == 'fn':
                        cur_fn = nm
                elif key == 'calls':
                    skip = True
                continue
            if last is None:
                last = [0] * len(positions)
            toks = line.split()
            if len(toks) < len(positions):
                continue
            pos = []
            for i, t in enumerate(toks[:len(positions)]):
                if t == '*':
                    pos.append(last[i])
                elif t[0] in '+-':
                    pos.append(last[i] + int(t, 0))
                else:
                    pos.append(int(t, 0))
            last = pos
            if skip:
                skip = False
                continue
            cost = int(toks[len(positions)]) if len(toks) > len(positions) else 0
            h.total_all += cost
            if 'instr' not in positions or not cur_ob or os.path.basename(cur_ob) != base:
                if cur_ob:
                    seen[os.path.basename(cur_ob)] += cost
                continue
            a = pos[positions.index('instr')]
            raw[a] += cost
            if cur_fn:
                fn_min[cur_fn] = min(fn_min.get(cur_fn, a), a)
    if 'instr' not in positions:
        h.notes.append('this callgrind file has no instruction addresses: record with --dump-instr=yes')
        return h
    if not raw:
        top = ', '.join(f'{k}' for k, v in sorted(seen.items(), key=lambda t: -t[1])[:5])
        h.notes.append(f'no instructions matched "{base}"; the profile covers: {top}. '
                       f'If the profiled binary had another name, pass --profile-name')
    votes = defaultdict(int)
    for fn, a in fn_min.items():
        s = syms.by_name.get(fn.split('(')[0].strip()) or syms.by_name.get(fn)
        if s is not None:
            votes[a - s] += 1
    bias = max(votes, key=votes.get) if votes else 0
    if not votes:
        h.notes.append('could not work out where the binary was loaded (record with --demangle=no); '
                       'assuming no load offset')
    for a, c in raw.items():
        h.counts[a - bias] += c
        h.total_bin += c
    return h


# ==========================================================================
# Struct layouts (pahole-style)
# ==========================================================================
RECORD_TAGS = ('DW_TAG_structure_type', 'DW_TAG_class_type', 'DW_TAG_union_type')
WRAP_TAGS = ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type', 'DW_TAG_restrict_type',
             'DW_TAG_pointer_type', 'DW_TAG_reference_type', 'DW_TAG_rvalue_reference_type',
             'DW_TAG_array_type', 'DW_TAG_atomic_type')


def _type_of(die):
    d, seen = die, 0
    while d is not None and 'DW_AT_type' not in d.attributes and seen < 8:
        nxt = None
        for k in ('DW_AT_abstract_origin', 'DW_AT_specification'):
            if k in d.attributes:
                nxt = d.get_DIE_from_attribute(k)
                break
        d, seen = nxt, seen + 1
    try:
        return d.get_DIE_from_attribute('DW_AT_type') if d is not None and 'DW_AT_type' in d.attributes else None
    except Exception:
        return None


def records_reachable(die, depth=0):
    """Struct/class/union types a variable's type leads to (through pointers, refs, arrays, typedefs,
    and one level of template arguments, so std::vector<Order> leads to Order)."""
    out = []
    t = _type_of(die)
    hops = 0
    while t is not None and t.tag in WRAP_TAGS and hops < 16:
        t = _type_of(t)
        hops += 1
    if t is None or t.tag not in RECORD_TAGS:
        return out
    if 'DW_AT_declaration' in t.attributes:
        return out
    out.append(t)
    if depth == 0:
        for c in t.iter_children():
            if c.tag == 'DW_TAG_template_type_param':
                out.extend(records_reachable(c, depth + 1))
    return out


def qualified_name(die):
    parts = []
    d = die
    while d is not None and d.tag != 'DW_TAG_compile_unit':
        if d.tag in RECORD_TAGS + ('DW_TAG_namespace',):
            n = d.attributes.get('DW_AT_name')
            parts.append(n.value.decode(errors='replace') if n else ('(anonymous)'))
        d = d.get_parent()
    return '::'.join(reversed(parts)) or '(anonymous)'


def type_name(die, hops=0):
    t = _type_of(die)
    if t is None:
        return 'void'
    if hops > 12:
        return '...'
    n = t.attributes.get('DW_AT_name')
    nm = n.value.decode(errors='replace') if n else None
    if t.tag in ('DW_TAG_pointer_type',):
        return type_name(t, hops + 1) + '*'
    if t.tag in ('DW_TAG_reference_type',):
        return type_name(t, hops + 1) + '&'
    if t.tag in ('DW_TAG_rvalue_reference_type',):
        return type_name(t, hops + 1) + '&&'
    if t.tag == 'DW_TAG_const_type':
        return 'const ' + type_name(t, hops + 1)
    if t.tag == 'DW_TAG_volatile_type':
        return 'volatile ' + type_name(t, hops + 1)
    if t.tag == 'DW_TAG_array_type':
        dims = ''
        for sub in t.iter_children():
            if sub.tag == 'DW_TAG_subrange_type':
                a = sub.attributes
                cnt = a['DW_AT_count'].value if 'DW_AT_count' in a else (
                    a['DW_AT_upper_bound'].value + 1 if 'DW_AT_upper_bound' in a else '')
                dims += f'[{cnt}]'
        return type_name(t, hops + 1) + dims
    if t.tag in RECORD_TAGS:
        return qualified_name(t)
    return nm or t.tag.replace('DW_TAG_', '')


def _member_offset(m):
    a = m.attributes.get('DW_AT_data_member_location')
    if a is None:
        if 'DW_AT_data_bit_offset' in m.attributes:
            return m.attributes['DW_AT_data_bit_offset'].value // 8
        return 0 if m.get_parent() is not None and m.get_parent().tag == 'DW_TAG_union_type' else None
    v = a.value
    if isinstance(v, int):
        return v
    if isinstance(v, list) and v and v[0] == 0x23:       # DW_OP_plus_uconst ULEB
        res, shift = 0, 0
        for b in v[1:]:
            res |= (b & 0x7f) << shift
            shift += 7
            if not b & 0x80:
                break
        return res
    return None


def record_layout(t, dw):
    size = t.attributes['DW_AT_byte_size'].value if 'DW_AT_byte_size' in t.attributes else None
    members = []
    for c in t.iter_children():
        if c.tag not in ('DW_TAG_member', 'DW_TAG_inheritance'):
            continue
        if c.tag == 'DW_TAG_member' and 'DW_AT_external' in c.attributes:
            continue                        # static member
        off = _member_offset(c)
        if off is None:
            continue
        msz = type_size(c)
        bits = c.attributes['DW_AT_bit_size'].value if 'DW_AT_bit_size' in c.attributes else None
        if bits:
            msz = max(1, (bits + 7) // 8)
        if c.tag == 'DW_TAG_inheritance':
            name = 'base ' + type_name(c)
        else:
            n = c.attributes.get('DW_AT_name')
            name = n.value.decode(errors='replace') if n else '(anonymous)'
        members.append({'name': name, 'off': off, 'size': msz or 0, 'type': type_name(c),
                        'bits': bits})
    members.sort(key=lambda m: m['off'])
    holes, end = 0, 0
    is_union = t.tag == 'DW_TAG_union_type'
    for m in members:
        m['hole_before'] = max(0, m['off'] - end) if not is_union else 0
        holes += m['hole_before']
        m['line'] = m['off'] // 64
        m['crosses_line'] = bool(m['size']) and m['off'] // 64 != (m['off'] + m['size'] - 1) // 64
        end = max(end, m['off'] + (m['size'] or 0))
    tail = max(0, size - end) if size is not None and not is_union else 0
    fidx = t.attributes.get('DW_AT_decl_file')
    path = dw.file_name(t.cu, fidx.value) if fidx else None
    ln = t.attributes.get('DW_AT_decl_line')
    return {'name': qualified_name(t), 'kind': t.tag.replace('DW_TAG_', '').replace('_type', ''),
            'size': size, 'members': members, 'holes': holes, 'tail_padding': tail,
            'lines': ((size + 63) // 64) if size else 0,
            'decl': f'{os.path.basename(path)}:{ln.value}' if path and ln else None, '_path': path}


# ==========================================================================
# One binary: debug info, code, symbols, profiles
# ==========================================================================
class Binary:
    def __init__(self, path, args):
        self.path, self.args = path, args
        self._fh = open(path, 'rb')
        self.elf = ELFFile(self._fh)
        self._dbg_fh, self._tmp = None, None
        self.debug_file = None
        self.notes = []
        dbg_path = None
        if args.debug_file:
            dbg_path = args.debug_file
        elif has_debug_info(self.elf):
            if zstd_compressed(self.elf):
                dbg_path = self._tmp = decompressed_copy(path)
        else:
            dbg_path, notes = find_debug_file(path, self.elf, args.debug_dir or [])
            self.notes += notes
        if dbg_path:
            self._dbg_fh = open(dbg_path, 'rb')
            self.dwarf_elf = ELFFile(self._dbg_fh)
            if zstd_compressed(self.dwarf_elf):
                self._dbg_fh.close()
                self._tmp = decompressed_copy(dbg_path)
                self._dbg_fh = open(self._tmp, 'rb')
                self.dwarf_elf = ELFFile(self._dbg_fh)
            _unlink_quietly(self._tmp)
            if dbg_path != self._tmp:
                self.debug_file = dbg_path
        else:
            self.dwarf_elf = self.elf
        if not has_debug_info(self.dwarf_elf):
            raise NoDebugInfo('\n'.join(self.notes))
        self.machine = self.elf['e_machine']
        self.regnames, self.stackregs = ARCHES.get(self.machine, ({}, set()))
        self.fam = reg_families(self.machine, self.regnames)
        self.dw = Dwarf(self.dwarf_elf, self.elf, dwo_dirs=getattr(args, 'dwo_dir', None) or [],
                        dwp=getattr(args, 'dwp', None), binary_path=path,
                        debug_path=getattr(self, 'debug_file', None))
        self.dw.substitutions = [tuple(x.split('=', 1)) for x in (getattr(args, 'substitute_path', None) or [])
                                 if '=' in x]
        self.dw.source_dirs = list(getattr(args, 'source_dir', None) or [])
        self.syms = Symbols(self.elf, self.dwarf_elf)
        self.frames = Frames(self.elf, self.dwarf_elf)
        if self.frames.error or not self.frames.fdes:
            self.notes.append('WARNING: no call-frame information could be read' +
                              (f' ({self.frames.error})' if self.frames.error else '') +
                              ': stack offsets and frame sizes may be wrong')
        self.md = make_disassembler(self.elf)
        self.md.detail = True
        self.build_id = build_id(self.elf)
        self._cls = {}
        self._prod = {}
        self.mca = None
        self.mca_all = getattr(args, 'mca_all_loops', False)
        self.mca_budget = getattr(args, 'mca_budget', 300)
        if not getattr(args, 'no_mca', False):
            exe = getattr(args, 'mca_bin', None) or shutil.which('llvm-mca') or \
                next((shutil.which(f'llvm-mca-{v}') for v in range(25, 10, -1) if shutil.which(f'llvm-mca-{v}')), None)
            if exe:
                self.mca = MCA(exe, getattr(args, 'mcpu', None))
            else:
                self.notes.append('llvm-mca not found: no cycle estimates for loops (install LLVM or pass --mca-bin)')
        cpu = getattr(args, 'mcpu', None)
        if (not cpu or cpu == 'native') and self.mca:
            m = re.match(r'native \((\S+)\)', self.mca.cpu_name)
            cpu = m.group(1) if m else None
        self.target_cpu = None if cpu == 'native' else cpu
        self.heat = None
        if getattr(args, 'perf', None):
            self.heat = heat_from_perf_data(args.perf, path, self.syms, getattr(args, 'perf_bin', None),
                                            getattr(args, 'profile_name', None))
        elif getattr(args, 'perf_script', None):
            with open(args.perf_script, encoding='utf-8', errors='replace') as fh:
                self.heat = heat_from_perf_script(fh.read(), path, self.syms,
                                                  f'perf script ({os.path.basename(args.perf_script)})',
                                                  getattr(args, 'profile_name', None))
        elif getattr(args, 'callgrind', None):
            self.heat = heat_from_callgrind(args.callgrind, path, self.syms, getattr(args, 'profile_name', None))
        if self.heat:
            self.notes += self.heat.notes

    def close(self):
        for f in (self._fh, self._dbg_fh):
            if f:
                f.close()
        _unlink_quietly(self._tmp)

    def cls_for(self, fdie):
        off = fdie.cu.cu_offset
        if off not in self._cls:
            self._cls[off] = Classifier(self.regnames, self.stackregs, DWARFExprParser(fdie.cu.structs))
        return self._cls[off]

    def producer_of(self, fdie):
        off = fdie.cu.cu_offset
        if off not in self._prod:
            p = fdie.cu.get_top_DIE().attributes.get('DW_AT_producer')
            self._prod[off] = p.value.decode(errors='replace') if p else None
        return self._prod[off]

    def functions(self, include_system=False):
        """[(display name, linkage name, fdie, ranges, decl path)] for every function with code, by address."""
        key = bool(include_system)
        cache = self.__dict__.setdefault('_fn_cache', {})
        if key in cache:
            return cache[key]
        funcs = collect_functions(self.dw, include_system)
        def lname(d, r):
            ln = self.dw.linkage_name(d)
            if not ln and r is not None:           # GCC omits it for some template members: use the symbol
                sym = self.syms.name_at(r[0][0])
                if sym and sym.startswith('_Z'):
                    ln = sym.split('.')[0]
            return ln
        runs = {}
        for d, r, p in funcs:
            if is_system(self.dw.decl_file(d)) and not include_system:
                u = user_inline(self.dw, d)
                if u is not None:
                    runs[d.offset] = u
        lns = {d.offset: lname(d, r) for d, r, _ in funcs}
        dem = demangle(list(lns.values()) + [self.dw.linkage_name(u) for u in runs.values()])
        out = []
        for fdie, franges, fpath in sorted(funcs, key=lambda t: t[1][0][0]):
            ln = lns[fdie.offset]
            fname = dem(ln) if ln else self.dw.name(fdie)
            u = runs.get(fdie.offset)
            if u is not None:
                uln = self.dw.linkage_name(u)
                un = dem(uln) if uln else self.dw.name(u)
                if un in ('operator()', '(unnamed)'):
                    un = self.lambda_name(u) or un
                ul = self.dw.attr_via_origin(u, 'DW_AT_decl_line')
                if ul is None and 'DW_AT_abstract_origin' in u.attributes:
                    cl = u.get_DIE_from_attribute('DW_AT_abstract_origin').get_parent()
                    ul = cl.attributes['DW_AT_decl_line'].value if 'DW_AT_decl_line' in cl.attributes else None
                self.__dict__.setdefault('_run_line', {})[fdie.offset] = ul
                fname = f'{un} [run by {strip_templates(fname)}]'
            sym = self.syms.name_at(franges[0][0])
            base_n = ln or self.dw.name(fdie)
            if sym and base_n and sym != base_n and sym.startswith(base_n + '.'):
                fname += f' [clone {sym[len(base_n):]}]'          # GCC .constprop/.isra/.part clones
            out.append((fname, ln, fdie, franges, fpath))
        cache[key] = out
        return out

    def lambda_name(self, die):
        """'lambda in main(int, char**) at app.cpp:21' for (an inlined call of) a lambda's operator()."""
        a = die
        for _ in range(4):
            if 'DW_AT_abstract_origin' in a.attributes:
                a = a.get_DIE_from_attribute('DW_AT_abstract_origin')
            elif 'DW_AT_specification' in a.attributes:
                a = a.get_DIE_from_attribute('DW_AT_specification')
            else:
                break
        cl = a.get_parent()
        if cl is None or cl.tag not in ('DW_TAG_structure_type', 'DW_TAG_class_type') or 'DW_AT_name' in cl.attributes:
            return None
        outer, d = None, cl.get_parent()
        while d is not None and d.tag != 'DW_TAG_compile_unit':
            if d.tag == 'DW_TAG_subprogram':
                ln = self.dw.linkage_name(d)
                outer = (demangle([ln])(ln) if ln else None) or self.dw.name(d)
                break
            d = d.get_parent()
        f = self.dw.decl_file(cl)
        line = cl.attributes['DW_AT_decl_line'].value if 'DW_AT_decl_line' in cl.attributes else None
        return 'lambda' + (f' in {outer}' if outer else '') + (f' at {os.path.basename(f)}:{line}' if f and line else '')

    def binary_avx(self):
        """True if any compilation unit was built for AVX (from DW_AT_producer flags)."""
        if not hasattr(self, '_avx'):
            self._avx = False
            try:
                for cu in self.dw.iter_CUs():
                    p = cu.get_top_DIE().attributes.get('DW_AT_producer')
                    if p and _AVX_FLAGS.search(p.value.decode(errors='replace')):
                        self._avx = True
                        break
            except Exception:
                pass
        return self._avx

    def vector_abi(self, addr):
        """True if the function at addr takes or returns a 256/512-bit vector (so callers keep ymm state)."""
        cache = self.__dict__.setdefault('_vabi', {})
        if addr not in cache:
            by_lo = self.__dict__.get('_by_lo')
            if by_lo is None:
                by_lo = self._by_lo = {f[3][0][0]: f[2] for f in self.functions(True)}
                for f in self.functions(True):
                    for lo, _ in f[3]:
                        by_lo.setdefault(lo, f[2])
            d = by_lo.get(addr)
            res = False
            if d is not None:
                vt = vector_type(d)
                res = bool(vt and vt[3] >= 32) or any(
                    c.tag == 'DW_TAG_formal_parameter' and (lambda t: bool(t and t[3] >= 32))(vector_type(c))
                    for c in d.iter_children())
            cache[addr] = res
        return cache[addr]

    def legacy_sse_at(self, addr):
        """Does the function at addr (with debug info, in this binary) contain legacy (non-VEX) SSE?
        True / False, or None when it is not known here (PLT stub, no debug info)."""
        cache = self.__dict__.setdefault('_lsse', {})
        if addr not in cache:
            ranges = None
            for f in self.functions(True):
                if any(lo == addr for lo, _ in f[3]) or f[3][0][0] == addr:
                    ranges = f[3]
                    break
            res = None
            if ranges:
                res = False
                for lo, hi in ranges:
                    for insn in self.md.disasm(code_bytes(self.dw.elf, lo, hi), lo):
                        if not insn.mnemonic.startswith('v') and re.search(r'\bxmm\d', insn.op_str):
                            res = True
                            break
                    if res:
                        break
            cache[addr] = res
        return cache[addr]

    def heat_of(self, franges):
        if not self.heat:
            return 0
        return sum(c for a, c in self.heat.counts.items() if any(lo <= a < hi for lo, hi in franges))

    def analyze(self, args, only=None):
        """Analyse matching functions (or exactly the display names in `only`). -> list of function models."""
        out = []
        for fname, ln, fdie, franges, fpath in self.functions(args.all):
            if only is not None:
                if fname not in only:
                    continue
            via = None
            if only is None and args.func and not any(s in fname for s in args.func):
                hit = sorted(n for n in inlined_names(self.dw, fdie) if any(s in strip_templates(n) for s in args.func))
                if not hit:
                    continue
                via = hit
            cls = self.cls_for(fdie)
            vars_ = []
            for vdie, scope, chain in walk_vars(self.dw, fdie, []):
                if chain and args.no_inlined:
                    continue
                if chain and not args.all:
                    if is_system(self.dw.decl_file(chain[-1])):
                        continue
                try:
                    inl = self.dw.name(chain[-1]) if chain else None
                    if inl == 'operator()':
                        inl = self.lambda_name(chain[-1]) or inl
                    vi = analyze_var(self.dw, cls, vdie, scope, inl)
                    vi.die = vdie
                    vars_.append(vi)
                except Exception as exc:
                    vars_.append(VarInfo(f'{self.dw.name(vdie)} <error: {exc}>', None, None, False))
            if args.var:
                vars_ = [v for v in vars_ if v.name in args.var]
            F = analyze_function(self, fdie, franges, fname, ln, fpath, vars_)
            F['bin'] = os.path.basename(self.path)
            if via:
                F['inlines'] = via
            if fdie.offset in self.__dict__.get('_run_line', {}):
                F['line'] = self._run_line[fdie.offset]
            F['_vars'] = vars_
            F['_fdie'] = fdie
            out.append(F)
        self.attach_types(out, args)
        return out

    def debug_stats(self, budget_s=20.0, max_cus=400):
        """Counts that say how complete the debug info is, without names or paths. Bounded in time."""
        import time
        t0 = time.time()
        st = defaultdict(int)
        st['versions'] = defaultdict(int)
        st['unit_types'] = defaultdict(int)
        st['loc_forms'] = defaultdict(int)
        prods = defaultdict(int)
        for cu in self.dw.dw.iter_CUs():
            st['units'] += 1
            st['versions'][cu['version']] += 1
            st['unit_types'][cu.header.get('unit_type') or 'DW_UT_compile'] += 1
            try:
                p = cu.get_top_DIE().attributes.get('DW_AT_producer')
                if p is not None:
                    prods[p.value.decode(errors='replace') if isinstance(p.value, bytes) else str(p.value)] += 1
            except Exception:
                st['bad_units'] += 1
        concrete = {}

        def is_concrete(d):
            """Inside code (a function with addresses or an inlined call), not an abstract/declaration copy."""
            par = d.get_parent()
            chain = []
            while par is not None and par.offset not in concrete:
                if par.tag == 'DW_TAG_inlined_subroutine':
                    concrete[par.offset] = True
                    break
                if par.tag == 'DW_TAG_subprogram':
                    concrete[par.offset] = 'DW_AT_low_pc' in par.attributes or 'DW_AT_ranges' in par.attributes
                    break
                if par.tag in ('DW_TAG_compile_unit', 'DW_TAG_skeleton_unit', 'DW_TAG_namespace',
                               'DW_TAG_class_type', 'DW_TAG_structure_type'):
                    concrete[par.offset] = False
                    break
                chain.append(par)
                par = par.get_parent()
            res = concrete.get(par.offset, False) if par is not None else False
            for c in chain:
                concrete[c.offset] = res
            return res
        for cu in self.dw.iter_CUs():
            if st['scanned_units'] >= max_cus or time.time() - t0 > budget_s:
                st['partial'] = 1
                break
            st['scanned_units'] += 1
            if getattr(cu, '_rs_skel', None) is not None:
                st['split_units_loaded'] += 1
            try:
                for d in cu.iter_DIEs():
                    t, a = d.tag, d.attributes
                    if t == 'DW_TAG_subprogram' and ('DW_AT_low_pc' in a or 'DW_AT_ranges' in a):
                        st['functions_with_code'] += 1
                    elif t == 'DW_TAG_inlined_subroutine':
                        st['inlined_calls'] += 1
                    elif t in ('DW_TAG_variable', 'DW_TAG_formal_parameter'):
                        if 'DW_AT_declaration' in a or not is_concrete(d):
                            continue
                        st['variables'] += 1
                        if 'DW_AT_location' in a:
                            st['with_location'] += 1
                            st['loc_forms'][a['DW_AT_location'].form] += 1
                        elif 'DW_AT_const_value' in a:
                            st['with_const'] += 1
            except Exception as exc:
                st['bad_units'] += 1
                st['last_error'] = type(exc).__name__
        st['producers'] = dict(prods)
        st['seconds'] = round(time.time() - t0, 1)
        return st

    def debug_info_warnings(self, funcs=None):
        """Problems with the debug info that make results incomplete, as plain sentences. Each starts with
        'WARNING:' when results are badly affected. Without analysed functions, a quick scan decides."""
        out = []
        if funcs is None:
            st = self.debug_stats(budget_s=8, max_cus=200)
            fake_vars = [{'segs': [1]}] * st['with_location'] + [{'segs': []}] * (st['variables'] - st['with_location'])
            funcs = [{'vars': fake_vars}] if st['functions_with_code'] else []
        sp = self.dw.split
        if sp.missing:
            ex = ', '.join(sorted(set(sp.missing))[:3])
            out.append(f'WARNING: split DWARF: {len(sp.missing)} of {len(sp.missing) + sp.loaded} units have no '
                       f'.dwo found (e.g. {ex}); their functions have no variables. Looked in the compile directory '
                       'recorded in the binary and next to the binary/debug file. Pass --dwo-dir DIR (repeatable) or '
                       '--dwp FILE.')
        for e in sp.errors[:3]:
            out.append(f'split DWARF: could not read {e}')
        prods = set()
        try:
            for cu in self.dw.dw.iter_CUs():
                p = cu.get_top_DIE().attributes.get('DW_AT_producer')
                if p is not None:
                    prods.add(p.value.decode(errors='replace') if isinstance(p.value, bytes) else str(p.value))
        except Exception:
            pass
        flags = ' '.join(prods)
        nfun = len(funcs)
        src_vars = [v for F in funcs for v in F['vars'] if not v.get('tmp')]
        located = [v for v in src_vars if v['segs']]
        low = sorted({t for t in (debug_level_flag(p) for p in prods) if t})
        low_g = ', '.join(low)
        fix = ('Rebuild with ' + ' / '.join(sorted({full_debug_flag(t) for t in low})) + ' instead of ' + low_g
               if low else 'Rebuild with -g (level 2)')
        lto = ' With -flto, change it on the link line too: the link step decides the debug info of the optimised ' \
              'code.' if '-flto' in flags or 'GNU GIMPLE' in flags else ''
        if nfun and not src_vars:
            out.append('WARNING: the debug info has no variable information' +
                       (f' (built with {low_g})' if low else ' (e.g. built with -g1, -ggdb1 or -gline-tables-only)') +
                       ': only compiler temporaries (stack slots without a source variable) can be shown, so most '
                       f'spills and reloads are invisible. {fix}: the generated code stays the same (-g levels do not '
                       'change code generation), and the debug info can stay out of the shipped binary '
                       f'(objcopy --only-keep-debug, or -gsplit-dwarf).{lto}')
        elif low:
            out.append(f'WARNING: some code was built with {low_g}: functions from it show no variables. {fix}.{lto}')
        elif '-fno-var-tracking' in flags:
            out.append('some code was built with -fno-var-tracking: most variables have no location after the first '
                       'instructions of their scope and are shown as GONE; rebuild without it for full results')
        elif src_vars and len(located) < 0.3 * len(src_vars):
            out.append(f'only {len(located)} of {len(src_vars)} source variables have any location in the debug info'
                       + (' (built with -fno-var-tracking)' if '-fno-var-tracking' in flags else
                          ' (e.g. -fno-var-tracking, very old GCC, or heavily optimised code)') +
                       ': variables without one are shown as GONE')
        return out

    def attach_types(self, funcs, args):
        table = {}
        for F in funcs:
            keys = []
            for v in F['vars']:
                d = v.get('_die')
                if d is None:
                    continue
                for t in records_reachable(d):
                    lay = record_layout(t, self.dw)
                    if not args.all and is_system(lay['_path']):
                        continue
                    if not lay['members']:
                        continue
                    key = f'{lay["name"]}#{lay["size"]}'
                    table.setdefault(key, lay)
                    if key not in keys:
                        keys.append(key)
            F['types'] = keys
        for want in (args.struct or []):
            for cu in self.dw.iter_CUs():
                for die in cu.iter_DIEs():
                    if die.tag in RECORD_TAGS and 'DW_AT_byte_size' in die.attributes and \
                            'DW_AT_declaration' not in die.attributes:
                        qn = qualified_name(die)
                        if qn == want or qn.split('::')[-1] == want:
                            lay = record_layout(die, self.dw)
                            table.setdefault(f'{lay["name"]}#{lay["size"]}', lay)
        for lay in table.values():
            lay.pop('_path', None)
        self.types = {**getattr(self, 'types', {}), **table}
        for F in funcs:
            for v in F['vars']:
                v.pop('_die', None)


class NoDebugInfo(Exception):
    pass


# ==========================================================================
# Shared helpers for reports
# ==========================================================================
def seg_addr_range(F, s):
    rows = F['rows']
    return rows[s['r0']].get('a'), rows[s['r1']].get('a')


def asm_context(F, row, ctx_lines):
    """A few disassembly lines around a row, marking it, with events/hazards noted."""
    insn_rows = [i for i, r in enumerate(F['rows']) if r['t'] == 'i']
    try:
        p = insn_rows.index(row)
    except ValueError:
        return ''
    lo, hi = max(0, p - ctx_lines), min(len(insn_rows), p + ctx_lines + 1)
    evs = defaultdict(list)
    for e in F['ev']:
        v = F['vars'][e['v']]
        evs[e['r']].append(('↓ ' if e['k'] == 'store' else '↑ ') + v['n'])
    out = []
    for q in insn_rows[lo:hi]:
        r = F['rows'][q]
        note = ''
        if r.get('cn'):
            note += f' <{r["cn"]}>'
        if evs.get(q):
            note += '   ; ' + ', '.join(evs[q])
        if r.get('d'):
            note += f'   ; loop depth {r["d"]}'
        if r.get('h'):
            note += f'   ; {r["h"]} {F["heat"]["unit"] if F.get("heat") else ""}'.rstrip()
        out.append(f'{">" if q == row else " "} {r["a"]:>8}  {r["m"]:<8} {r["o"]}{note}')
    return '\n'.join(out)


def var_where(v):
    """One-line description of where a variable lives."""
    parts = []
    for s in v['segs'][:6]:
        parts.append(s['lab'])
    more = '' if len(v['segs']) <= 6 else f' (+{len(v["segs"]) - 6} more)'
    return ' → '.join(dict.fromkeys(parts)) + more


def func_metrics(F):
    fnd = F['findings']
    cnt = defaultdict(int)
    for f in fnd:
        cnt[f['kind']] += 1
    scal = [v for v in F['vars'] if not v.get('tmp') and ((v.get('sz') or 0) <= 16 or v.get('vec'))]
    mca = [L['mca']['cycles_per_iter'] for L in F['loops'] if L.get('mca') and L['mca'].get('cycles_per_iter')]
    simd = [L['simd'] for L in F['loops'] if L.get('simd')]
    return {'size': F['size'], 'frame': F['frame']['bytes'], 'loops': len(F['loops']),
            'spilled_vars': sum(1 for v in scal if v['st'] in ('SPILL', 'STACK')),
            'temps': sum(1 for v in F['vars'] if v.get('tmp')),
            'reloads_in_loops': cnt['reload-in-loop'], 'spills_in_loops': cnt['spill-in-loop'],
            'calls_in_loops': cnt['call-in-loop'], 'sf_stalls': cnt['sf-stall'],
            'heavy_calls': cnt['heavy-call'], 'jcc_erratum': cnt['jcc-erratum'],
            'inner_loop_cycles': round(sum(mca), 2) if mca else None,
            'vector_width': max((v['width'] for v in simd), default=0),
            'vectorised_loops': sum(1 for v in simd if v['packed']),
            'scalar_fp_loops': cnt['scalar-loop'], 'vector_spills': sum(v.get('vector_stack', 0) for v in simd),
            'heat_pct': round(F['heat']['share'], 2) if F.get('heat') else None}


# ==========================================================================
# Text output
# ==========================================================================
def render_text(B, funcs, args):
    out = []
    w = out.append
    if B.heat:
        w(color(f'heat: {B.heat.source}, {B.heat.total_bin} of {B.heat.total_all} {B.heat.unit} in this binary', 'dim'))
    for F in sorted(funcs, key=lambda F: -(F['heat']['total'] if F.get('heat') else 0)) if B.heat else funcs:
        vars_ = [v for v in F['vars'] if (not args.spills or v['st'] in ('SPILL', 'STACK'))]
        if args.var:
            vars_ = [v for v in vars_ if v['n'] in args.var]
        if (args.spills or args.var) and not vars_:
            continue
        hot = f'   {F["heat"]["share"]:.1f}% of {F["heat"]["unit"]}' if F.get('heat') else ''
        w(color(F['name'], 'bold') + color(f'   {F["file"]}:{F["line"]}   0x{F["addr"]}, {F["size"]} bytes{hot}', 'dim'))
        if F.get('inlines'):
            w(color(f'    contains an inlined copy of {", ".join(F["inlines"])} (matched -f)', 'dim'))
        if F.get('isa'):
            w(color(f'    ISA: {", ".join(F["isa"])}', 'dim'))
        fr = F['frame']
        if fr['bytes'] is not None:
            w(color(f'    frame {fr["bytes"]} bytes ({fr["pages"]} page{"s" if fr["pages"] != 1 else ""}), '
                    f'{fr["pushes"]} saved registers' + (', stack protector' if fr['canary'] else '') +
                    (', leaf' if fr['leaf'] else '') + (', uses red zone' if fr['red_zone'] else ''), 'dim'))
        for L in F['loops']:
            m = L.get('mca') or {}
            est = f', ~{m["cycles_per_iter"]} cycles/iter ({m["cpu"]})' if m.get('cycles_per_iter') else \
                (f', llvm-mca: {m["error"]}' if m.get('error') else '')
            ht = f', {L["heat"]} {F["heat"]["unit"]}' if F.get('heat') else ''
            w(color(f'    loop L{L["id"]} at {L["line"] or "0x" + L["header"]}: depth {L["depth"]}, '
                    f'{L["insns"]} instructions{est}{ht}' + (f', {L["simd"]["summary"]}' if L.get('simd') else ''),
                    'dim'))
        for v in vars_:
            kind = 'tmp' if v.get('tmp') else ('param' if v['p'] else 'local')
            label = v['n'] + (color(f'  [inlined {v["inl"]}]', 'dim') if v.get('inl') else '')
            line = f':{v["line"]}' if v.get('line') else ''
            bd = '  '.join(color(f'{k} {p:.0f}%' if p >= 1 else f'{k} <1%', k) for k, p in v['bd'].items())
            cps = [c for c in v.get('cp', []) if c['how'] == 'load']
            extra = color(f'  reloaded into {", ".join(sorted({r for c in cps for r in c["regs"]}))}', REG) if cps else ''
            if v.get('arr'):
                extra += color(f'  [{v["arr"][0]} x {v["arr"][2]}]', 'dim')
            if v.get('idle'):
                extra += color(f'  stack slot untouched in loop {", ".join("L" + str(i) for i in v["idle"])} '
                               f'(unused there, or kept in registers the debug info does not name)', 'dim')
            w(f'    {color(f"{v["st"]:<6}", v["st"])} {label:<24} {color(f"{kind}{line}", "dim"):<12}  {bd}{extra}')
            if args.verbose or (v['st'] == 'SPILL' and not args.asm):
                for s in v['segs']:
                    a0, a1 = seg_addr_range(F, s)
                    w(f'{"":13}{f"0x{a0}-0x{a1}":<22}  {color(s["d"] if s["k"] != STACK or not s.get("sl") else s["sl"][0] + "  (" + s["d"] + ")", s["k"])}')
        top = [f for f in F['findings'] if f['sev'] != 'info'][:args.max_findings_per_func]
        if top:
            w(color('    findings:', 'bold'))
            for f in top:
                ht = f'  [{f["heat_pct"]}%]' if f.get('heat_pct') else ''
                sev_col = 'SPILL' if f['sev'] == 'high' else ('STACK' if f['sev'] == 'medium' else 'dim')
                us = f'  [your code: {f["user_src"]}]' if f.get('user_src') and f['user_src'] != f.get('src') else ''
                w(f'      {color(f"{f["sev"]:<6}", sev_col)} 0x{f["addr"]} {f["src"] or "":<18} {f["msg"]}{us}{ht}')
        if args.asm:
            print('\n'.join(out))
            out.clear()
            print()
            print_asm(B.dw, B.md, F['_fdie'], [(r['lo'], r['hi']) for r in F['ranges']], F['_vars'])
        w('')
    return '\n'.join(out)


# ==========================================================================
# Issues: findings grouped for reading, with things to try
# ==========================================================================
HINTS = {
    'reload-in-loop': 'More values are live here than registers (often because of a call in the loop). Try: fewer '
                      'live values across the loop body, make the call inlinable or move it out, split the loop, or '
                      'move the rare path into a [[gnu::cold]] function.',
    'spill-in-loop': 'Same cause as a reload in the loop: register pressure, often from a call. Try: fewer live values, '
                     'inline or hoist the call, split the loop.',
    'call-in-loop': 'A call kills all caller-saved registers. Try: make the callee visible and inlinable (header, '
                    '-flto, [[gnu::always_inline]]), hoist it out of the loop, or batch the work.',
    'heavy-call': 'Keep this off the hot path: pre-allocate/reserve, pools or arenas instead of new/malloc, an async '
                  'logger instead of printf, fixed-size copies instead of memcpy with a run-time size, '
                  '-ftls-model=initial-exec for TLS, hoist function-local statics.',
    'sf-stall': 'Data is written in pieces and read back as one wider value. Try: build the value in registers, '
                'write and read with the same width, or avoid materialising it in memory (pass by value).',
    'sf-trip': 'A value round-trips through memory (spill, or a local whose address is taken). Try: keep it in a '
               'register (fewer live values, no address-taking, pass by value).',
    'div': 'Divide by a constant or a power of two, use a precomputed reciprocal (e.g. libdivide), or restructure '
           'to avoid the division in the loop.',
    'fp-div': 'Multiply by a precomputed reciprocal if the precision allows.',
    'atomic': 'Every locked RMW is a full barrier on x86. Try: per-thread counters, batching, or plain stores with '
              'release semantics where only one writer exists.',
    'fence': 'On x86 acquire/release loads and stores need no fence; check whether seq_cst is really needed.',
    'indirect-call': 'Devirtualise (final, templates/CRTP, a switch on a type tag) so the call can be inlined.',
    'indirect-jump': 'A dense switch became a jump table; test the hot case first or reorder the cases.',
    'pressure-hotspot': 'The function is too big for the register allocator to keep its loops tidy, usually after '
                        'heavy inlining. Try: profile-guided optimisation (-fprofile-generate/-fprofile-use) so '
                        'hot paths get the registers, [[gnu::noinline]]/[[gnu::cold]] on rarely used helpers, '
                        'splitting a large switch or state machine into separate functions, or narrower variable '
                        'scopes. Profile first: only the hot loops matter.',
    'vector-pressure': 'Too many live vectors for the 16 ymm registers (32 with AVX-512), or vectors kept across a '
                       'call (no vector register survives a call in the SysV ABI). Try: fewer accumulators or less '
                       'unrolling, load constants as memory operands or broadcasts instead of keeping them live, '
                       'AVX-512 (32 registers) or ymm16-31 with AVX-512VL, split the loop, or make the call '
                       'inlinable / move it out.',
    'scalar-loop': 'Ask the compiler why: GCC -fopt-info-vec-missed, Clang -Rpass-missed=loop-vectorize. Common '
                   'causes: FP reductions need reassociation (-fassociative-math / -ffast-math or '
                   '#pragma omp simd reduction(+:s) with -fopenmp-simd), possible aliasing (__restrict), calls, '
                   'non-unit strides, or early exits.',
    'fp-chain': 'Use several independent accumulators (4-8 vectors, summed after the loop). For a compiler-'
                'vectorised reduction GCC/Clang need reassociation: -fassociative-math (part of -ffast-math) or '
                '#pragma omp simd reduction(+:s) with -fopenmp-simd. Check the result tolerates the different '
                'rounding.',
    'crypto-chain': 'Work on 4-8 independent blocks at once (CTR/GCM/XTS process blocks in parallel; for CBC '
                    'encryption, which is serial per message, interleave several messages), or fold 4 lanes in '
                    'parallel for CRC/GHASH and combine at the end. With VAES/VPCLMULQDQ one ymm holds 2 blocks.',
    'shuffle-bound': 'Often the data layout: an array of structs has to be de-interleaved every iteration; a '
                     'structure-of-arrays (or AoSoA) layout lets plain loads feed the math. Otherwise trade shuffles '
                     'for loads (broadcast/unaligned loads use load ports) and check llvm-mca\'s port pressure.',
    'vector-array': 'Fully unroll the loops that index it so every index is a compile-time constant '
                    '(#pragma GCC unroll N / clang loop unroll(full), or templates), or use separate named vector '
                    'variables; check the result with regspill again.',
    'nt-order': 'Non-temporal and MOVDIRI/MOVDIR64B stores are weakly ordered: _mm_sfence() before the store that '
                'publishes them (ready flag, tail pointer, doorbell that must follow the descriptor).',
    'slow-simd-op': 'Replace with cheaper sequences in hot loops (see the message), then compare with llvm-mca.',
    'isa': 'Check -march/--mcpu: build this code for the CPU you deploy on, or keep it behind a run-time dispatch '
           '(__builtin_cpu_supports, function multiversioning with target_clones) with a fallback.',
    'gather': 'Prefer contiguous loads: a structure-of-arrays layout, loading and permuting (vpermps/vpshufb), or '
              'sorting/grouping indices first. Benchmark against scalar loads: on some cores they win.',
    'scatter': 'Write contiguously and permute, or accumulate per lane and merge after the loop.',
    'compress-store': 'vcompressps/vpcompressd into a register, then a normal (or masked) store and popcnt to '
                      'advance the pointer.',
    'horizontal': 'Keep vertical accumulators in the loop (one per lane) and do the horizontal reduction once after '
                  'the loop.',
    'vzeroupper': 'Let the compiler insert vzeroupper (do not use -mno-vzeroupper; check hand-written asm), or build '
                  'the called code with VEX encoding (-mavx).',
    'sse-legacy': 'Build this code with the same -march/-mavx as the rest (VEX encoding), or make sure vzeroupper '
                  'runs before it.',
    'avx512-freq': 'On Skylake-SP family, use 512-bit code only for long, dense vector phases; for short bursts '
                   'AVX2 (or 256-bit AVX-512VL, -mprefer-vector-width=256) can be faster overall.',
    'jcc-erratum': 'If targeting Skylake-derived Intel cores: -Wa,-mbranches-within-32B-boundaries (GCC) or '
                   '-mbranches-within-32B-boundaries (Clang).',
    'large-frame': 'Move big buffers off the stack (member, thread_local, preallocated) so a call does not touch '
                   'several new pages.',
    'stack-probe': 'Comes with a frame over a page and -fstack-clash-protection; a smaller frame removes it.',
    'avx-sse-mix': 'Compile the translation unit consistently with -mavx/-mavx2 or ensure vzeroupper before SSE code.',
    'loop-align': '-falign-loops=32 (or 64) for a tiny hot loop, then measure.',
    'stack-protector': 'If acceptable for this code: __attribute__((no_stack_protector)) (GCC 11+) or '
                       '-fno-stack-protector on the hot translation unit.',
}
SEV_ORDER = {'high': 3, 'medium': 2, 'low': 1, 'info': 0}


def compact_sig(name):
    """dijkstra(std::vector<std::vector<Edge, ...>> const&, int) -> dijkstra(std::vector<…> const&, int)"""
    out, depth = [], 0
    for ch in name or '':
        if ch == '<':
            if depth == 0:
                out.append('<…')
            depth += 1
        elif ch == '>' and depth:
            depth -= 1
            if depth == 0:
                out.append('>')
        elif not depth:
            out.append(ch)
    return ''.join(out)


def group_findings(findings, include_info=False):
    """Merge findings on the same instruction, and the same kind at the same source line, into issues."""
    by_addr = {}
    for f in findings:
        if f['sev'] == 'info' and not include_info:
            continue
        g = by_addr.get(f['addr'])
        if g is None:
            g = by_addr[f['addr']] = {'addrs': [f['addr']], 'row': f['row'], 'kinds': [], 'msgs': [], 'vars': [],
                                      'sev': f['sev'], 'score': f['score'], 'depth': f['depth'],
                                      'src': f.get('src'), 'line_text': f.get('line_text'),
                                      'user_src': f.get('user_src'), 'user_text': f.get('user_text'),
                                      'inlined_via': f.get('inlined_via'), 'heat': f.get('heat', 0),
                                      'heat_pct': f.get('heat_pct'), 'heat_all_pct': f.get('heat_all_pct'),
                                      'count': 1, 'loop': f.get('loop'), 'xhints': []}
        if f['kind'] not in g['kinds']:
            g['kinds'].append(f['kind'])
        if f['msg'] not in g['msgs']:
            g['msgs'].append(f['msg'])
        if f.get('var') and f['var'] not in g['vars']:
            g['vars'].append(f['var'])
        if f.get('hint') and f['hint'] not in g['xhints']:
            g['xhints'].append(f['hint'])
        if SEV_ORDER[f['sev']] > SEV_ORDER[g['sev']]:
            g['sev'] = f['sev']
        g['score'] = max(g['score'], f['score'])
    merged = {}
    for g in by_addr.values():
        key = (tuple(g['kinds']), tuple(g['vars']), g['user_src'] or g['src'] or g['addrs'][0])
        m = merged.get(key)
        if m is None:
            merged[key] = g
        else:
            m['addrs'] += g['addrs']
            m['count'] += 1
            m['score'] = max(m['score'], g['score'])
            m['heat'] = (m.get('heat') or 0) + (g.get('heat') or 0)
            if g.get('heat_pct') is not None:
                m['heat_pct'] = round((m.get('heat_pct') or 0) + g['heat_pct'], 1)
            if g.get('heat_all_pct') is not None:
                m['heat_all_pct'] = round((m.get('heat_all_pct') or 0) + g['heat_all_pct'], 2)
    # the same spill/reload/call problem at several lines of one loop is one issue
    out, by_loop = [], {}
    for g in merged.values():
        loopish = g['loop'] is not None and set(g['kinds']) <= {'reload-in-loop', 'spill-in-loop', 'call-in-loop'}
        key = (tuple(sorted(g['kinds'])), tuple(g['vars']), g['loop'])
        m = by_loop.get(key) if loopish else None
        if m is None:
            out.append(g)
            if loopish:
                by_loop[key] = g
            continue
        m['addrs'] += g['addrs']
        m['count'] += g['count']
        m['score'] = max(m['score'], g['score'])
        m['heat'] = (m.get('heat') or 0) + (g.get('heat') or 0)
        for kk in ('heat_pct', 'heat_all_pct'):
            if g.get(kk) is not None:
                m[kk] = round((m.get(kk) or 0) + g[kk], 2)
        for x in g['msgs']:
            if x not in m['msgs']:
                m['msgs'].append(x)
        loc = g.get('user_src') or g.get('src')
        if loc and loc != (m.get('user_src') or m.get('src')) and loc not in m.setdefault('also_at', []):
            m['also_at'].append(loc)
    for g in out:
        g['score'] = round(g['score'] * (1 + 0.1 * (len(g['kinds']) - 1)) * (1 + 0.1 * math.log2(g['count'])), 3)
        xh = g.pop('xhints', [])
        g['hints'] = xh + [HINTS[k] for k in g['kinds']
                           if k in HINTS and not (xh and k in ('reload-in-loop', 'spill-in-loop'))]
        g['title'] = ' + '.join(g['kinds']) + (f' ({", ".join("`" + v + "`" for v in g["vars"])})' if g['vars'] else '')
    out.sort(key=lambda g: (-g['score'], int(g['addrs'][0], 16)))
    return out


# ==========================================================================
# Markdown for LLMs
# ==========================================================================
MD_LEGEND = """How to read this report (regspill):
- Variable locations come from the compiler's DWARF debug info; stack slots are shown as the operand the asm uses ([rsp + 0x10]) and as an offset from the CFA (canonical frame address, the caller's stack pointer).
- `↓ x` = instruction stores x to its stack slot (a spill); `↑ x` = loads it back (a reload). `tmpN` = a compiler temporary spilled to the stack with no source variable.
- "reloaded into REG" = after a reload the value lives in REG as well; the debug info still names the stack slot as its home.
- Loop depth comes from the control-flow graph (natural loops). Cycle estimates are from llvm-mca: steady state, L1 hits, perfect branch prediction, callees excluded.
- Heat (if present) is the share of profile samples/instructions on that instruction or function."""


def render_markdown(binaries, args, diff=None, checks=None):
    out = []
    w = out.append
    w('# regspill report')
    w('')
    for B, funcs in binaries:
        w(f'## Binary `{os.path.basename(B.path)}`')
        w('')
        w(f'- path: `{B.path}`' + (f', debug info: `{B.debug_file}`' if B.debug_file else ''))
        w(f'- arch: {B.machine.replace("EM_", "")}' + (f', build-id: {B.build_id}' if B.build_id else ''))
        prods = sorted({F['producer'] for F in funcs if F.get('producer')})
        for p in prods[:3]:
            w(f'- compiler: `{p}`')
        labels = {feature_label(f): f for f in FEATURE_ORDER}
        used = implied_away({labels.get(x, x) for F in funcs for x in F.get('isa', [])})
        isa = [feature_label(f) for f in sorted_features(used)]
        if isa:
            w(f'- instruction sets used beyond SSE2 (analysed functions): {", ".join(isa)}')
        if B.target_cpu:
            feats = cpu_features(B.target_cpu)
            w(f'- target CPU: {B.target_cpu}' + (f' (features from {feats[1]} -march={B.target_cpu})' if feats else ''))
        if B.heat:
            w(f'- profile: {B.heat.source}: {B.heat.total_bin} of {B.heat.total_all} {B.heat.unit} landed in this binary')
        if B.mca:
            w(f'- cycle estimates: llvm-mca, -mcpu={B.mca.cpu_name}')
        for n in B.notes:
            w(f'- note: {n}')
        w('')
    w(MD_LEGEND)
    w('')
    if checks is not None:
        w('## Check results')
        w('')
        if not checks:
            w('All rules passed.')
        for c in checks:
            w(f'- FAIL `{c["rule"]}` in `{c["function"]}` at 0x{c["addr"]} ({c["src"] or "?"}): {c["msg"]}')
        w('')
    if diff is not None:
        w(render_diff_md(diff))
    for B, funcs in binaries:
        tag = f' ({os.path.basename(B.path)})' if len(binaries) > 1 else ''
        ordered = sorted(funcs, key=lambda F: -(F['heat']['total'] if F.get('heat') else
                                                 sum(f['score'] for f in F['findings'][:5])))
        w(f'## Functions{tag}')
        w('')
        w('| function | where | size | frame | loops | stack vars | reloads in loops | top issue |' +
          (' heat |' if B.heat else ''))
        w('|---|---|---|---|---|---|---|---|' + ('---|' if B.heat else ''))
        cap = len(ordered) if args.verbose else max(MD_MAX_FUNC_ROWS, args.max_functions)
        for F in ordered[:cap]:
            m = func_metrics(F)
            top = next((f for f in F['findings'] if f['sev'] != 'info'), None)
            w(f'| `{compact_sig(F["name"])}` | {F["file"]}:{F["line"]} | {F["size"]} | {m["frame"]} | {m["loops"]} | '
              f'{m["spilled_vars"]}+{m["temps"]} tmp | {m["reloads_in_loops"]} | '
              f'{(top["sev"] + ": " + top["kind"]) if top else "-"} |' + (f' {m["heat_pct"]}% |' if B.heat else ''))
        if len(ordered) > cap:
            w(f'\n... {len(ordered) - cap} more functions (all of them: -v, --list, or -f NAME).')
        w('')
        allg = [(F, g) for F in funcs for g in group_findings(F['findings'])]
        allg.sort(key=lambda p: -p[1]['score'])
        w(f'## Top issues{tag}')
        w('')
        if not allg:
            w('No issues above info level.')
        for i, (F, g) in enumerate(allg[:args.max_findings], 1):
            w(render_issue_md(F, g, i, args.context))
        if len(allg) > args.max_findings:
            w(f'({len(allg) - args.max_findings} lower-ranked issues omitted; raise --max-findings to see them)')
            w('')
        for F in ordered[:args.max_functions]:
            w(render_function_md(F, B, args))
    return '\n'.join(out)


def render_issue_md(F, g, i, context, with_fn=True):
    out = []
    w = out.append
    loc = g.get('user_src') or g['src'] or '0x' + g['addrs'][0]
    where = [loc]
    if g['depth']:
        where.append(f'loop depth {g["depth"]}')
    if F.get('heat'):
        L = F['loops'][g['loop']] if g.get('loop') is not None and g['loop'] < len(F['loops']) else None
        bt = F['heat'].get('bin_total') or 0
        lh_v = L.get('heat_self', L.get('heat', 0)) if L else 0
        lh = (f'{"its loop" if L.get("inner") else "this loop level, nested loops excluded"}: '
              f'{100.0 * lh_v / bt:.2f}%') if L and bt and lh_v else ''
        if g.get('heat_all_pct'):
            where.append(f'{g["heat_all_pct"]}% of all {F["heat"]["unit"]}')
        else:
            where.append(f'no {F["heat"]["unit"]} on it' + (f' ({lh})' if lh else ''))
    at = ', '.join('0x' + a for a in g['addrs'][:4]) + (f' (+{len(g["addrs"]) - 4})' if len(g['addrs']) > 4 else '')
    fn = f' in `{compact_sig(F["name"])}`' if with_fn else ''
    w(f'### {i}. [{g["sev"]}] {g["title"]}{fn} at {at} ({", ".join(x for x in where if x)})')
    w('')
    for m in g['msgs'][:4]:
        w(f'- {m}')
    if len(g['msgs']) > 4:
        w(f'- ... and {len(g["msgs"]) - 4} more like these')
    if g.get('also_at'):
        w(f'- also at: {", ".join(g["also_at"][:8])}' + (' ...' if len(g['also_at']) > 8 else ''))
    if g['count'] > 1:
        w(f'- (same issue at {g["count"]} instructions)')
    w('')
    if g.get('user_src') and g['user_src'] != g.get('src'):
        via = ' → '.join(reversed(g.get('inlined_via') or []))
        w(f'your code: `{g.get("user_text", "")}` ({g["user_src"]})' + (f', inlined via {via}' if via else ''))
        if g.get('line_text'):
            w(f'library line: `{g["line_text"]}` ({g["src"]})')
        w('')
    elif g.get('line_text'):
        w(f'source: `{g["line_text"]}`')
        w('')
    ctxt = asm_context(F, g['row'], context)
    if ctxt:
        w('```asm')
        w(ctxt)
        w('```')
        w('')
    if g['hints']:
        w('things to try: ' + ' '.join(dict.fromkeys(g['hints'])))
        w('')
    return '\n'.join(out)


MD_MAX_LOOPS, MD_MAX_VARS, MD_MAX_FUNC_ROWS = 25, 40, 40


def render_function_md(F, B, args):
    out = []
    w = out.append
    w(f'### Function `{compact_sig(F["name"])}`')
    w('')
    if F.get('isa'):
        w(f'- instruction sets beyond SSE2: {", ".join(F["isa"])}')
    fr = F['frame']
    w(f'- defined at {F["file"]}:{F["line"]}, 0x{F["addr"]}, {F["size"]} bytes' +
      (f', {F["heat"]["share"]:.1f}% of {F["heat"]["unit"]}' if F.get('heat') else ''))
    if fr['bytes'] is not None:
        w(f'- frame: {fr["bytes"]} bytes ({fr["pages"]} page(s)), {fr["pushes"]} saved registers'
          + (', stack protector' if fr['canary'] else '') + (', leaf' if fr['leaf'] else '')
          + (', red zone' if fr['red_zone'] else ''))
    for r in F['ranges'][1:]:
        if r['cold']:
            w(f'- cold part at 0x{r["lo"]:x} ({r["symbol"] or ""} in {r["section"]})')
    loops = F['loops']
    if len(loops) > MD_MAX_LOOPS and not args.verbose:
        # most relevant first: hot, then inner loops with SIMD work or estimates, then bigger ones
        loops = sorted(loops, key=lambda L: (-(L.get('heat') or 0), not L['inner'], -L['depth'],
                                             not L.get('simd'), -L['insns']))[:MD_MAX_LOOPS]
        loops = sorted(loops, key=lambda L: L['id'])
    for L in loops:
        mca = L.get('mca') or {}
        est = (f', ~{mca["cycles_per_iter"]} cycles/iter, IPC {mca.get("ipc")}' if mca.get('cycles_per_iter') else '')
        w(f'- loop L{L["id"]} header 0x{L["header"]} ({L["line"]}: `{L["src"][:80]}`), depth {L["depth"]}, '
          f'{L["insns"]} instructions, {L["bytes"]} bytes{est}' +
          (f', {L["simd"]["summary"]}' if L.get('simd') else '') +
          (f' (library line {L["lib_line"]})' if L.get('lib_line') else '') +
          (f', calls {", ".join(L["calls"][:4])}' if L['calls'] else '') +
          (f', {L["heat"]} {F["heat"]["unit"]}' if F.get('heat') else ''))
        if mca.get('note') and mca.get('cycles_per_iter'):
            w(f'    - llvm-mca caveat: {mca["note"]}')
        if mca.get('bottleneck') and args.verbose:
            for b in mca['bottleneck'][:6]:
                w(f'    - {b.strip()}')
    if len(loops) < len(F['loops']):
        w(f'- ... {len(F["loops"]) - len(loops)} more loops (all of them: -v, --json, or the MCP loops tool)')
    vs = [v for v in F['vars'] if v['segs'] or args.verbose]
    hidden = 0
    if len(vs) > MD_MAX_VARS and not args.verbose:
        evn = defaultdict(int)
        for e in F['ev']:
            evn[e['v']] += 1
        idx = {id(v): i for i, v in enumerate(F['vars'])}
        keep = sorted(vs, key=lambda v: (-(evn.get(idx[id(v)], 0)), v['st'] not in ('SPILL', 'STACK'),
                                         not v['p'], bool(v.get('inl'))))[:MD_MAX_VARS]
        keep_ids = {id(v) for v in keep}
        hidden = len(vs) - len(keep)
        vs = [v for v in vs if id(v) in keep_ids]
    if vs:
        w('')
        w('| variable | kind | status | lives in | notes |')
        w('|---|---|---|---|---|')
        for v in vs:
            kind = 'compiler temporary' if v.get('tmp') else ('param' if v['p'] else 'local')
            if v.get('inl'):
                kind += f' (inlined {v["inl"]})'
            cps = sorted({r for c in v.get('cp', []) if c['how'] == 'load' for r in c['regs']})
            notes = []
            if cps:
                notes.append('reloaded into ' + ', '.join(cps))
            if v.get('vec'):
                notes.append(f'vector {v["vec"]}')
            elif (v.get('sz') or 0) > 16:
                notes.append(f'{v["sz"]} bytes')
            bd = ', '.join(f'{k} {p:.0f}%' for k, p in v['bd'].items())
            w(f'| `{v["n"]}` | {kind} | {v["st"]} ({bd}) | {var_where(v).replace("|", "/")} | {"; ".join(notes)} |')
        if hidden:
            w(f'\n{hidden} more variables not shown (those spilled/reloaded most come first; all of them: -v, --json, '
              'or the MCP variable tool).')
    for key in F.get('types', [])[:6]:
        lay = B.types.get(key)
        if lay:
            w('')
            w(render_struct_md(lay))
    w('')
    return '\n'.join(out)


def render_struct_md(lay):
    out = [f'`{lay["kind"]} {lay["name"]}`: {lay["size"]} bytes, {lay["lines"]} cache line(s), '
           f'{lay["holes"]} bytes of holes, {lay["tail_padding"]} bytes tail padding'
           + (f' (declared {lay["decl"]})' if lay.get('decl') else ''), '',
           '| offset | size | member | type | note |', '|---|---|---|---|---|']
    for m in lay['members']:
        note = []
        if m['hole_before']:
            note.append(f'{m["hole_before"]}-byte hole before')
        if m['crosses_line']:
            note.append('crosses a 64-byte line')
        if m['bits']:
            note.append(f'{m["bits"]}-bit field')
        out.append(f'| {m["off"]} | {m["size"]} | `{m["name"]}` | `{m["type"]}` | {", ".join(note)} |')
    return '\n'.join(out)


# ==========================================================================
# JSON
# ==========================================================================
SCHEMA = 'regspill/3'


def function_json(F):
    rows = F['rows']

    def a(r):
        return rows[r].get('a')
    vars_ = []
    for v in F['vars']:
        vars_.append({
            'name': v['n'], 'kind': 'temporary' if v.get('tmp') else ('param' if v['p'] else 'local'),
            'inlined_from': v.get('inl'), 'decl_line': v.get('line'), 'size': v.get('sz'),
            **({'vector': v['vec']} if v.get('vec') else {}),
            'status': v['st'], 'breakdown_pct': v['bd'],
            **({'array': {'count': v['arr'][0], 'element_bytes': v['arr'][1], 'element_type': v['arr'][2]}}
               if v.get('arr') else {}),
            **({'stack_slot_untouched_in_loops': v['idle']} if v.get('idle') else {}),
            'locations': [{'from': '0x' + a(s['r0']), 'to': '0x' + a(s['r1']), 'kind': s['k'], 'where': s['lab'],
                           'dwarf': s['d'], 'cfa_ranges': s.get('cr', []),
                           **({'pieces': [{'kind': k, 'where': w, 'bytes': n} for k, w, n in s['pc']]} if s.get('pc') else {})}
                          for s in v['segs']],
            'register_copies': [{'from': '0x' + a(c['r0']), 'to': '0x' + a(c['r1']), 'registers': c['regs'],
                                 'how': c['how'], 'at': ('0x' + c['from']) if c.get('from') else None}
                                for c in v.get('cp', [])]})
    return {
        'name': F['name'], 'short_name': compact_sig(F['name']), 'linkage_name': F['linkage'],
        'file': F['file'], 'line': F['line'],
        'address': '0x' + F['addr'], 'size': F['size'], 'compiler': F.get('producer'), 'isa': F.get('isa', []),
        'heat': F.get('heat'), 'frame': F['frame'], 'code_ranges': [
            {'from': hex(r['lo']), 'to': hex(r['hi']), 'section': r['section'], 'symbol': r['symbol'], 'cold': r['cold']}
            for r in F['ranges']],
        'loops': [{**{k: v for k, v in L.items() if k not in ('hdr_row',)}, 'header': '0x' + L['header']}
                  for L in F['loops']],
        'variables': vars_,
        'events': [{'address': '0x' + a(e['r']), 'kind': e['k'], 'variable': F['vars'][e['v']]['n']} for e in F['ev']],
        'issues': [{**{k: v for k, v in g.items() if k not in ('row',)}, 'addrs': ['0x' + x for x in g['addrs']]}
                   for g in group_findings(F['findings'])],
        'findings': [{**{k: v for k, v in f.items() if k not in ('row',)}, 'addr': '0x' + f['addr']}
                     for f in F['findings']],
        'types': F.get('types', []),
    }


def render_json(binaries, diff=None, checks=None):
    doc = {'schema': SCHEMA, 'binaries': []}
    for B, funcs in binaries:
        doc['binaries'].append({
            'path': B.path, 'debug_file': B.debug_file, 'build_id': B.build_id,
            'arch': B.machine.replace('EM_', ''), 'notes': B.notes,
            'profile': ({'source': B.heat.source, 'unit': B.heat.unit, 'total': B.heat.total_all,
                         'in_binary': B.heat.total_bin} if B.heat else None),
            'mcpu': B.mca.cpu_name if B.mca else None,
            'functions': [function_json(F) for F in funcs],
            'types': getattr(B, 'types', {})})
    if diff is not None:
        doc['diff'] = diff
    if checks is not None:
        doc['check'] = {'passed': not checks, 'violations': checks}
    return json.dumps(doc, indent=1, default=str)


# ==========================================================================
# CI checks: // regspill: rules in the source, or a --rules file
# ==========================================================================
RULES_HELP = """Rules (comma separated), in a source comment on or up to 4 lines above the function's
declaration line - e.g.   // regspill: no-spills-in-loops, max-frame=256, allow-calls=memcpy
or in a --rules file as   <function name substring or glob>: <rules>
  no-spills              no scalar variable or compiler temporary lives on the stack
  no-spills-in-loops     no store or reload of a variable/temporary inside a loop
  no-reloads-in-loops    no reload inside a loop
  no-calls               no calls at all          no-calls-in-loops   no calls inside loops
  allow-calls=a|b        calls to these (name prefixes) are exempt from the two call rules
  no-heavy-calls         no allocation/IO/locking/TLS-helper calls
  max-frame=N            stack frame at most N bytes
  no-div  no-atomics  no-fences  no-indirect  no-jcc-erratum  no-sf-stalls  no-syscalls
  max-cycles=X           every loop llvm-mca can model runs in at most X cycles/iteration
SIMD (x86):
  vectorized             some loop does packed SIMD math, and no main loop is scalar FP
  min-vector-width=N     the widest loop uses at least N-bit vectors (catches SSE fallbacks: 256 for AVX2)
  max-vector-width=N     no instruction uses wider than N-bit vectors (e.g. 256: no zmm)
  no-vector-spills       no vector spills/reloads in loops, no array of vectors kept in memory
  no-gather              no gathers or scatters      no-fp-chains   no single-accumulator FP reductions
  no-avx-sse-mix         no missing vzeroupper, no legacy SSE mixed with AVX
  isa=MARCH              only instructions -march=MARCH has (e.g. isa=haswell, isa=x86-64-v3, isa=znver3);
                         features come from the installed clang/gcc
  no-crypto-chains       AES/CLMUL work spread over 3+ independent streams
  no-nt-order            an sfence between non-temporal/direct stores and a later plain store
Unknown rule names fail the check (so a typo cannot silently pass)."""

KNOWN_RULES = {'no-spills', 'no-spills-in-loops', 'no-reloads-in-loops', 'no-calls', 'no-calls-in-loops',
               'allow-calls', 'no-heavy-calls', 'max-frame', 'no-div', 'no-atomics', 'no-fences', 'no-indirect',
               'no-jcc-erratum', 'no-sf-stalls', 'no-syscalls', 'max-cycles', 'vectorized', 'vectorised',
               'min-vector-width', 'max-vector-width', 'no-vector-spills', 'no-gather', 'no-fp-chains',
               'no-avx-sse-mix', 'isa', 'no-crypto-chains', 'no-nt-order'}

_ANNOT = re.compile(r'regspill:\s*(.+?)\s*(?:\*/)?\s*$')


def parse_rules(text):
    rules = {}
    for item in re.split(r'[,;]\s*', text.strip()):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition('=')
        rules[k.strip()] = v.strip() if v else True
    return rules


def rules_for(F, B, rule_file):
    rules = {}
    path = F.get('path')
    if path and F.get('line'):
        for ln in range(max(1, F['line'] - 4), F['line'] + 1):
            t = B.dw.source_text(path, ln)
            if t:
                m = _ANNOT.search(t)
                if m:
                    rules.update(parse_rules(m.group(1)))
    for pat, rl in rule_file:
        if fnmatch.fnmatch(F['name'], pat) or pat in F['name']:
            rules.update(rl)
    return rules


def load_rule_file(path):
    out = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.split('#', 1)[0].strip()
            if not line or ':' not in line:
                continue
            pat, _, rl = line.rpartition(':')
            out.append((pat.strip(), parse_rules(rl)))
    return out


COLD_CALL_RE = re.compile(r'^(__stack_chk_fail|abort|__assert_fail|std::__throw_\w+|__cxa_throw|_Unwind_Resume|'
                          r'__cxa_allocate_exception|std::terminate)')


def violation_key(c):
    return (c['function'], c['rule'], c.get('src') or '', c.get('var') or '')


def apply_baseline(checks, path):
    """Mark each violation new or known from a baseline written by --write-baseline. -> (new, fixed)."""
    with open(path, encoding='utf-8') as fh:
        base = json.load(fh)
    left = defaultdict(int)
    for c in base.get('violations', []):
        left[violation_key(c)] += 1
    new = []
    for c in checks:
        k = violation_key(c)
        if left[k] > 0:
            left[k] -= 1
            c['new'] = False
        else:
            c['new'] = True
            new.append(c)
    fixed = [{'function': k[0], 'rule': k[1], 'src': k[2], 'var': k[3], 'count': n} for k, n in left.items() if n > 0]
    return new, fixed


def write_baseline(checks, path):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'schema': 'regspill-baseline/1',
                   'violations': [{k: c.get(k) for k in ('function', 'rule', 'src', 'var', 'msg')} for c in checks]},
                  fh, indent=1)


def run_checks(binaries, rule_file):
    out = []
    for B, funcs in binaries:
        for F in funcs:
            rules = rules_for(F, B, rule_file)
            if not rules:
                continue
            allow = [a for a in str(rules.get('allow-calls', '')).split('|') if a] if rules.get('allow-calls') else []

            def fail(rule, f_or_addr, msg, src=None):
                if isinstance(f_or_addr, dict):
                    out.append({'function': F['name'], 'binary': os.path.basename(B.path), 'rule': rule,
                                'addr': f_or_addr['addr'], 'src': f_or_addr.get('user_src') or f_or_addr.get('src'),
                                'msg': msg, 'var': f_or_addr.get('var')})
                else:
                    out.append({'function': F['name'], 'binary': os.path.basename(B.path), 'rule': rule,
                                'addr': f_or_addr, 'src': src or f'{F["file"]}:{F["line"]}', 'msg': msg})
            for r in rules:
                if r not in KNOWN_RULES:
                    fail('unknown-rule', F['addr'], f'unknown rule `{r}` (see --rules-help)')
            fnd = F['findings']
            for f in fnd:
                k = f['kind']
                callee = ''
                if k in ('call-in-loop', 'heavy-call'):
                    row = F['rows'][f['row']]
                    callee = row.get('cn') or ''
                exempt = any(callee.startswith(a) for a in allow)
                if 'no-spills-in-loops' in rules and k in ('reload-in-loop', 'spill-in-loop'):
                    fail('no-spills-in-loops', f, f['msg'])
                if 'no-reloads-in-loops' in rules and k == 'reload-in-loop':
                    fail('no-reloads-in-loops', f, f['msg'])
                if 'no-vector-spills' in rules and (k in ('vector-pressure', 'vector-array') or (
                        k in ('reload-in-loop', 'spill-in-loop') and f.get('hint') == HINTS['vector-pressure'])):
                    fail('no-vector-spills', f, f['msg'])
                if ('vectorized' in rules or 'vectorised' in rules) and k == 'scalar-loop' and f['sev'] != 'info':
                    fail('vectorized', f, f['msg'])
                if 'no-calls-in-loops' in rules and k == 'call-in-loop' and not exempt:
                    fail('no-calls-in-loops', f, f['msg'])
                if 'no-heavy-calls' in rules and k == 'heavy-call' and f['sev'] in ('high', 'medium') and not exempt:
                    fail('no-heavy-calls', f, f['msg'])
                for rule, kinds in (('no-div', ('div',)), ('no-atomics', ('atomic',)), ('no-fences', ('fence',)),
                                    ('no-indirect', ('indirect-call', 'indirect-jump')),
                                    ('no-jcc-erratum', ('jcc-erratum',)), ('no-sf-stalls', ('sf-stall',)),
                                    ('no-syscalls', ('syscall',)), ('no-gather', ('gather', 'scatter')),
                                    ('no-fp-chains', ('fp-chain',)),
                                    ('no-avx-sse-mix', ('vzeroupper', 'sse-legacy', 'avx-sse-mix')),
                                    ('no-crypto-chains', ('crypto-chain',)), ('no-nt-order', ('nt-order',))):
                    if rule in rules and k in kinds:
                        fail(rule, f, f['msg'])
            if 'no-calls' in rules:
                for r in F['rows']:
                    if r['t'] != 'i' or r['m'] not in ('call', 'bl', 'blr') or r.get('cold'):
                        continue
                    cn = r.get('cn') or ''
                    if any(cn.startswith(a) for a in allow) or COLD_CALL_RE.match(cn.split('@')[0]):
                        continue
                    fail('no-calls', r['a'], f'call to {cn or r["o"]}')
            simd = [L['simd'] for L in F['loops'] if L.get('simd')]
            if 'isa' in rules:
                march = str(rules['isa'])
                feats = cpu_features(march) if march and march is not True and march != 'True' else None
                if feats is None:
                    fail('unknown-rule', F['addr'], f'isa={march}: no installed compiler knows -march={march}')
                else:
                    for f, k in function_isa(F['_objs']).items():
                        if f not in feats[0]:
                            o = F['_objs'][k]
                            fail('isa', f'{o.address:x}', f'{feature_label(f)} instruction `{o.mnemonic} {o.op_str}` '
                                 f'is not in -march={march}')
            if ('vectorized' in rules or 'vectorised' in rules) and F['loops'] and \
                    not any(v['packed'] for v in simd) and \
                    not any(c['rule'] == 'vectorized' and c['function'] == F['name'] for c in out):
                fail('vectorized', F['addr'], 'no loop in this function does packed SIMD math')
            for rule, cmp_ in (('min-vector-width', lambda w, lim: w < lim), ('max-vector-width', lambda w, lim: w > lim)):
                if rule not in rules:
                    continue
                try:
                    lim = int(str(rules[rule]), 0)
                except ValueError:
                    fail('unknown-rule', F['addr'], f'{rule} needs a number of bits, e.g. {rule}=256')
                    continue
                if rule == 'min-vector-width':
                    w = max((v['width'] for v in simd), default=0)
                    if F['loops'] and cmp_(w, lim):
                        fail(rule, F['addr'], f'widest loop vectors are {w or "no"}-bit (want at least {lim})')
                else:
                    for r in F['rows']:
                        if r['t'] == 'i':
                            ws = [{'x': 128, 'y': 256, 'z': 512}[m[0]] for m in _VREG.findall(r['o'])]
                            if ws and cmp_(max(ws), lim):
                                fail(rule, r['a'], f'{max(ws)}-bit instruction `{r["m"]} {r["o"]}` (limit {lim})')
                                break
            if 'no-spills' in rules:
                for v in F['vars']:
                    if (v.get('tmp') or (((v.get('sz') or 0) <= 16 or v.get('vec')) and
                                         v['st'] in ('SPILL', 'STACK'))):
                        s = next((s for s in v['segs'] if s['k'] == STACK), None)
                        addr = F['rows'][s['r0']]['a'] if s else F['addr']
                        fail('no-spills', addr, f'`{v["n"]}` lives on the stack ({var_where(v)})')
            if 'max-frame' in rules and F['frame']['bytes'] is not None:
                try:
                    lim = int(str(rules['max-frame']), 0)
                    if F['frame']['bytes'] > lim:
                        fail('max-frame', F['addr'], f'frame is {F["frame"]["bytes"]} bytes (limit {lim})')
                except ValueError:
                    pass
            if 'max-cycles' in rules:
                try:
                    lim = float(rules['max-cycles'])
                    for L in F['loops']:
                        c = (L.get('mca') or {}).get('cycles_per_iter')
                        if c is not None and c > lim:
                            fail('max-cycles', L['header'], f'loop L{L["id"]} at {L["line"]}: ~{c} cycles/iter (limit {lim})',
                                 L['line'])
                except ValueError:
                    pass
    return out


# ==========================================================================
# Diff of two builds
# ==========================================================================
DIFF_KINDS = ('reload-in-loop', 'spill-in-loop', 'call-in-loop', 'heavy-call', 'sf-stall', 'div', 'atomic',
              'fence', 'indirect-call', 'syscall', 'scalar-loop', 'vector-pressure', 'fp-chain', 'gather', 'scatter',
              'vzeroupper', 'sse-legacy', 'isa')
WORSE_IF_UP = ('size', 'frame', 'spilled_vars', 'temps', 'reloads_in_loops', 'spills_in_loops', 'calls_in_loops',
               'sf_stalls', 'heavy_calls', 'jcc_erratum', 'inner_loop_cycles', 'scalar_fp_loops', 'vector_spills')
BETTER_IF_UP = ('vector_width', 'vectorised_loops')


def diff_builds(A, fa, Bb, fb):
    def keyset(F):
        s = defaultdict(int)
        for f in F['findings']:
            if f['kind'] in DIFF_KINDS:
                var = 'compiler temporary' if f.get('tmp') else (f.get('var') or '')
                s[(f['kind'], var, f.get('user_src') or f['src'] or '?')] += 1
        return s
    byname_a, byname_b = defaultdict(list), defaultdict(list)
    for F in fa:
        byname_a[F['name']].append(F)
    for F in fb:
        byname_b[F['name']].append(F)
    names = list(dict.fromkeys([F['name'] for F in fa] + [F['name'] for F in fb]))
    out = []
    for nm in names:
        la, lb = byname_a.get(nm, []), byname_b.get(nm, [])
        for i in range(max(len(la), len(lb))):
            Fa = la[i] if i < len(la) else None
            Fb = lb[i] if i < len(lb) else None
            ent = {'name': nm, 'a_index': fa.index(Fa) if Fa else None, 'b_index': fb.index(Fb) if Fb else None}
            if Fa and Fb:
                ma, mb = func_metrics(Fa), func_metrics(Fb)
                ka, kb = keyset(Fa), keyset(Fb)
                added = [{'kind': k[0], 'var': k[1], 'src': k[2], 'count': kb[k] - ka.get(k, 0)}
                         for k in kb if kb[k] > ka.get(k, 0)]
                removed = [{'kind': k[0], 'var': k[1], 'src': k[2], 'count': ka[k] - kb.get(k, 0)}
                           for k in ka if ka[k] > kb.get(k, 0)]
                def cmp_(k, up_is_worse):
                    if ma.get(k) is None or mb.get(k) is None or ma[k] == mb[k]:
                        return None
                    return (mb[k] > ma[k]) == up_is_worse
                worse = [k for k in WORSE_IF_UP if cmp_(k, True)] + [k for k in BETTER_IF_UP if cmp_(k, False)]
                better = [k for k in WORSE_IF_UP if cmp_(k, True) is False] + \
                    [k for k in BETTER_IF_UP if cmp_(k, False) is False]
                ent.update({'status': 'changed' if (added or removed or worse or better) else 'same',
                            'a': ma, 'b': mb, 'added': added, 'removed': removed, 'worse': worse, 'better': better})
            else:
                ent['status'] = 'only_a' if Fa else 'only_b'
                ent['a' if Fa else 'b'] = func_metrics(Fa or Fb)
            out.append(ent)
    order = {'changed': 0, 'only_a': 1, 'only_b': 1, 'same': 2}
    out.sort(key=lambda e: (order[e['status']], -len(e.get('worse', [])), e['name']))
    return {'a': A.path, 'b': Bb.path, 'functions': out}


def render_diff_md(d):
    out = [f'## Diff: `{os.path.basename(d["a"])}` → `{os.path.basename(d["b"])}`', '']
    ch = [e for e in d['functions'] if e['status'] != 'same']
    if not ch:
        out.append('No differences in the analysed metrics.')
    for e in ch:
        if e['status'] in ('only_a', 'only_b'):
            out.append(f'- `{e["name"]}`: only in {"A" if e["status"] == "only_a" else "B"}')
            continue
        deltas = []
        for k in WORSE_IF_UP + BETTER_IF_UP + ('loops',):
            a, b = e['a'].get(k), e['b'].get(k)
            if a != b:
                deltas.append(f'{k} {a}→{b}')
        out.append(f'- `{e["name"]}`: ' + (', '.join(deltas) if deltas else 'same metrics'))
        for x in e['added'][:12]:
            out.append(f'    - new: {x["kind"]} {("`" + x["var"] + "` ") if x["var"] else ""}at {x["src"]}'
                       + (f' (x{x["count"]})' if x['count'] > 1 else ''))
        for x in e['removed'][:12]:
            out.append(f'    - gone: {x["kind"]} {("`" + x["var"] + "` ") if x["var"] else ""}at {x["src"]}'
                       + (f' (x{x["count"]})' if x['count'] > 1 else ''))
        more = max(0, len(e['added']) - 12) + max(0, len(e['removed']) - 12)
        if more:
            out.append(f'    - ... {more} more (see --json)')
    out.append('')
    return '\n'.join(out)


def render_diff_text(d):
    t = render_diff_md(d)
    return t.replace('## ', '').replace('`', '')


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="Register allocation and latency viewer for compiled C and C++ functions. Disassembly with one lane per variable coloured by register, stack slot or optimized out, plus loop nesting, profile heat, store and reload markers, latency hazards, llvm-mca loop estimates, stack frame and struct layouts, and a build diff. Similar to a live-range diagram combined with perf annotate.">
<style>
/* VOICE: precise engineering instrument. IDEA: an oscilloscope-style trace sheet for one function.
   PICTURE: the lane grid itself. COLOUR/TYPE: neutral ground, semantic colours only, mono for code.
   LAYOUT: sticky header + details drawer, then a scrollable grid with sticky address/heat/loop/asm columns. */
:root{--bg:#fbfbf9;--fg:#1c1c1e;--mut:#55555c;--line:#dedcd6;--row:#f1f0eb;--reg:#259a5c;--stack:#e2632b;
--value:#2f86cf;--mem:#9550cf;--hl:#ffd84d;--live:#fdf8e6;--src:#4a4a50;--chip:#e9e8e2;
--reg-t:#15703f;--stack-t:#a8400f;--value-t:#1a5e9c;--mem-t:#7034ab;--spill-bg:#b8410f;--spill-fg:#fff;
--heat:#c2255c;--loop:#4c5fd5;--high:#b42318;--med:#a8400f;--low:#5c5c63;--high-bg:#fde8e7;--med-bg:#fdeee4;--low-bg:#ecebe6;
--good:#15703f;--bad:#b42318;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151517;--fg:#e9e9ec;--mut:#a8a8b0;--line:#33333a;--row:#1e1e22;
--reg:#45c482;--stack:#f37e47;--value:#5aa9ea;--mem:#b884ee;--hl:#6b5810;--live:#29250f;--src:#b8b8c0;--chip:#2a2a30;
--reg-t:#5fd496;--stack-t:#ff9a6a;--value-t:#7cbcf2;--mem-t:#c9a0f5;--spill-bg:#f37e47;--spill-fg:#151517;
--heat:#f06595;--loop:#91a7ff;--high:#ff8a80;--med:#ff9a6a;--low:#a8a8b0;--high-bg:#3a1714;--med-bg:#3a2114;--low-bg:#26262b;
--good:#5fd496;--bad:#ff8a80;color-scheme:dark}}
:root[data-theme=dark]{--bg:#151517;--fg:#e9e9ec;--mut:#a8a8b0;--line:#33333a;--row:#1e1e22;
--reg:#45c482;--stack:#f37e47;--value:#5aa9ea;--mem:#b884ee;--hl:#6b5810;--live:#29250f;--src:#b8b8c0;--chip:#2a2a30;
--reg-t:#5fd496;--stack-t:#ff9a6a;--value-t:#7cbcf2;--mem-t:#c9a0f5;--spill-bg:#f37e47;--spill-fg:#151517;
--heat:#f06595;--loop:#91a7ff;--high:#ff8a80;--med:#ff9a6a;--low:#a8a8b0;--high-bg:#3a1714;--med-bg:#3a2114;--low-bg:#26262b;
--good:#5fd496;--bad:#ff8a80;color-scheme:dark}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif}
.mono,.r,code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
#top{position:sticky;top:0;z-index:10;background:var(--bg)}
header{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:9px 14px;border-bottom:1px solid var(--line)}
header h1{font-size:14px;margin:0;font-weight:650}
header .meta{color:var(--mut);font-size:12px}
select{font:inherit;padding:4px 6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);max-width:min(460px,90vw)}
button{font:inherit;font-size:12px;padding:4px 10px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button:hover{background:var(--row)}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--loop);outline-offset:1px}
label.ck{display:flex;gap:5px;align-items:center;color:var(--mut);font-size:12px;cursor:pointer;user-select:none}
.nav{display:flex;gap:4px;align-items:center;font-size:12px;color:var(--mut)}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--fg);margin-left:auto}
.legend i{display:inline-block;width:6px;height:13px;border-radius:2px;vertical-align:-2px;margin-right:5px}
.legend i.value{background:none;border-left:2px dashed var(--value);width:2px}
#drawer{border-bottom:1px solid var(--line)}
.tabs{display:flex;gap:2px;padding:4px 12px 0;align-items:flex-end;flex-wrap:wrap}
.tabs button{border:none;border-bottom:2px solid transparent;border-radius:0;padding:6px 10px;color:var(--mut);background:none}
.tabs button.on{color:var(--fg);border-bottom-color:var(--loop);font-weight:600}
.tabs .sp{flex:1}
.tabs .cnt{font-size:10.5px;color:var(--mut);margin-left:4px}
#panel{max-height:min(30vh,270px);overflow:auto;padding:6px 14px 10px}
#drawer.closed #panel{display:none}
table.t{border-collapse:collapse;width:100%;font-size:12px}
table.t th{text-align:left;font-weight:600;color:var(--mut);border-bottom:1px solid var(--line);padding:4px 8px;position:sticky;top:0;background:var(--bg)}
table.t td{border-bottom:1px solid var(--line);padding:4px 8px;vertical-align:top}
table.t td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.t tr.click{cursor:pointer}table.t tr.click:hover td{background:var(--row)}
.sev{display:inline-block;font-size:10.5px;font-weight:700;padding:0 6px;border-radius:8px;white-space:nowrap}
.sev.high{color:var(--high);background:var(--high-bg)}.sev.medium{color:var(--med);background:var(--med-bg)}
.sev.low,.sev.info{color:var(--low);background:var(--low-bg)}
.kd{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;white-space:nowrap}
.muted{color:var(--mut)}.good{color:var(--good)}.bad{color:var(--bad)}
.dfn{border-bottom:1px solid var(--line);padding:6px 0}
.dms{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;margin:3px 0}
.dmx{white-space:nowrap}
.dl{font-size:12px;margin-top:2px}.dl ul{margin:2px 0 4px 18px;padding:0;columns:2 360px}.dl li{break-inside:avoid}
table.t.auto{width:auto;min-width:min(640px,100%)}
.lay{display:grid;grid-template-columns:90px 60px minmax(0,1fr) 150px;gap:0 10px;font-size:12px;align-items:center}
.lay>div{padding:2px 0;border-bottom:1px solid var(--line)}
.lay .bar2{height:10px;border-radius:2px;background:var(--stack);min-width:3px}
.lay .bar2.save{background:var(--mut)}.lay .bar2.ret{background:var(--loop)}.lay .bar2.tmp{background:repeating-linear-gradient(45deg,var(--stack) 0 3px,transparent 3px 6px)}
.lay .cl{grid-column:1/-1;color:var(--loop);font-size:11px;border-bottom:1px dashed var(--loop)}
pre.bn{margin:4px 0 0;font-size:11px;color:var(--mut);white-space:pre-wrap}
#view{position:relative;overflow:auto;height:calc(100vh - var(--hh,90px))}
.r{display:grid;grid-template-columns:var(--cols);height:19px;align-items:stretch;font-size:12px;width:max-content;min-width:100%}
.r>div{min-width:0}
.c{display:flex;align-items:center;white-space:nowrap;overflow:hidden;padding:0 6px}
.addr{position:sticky;left:0;z-index:2;background:var(--bg);color:var(--mut);justify-content:flex-end}
.hc{position:sticky;left:76px;z-index:2;background:var(--bg);padding:0 4px;gap:3px}
.hc .hb{height:9px;border-radius:2px;background:var(--heat)}
.hc .hv{font-size:10px;color:var(--mut)}
.gut{position:sticky;left:calc(76px + var(--hw));z-index:2;background:var(--bg);position:sticky;padding:0}
.gut .lv{position:absolute;top:0;bottom:0;width:2px;background:var(--loop);opacity:.75}
.gut .gl{position:absolute;font-size:10px;line-height:19px;color:var(--loop);font-weight:700}
.asm{position:sticky;left:calc(76px + var(--hw) + var(--gw));z-index:2;background:var(--bg);border-right:1px solid var(--line);gap:7px}
.asm .m{display:inline-block;min-width:58px;color:var(--fg)}
.asm .o{color:var(--fg);overflow:hidden;text-overflow:ellipsis;flex:0 1 auto}
.asm .cn{color:var(--mem-t);font-size:11px;flex:none}
.r.call .m{color:var(--mem-t);font-weight:600}
.r.cold .addr,.r.cold .asm .m,.r.cold .asm .o{color:var(--mut);font-style:italic}
.r.i:hover .addr,.r.i:hover .asm,.r.i:hover .hc,.r.i:hover .gut{background:var(--row)}
.r.live .asm,.r.live .addr{background:var(--live)}
.r.s{height:20px}
.r.s .addr{color:var(--src);font-size:11px}
.r.s .asm{color:var(--src);font-style:italic;font-size:11.5px;border-top:1px solid var(--line)}
.r.s{box-shadow:inset 0 1px 0 var(--line)}
.r.g .asm{color:var(--fg);font-size:11.5px;justify-content:center;background:var(--row);font-weight:600}
.sf{font-style:normal;font-size:10.5px;color:var(--mut);margin-right:2px}
mark{background:var(--hl);color:inherit;border-radius:2px;padding:0 1px}
.ev,.hz{font-size:10.5px;padding:0 5px;border-radius:8px;cursor:pointer;flex:none;font-family:system-ui,sans-serif;font-weight:600;white-space:nowrap}
.ev.store{background:color-mix(in srgb,var(--stack) 16%,transparent);color:var(--stack-t);border:1px solid color-mix(in srgb,var(--stack) 45%,transparent)}
.ev.load{background:color-mix(in srgb,var(--reg) 16%,transparent);color:var(--reg-t);border:1px solid color-mix(in srgb,var(--reg) 45%,transparent)}
.hz{cursor:help;border:1px solid transparent}
.hz.high{color:var(--high);background:var(--high-bg);border-color:color-mix(in srgb,var(--high) 40%,transparent)}
.hz.medium{color:var(--med);background:var(--med-bg)}.hz.low,.hz.info{color:var(--low);background:var(--low-bg)}
.hd{position:sticky;top:0;z-index:4;height:auto;background:var(--bg);border-bottom:1px solid var(--line)}
.hd .addr,.hd .asm,.hd .hc,.hd .gut{z-index:5;color:var(--mut);font-family:system-ui,sans-serif;font-size:11px;align-items:flex-end;padding-bottom:6px}
.vh{padding:6px 6px 6px 4px;cursor:pointer;font-family:system-ui,sans-serif;border-left:1px solid transparent}
.vh .nm{font-family:ui-monospace,Menlo,Consolas,monospace;font-weight:650;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vh .sub{font-size:10.5px;color:var(--mut);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vh .bd{display:flex;height:4px;border-radius:2px;overflow:hidden;margin-top:4px;background:var(--chip)}
.vh .bd span{display:block;height:100%}
.vh.tmp .nm{font-style:italic}
.vh .nm .x{float:right;font-weight:400;color:var(--mut);padding:0 2px;cursor:pointer}.vh .nm .x:hover{color:var(--fg)}
.vh.el .nm{font-weight:500}
.bar.idle{opacity:.35;background:repeating-linear-gradient(0deg,var(--k) 0 3px,transparent 3px 6px)!important}
#panel.vp{overflow:hidden}
.vctl{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;margin:2px 0 6px}
.chips{display:flex;flex-wrap:wrap;gap:4px;align-items:center}.chips .gl{color:var(--mut);font-size:11.5px;margin-right:2px}
.chip{font-size:11.5px;padding:2px 8px;border-radius:12px;border:1px solid var(--line);background:none;color:var(--fg);cursor:pointer}
.chip.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}.chip .cc{opacity:.6;margin-left:4px}
#vlist{max-height:calc(min(30vh,270px) - 78px);overflow:auto}
.add{width:22px;padding:0;border-radius:5px;font-weight:700}.add.on{background:var(--fg);color:var(--bg)}
tr.elr td:nth-child(2){padding-left:22px}
.rc{font-size:10.5px;color:var(--mut)}
.empty button{margin:4px 6px 0 0}
input.q{font:inherit;font-size:12px;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);width:15em}
input.q:focus{outline:2px solid var(--loop);outline-offset:-1px}
.pv{cursor:pointer;color:var(--mut);user-select:none}.pv.on{color:var(--loop)}
.bignote button{margin-left:4px}
.st{font-size:9.5px;font-weight:700;letter-spacing:.04em;padding:0 4px;border-radius:3px;margin-right:4px}
.st.REG{color:var(--reg-t)}.st.SPILL{color:var(--spill-fg);background:var(--spill-bg)}.st.STACK{color:var(--stack-t)}
.st.VALUE{color:var(--value-t)}.st.MEM{color:var(--mem-t)}.st.GONE{color:var(--mut)}
.st.RL{color:var(--reg-t);border:1px solid var(--reg);background:none}
.vh.sel{background:var(--live);border-radius:6px 6px 0 0}
.ln{position:relative;cursor:pointer}
.bignote{position:sticky;left:0;padding:6px 10px;font:12px system-ui,sans-serif;color:var(--mut);background:var(--bg);border-bottom:1px solid var(--line)}
.bignote button{font:inherit;padding:1px 8px;margin-left:4px}
.bar{position:absolute;left:9px;top:0;bottom:0;width:6px;background:var(--k)}
.bar.s{top:3px;border-radius:3px 3px 0 0}
.bar.e{bottom:3px;border-radius:0 0 3px 3px}
.bar.value{background:none;width:0;border-left:2px dashed var(--value);left:11px}
.tbar{position:absolute;left:3px;top:0;bottom:0;width:3px;background:var(--stack);opacity:.75}
.tbar.s{top:3px}.tbar.e{bottom:3px}
.lab{position:absolute;left:20px;top:2px;right:2px;font-size:10.5px;line-height:15px;color:var(--k);font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;pointer-events:none}
.lab.re{font-weight:500;color:var(--mut)}
.dimmed .ln:not(.on),.dimmed .vh:not(.sel){opacity:.4}
.r.flash .addr,.r.flash .asm{animation:fl 1.4s ease-out}
@keyframes fl{from{background:var(--hl)}to{background:var(--bg)}}
#tip{position:fixed;z-index:20;pointer-events:none;background:var(--fg);color:var(--bg);font-size:12px;padding:7px 9px;border-radius:7px;max-width:440px;display:none;line-height:1.45}
#tip b{font-family:ui-monospace,Menlo,Consolas,monospace}
#tip .k{opacity:.85}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.45);display:none;z-index:30;align-items:center;justify-content:center}
#modal .box{background:var(--bg);border-radius:10px;padding:14px;width:min(860px,92vw);max-height:84vh;display:flex;flex-direction:column;gap:8px}
#modal textarea{flex:1;min-height:50vh;font:12px/1.4 ui-monospace,Menlo,Consolas,monospace;background:var(--row);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px}
.empty{padding:40px;color:var(--mut)}
@media (max-width:700px){.legend{display:none!important}.addr,.asm,.hc,.gut{position:static!important}header{padding:8px 10px}}
</style></head><body>
<div id="top">
<header id="hdr">
  <h1>regspill</h1>
  <input id="fq" class="q" type="search" placeholder="find function" aria-label="find function" title="Show only functions whose name contains this">
  <select id="fn" aria-label="function"></select>
  <span class="meta" id="meta"></span>
  <span class="nav">stores / reloads <button id="prev" title="previous store or reload (k)">↑</button><button id="next" title="next store or reload (j)">↓</button></span>
  <label class="ck"><input type="checkbox" id="src" checked> source lines</label>
  <button id="llm" title="Copy a Markdown summary of this function for pasting into an LLM chat">Copy for LLM</button>
  <span class="legend"><span><i style="background:var(--reg)"></i>register</span><span><i style="background:var(--stack)"></i>stack</span><span><i style="background:var(--stack);width:3px;margin-right:2px"></i><i style="background:var(--reg)"></i>reloaded into a register</span><span><i class="value"></i>computed</span><span><i style="background:var(--mem)"></i>memory</span><span><i style="background:var(--loop);width:2px"></i>loop</span><span><i style="background:var(--heat)"></i>heat</span></span>
</header>
<div id="drawer">
  <div class="tabs" id="tabs"></div>
  <div id="panel"></div>
</div>
</div>
<div id="view"></div><div id="tip"></div>
<div id="modal"><div class="box"><div style="display:flex;justify-content:space-between;align-items:center"><b>Markdown for an LLM</b><button id="mclose">Close</button></div><div class="muted">Copying to the clipboard was blocked here; select all and copy.</div><textarea id="mtext" readonly></textarea></div></div>
<script>
{
const DATA = __DATA__;
const KC = {reg:'var(--reg)',stack:'var(--stack)',value:'var(--value)',mem:'var(--mem)'};
const KT = {reg:'var(--reg-t)',stack:'var(--stack-t)',value:'var(--value-t)',mem:'var(--mem-t)'};
const KN = {reg:'register',stack:'stack',value:'computed value',mem:'memory',gone:'optimized out'};
const HZ = {'div':'div','fp-div':'fdiv','atomic':'atomic','fence':'fence','serialize':'serialize','tsc':'rdtsc','syscall':'syscall',
  'pause':'pause','stack-probe':'probe','avx-sse-mix':'avx/sse','stack-protector':'canary','tls':'tls','call':'got call',
  'indirect-call':'indirect','indirect-jump':'ind. jump','heavy-call':'heavy call','jcc-erratum':'JCC 32B','sf-trip':'st→ld',
  'sf-stall':'SF stall','loop-align':'align','large-frame':'big frame'};
let cur = 0, sel = -1, showSrc = true, tab = 'vars', VIS = [];
// big functions (thousands of rows, hundreds of inlined variables): cap lanes and render rows in pages
const LANE_CAP = 48, ROW_PAGE = 4000;
let allLanes = false, rowPage = 0;
// The timeline starts empty: variables are added from the Variables tab (or by clicking one in Findings).
// Keys are name + inlined-from, so a variable stays on the timeline when you switch to another function.
let onTL = [], seeded = new Set(), vfil = {where: new Set(), kind: new Set()}, vsearch = '';
const vkey = v => v.n + '|' + (v.inl || '');
const onTimeline = v => onTL.includes(vkey(v));
function addTL(vs){   // arrays keep their elements right after them
  vs = vs.slice().sort((a, b) => (a.parent ?? a.i) - (b.parent ?? b.i) || (a.el ?? -1) - (b.el ?? -1));
  for (const v of vs) if (!onTimeline(v)) onTL.push(vkey(v));
}
function delTL(vs){ const ks = new Set(vs.map(vkey)); onTL = onTL.filter(k => !ks.has(k)); }
// register classes from register names (x86 and AArch64 spellings)
function regClass(r){
  if (/^[xyz]mm\d+$/.test(r) || /^[vqd]\d+$/.test(r)) return 'simd';
  if (/^k[0-7]$/.test(r) || /^p\d+$/.test(r)) return 'mask';
  if (/^(st\d?|mm\d)$/.test(r)) return 'x87';
  return 'gpr';
}
function regsOf(s){
  if (s.pc) return s.pc.filter(p => p[0] === 'reg').map(p => p[1]);
  if (s.k !== 'reg') return [];
  return s.lab.replace(/[{}]/g, '').split(',').map(x => x.trim()).filter(x => /^[a-z]+\d*[a-z]*$/.test(x));
}
const vecAliases = r => { const m = /^[xyz]mm(\d+)$/.exec(r); return m ? ['xmm', 'ymm', 'zmm'].map(p => p + m[1]) : [r]; };
// per-element pseudo-variables for arrays (T x[N], std::array): acc[0], acc[1], ... from DWARF pieces or the stack slot
function elements(f, v){
  const [n, es] = v.arr, out = [];
  if (n > 64) return out;
  for (let i = 0; i < n; i++){
    const lo = i * es, hi = lo + es, segs = [];
    for (const s of v.segs){
      let k = null, lab = '', hl = [], cr = [], sl = [];
      if (s.pc){
        let off = 0; const parts = [];
        for (const p of s.pc){ if (off < hi && off + p[2] > lo) parts.push(p); off += p[2]; }
        const ks = [...new Set(parts.map(p => p[0]))].filter(x => x !== 'gone');
        if (!ks.length) continue;
        k = ['stack', 'mem', 'reg', 'value'].find(x => ks.includes(x)) || ks[0];
        const regs = [...new Set(parts.filter(p => p[0] === 'reg').map(p => p[1]))];
        lab = k === 'reg' ? (regs.length === 1 ? regs[0] : '{' + regs.join(',') + '}') : k === 'value' ? '= computed' : parts[0][1].replace(/^(stack|memory) /, '');
        hl = regs.flatMap(vecAliases);
      } else if (s.k === 'stack' && s.cr && s.cr.length){
        k = 'stack';
        const m = /^\[(\w+)([+-]0x[0-9a-f]+|[+-]\d+)?\]$/.exec(s.lab);
        const o = parseInt(m && m[2] || '0') + lo;
        lab = m ? (o ? `[${m[1]}${o < 0 ? '-' : '+'}0x${Math.abs(o).toString(16)}]` : `[${m[1]}]`) : `${s.lab} +${lo}`;
        cr = [[s.cr[0][0] + lo, es]]; sl = [lab];
      } else { k = s.k; lab = s.lab; hl = s.hl; }
      segs.push({r0: s.r0, r1: s.r1, k, lab, d: s.d + ` (element ${i}: bytes ${lo}-${hi - 1})`, hl, sl, cr});
    }
    const tot = {}; let all = 0;
    for (const s of segs){ tot[s.k] = (tot[s.k] || 0) + s.r1 - s.r0 + 1; all += s.r1 - s.r0 + 1; }
    const pall = v.segs.reduce((a, s) => a + s.r1 - s.r0 + 1, 0) || 1;
    const bd = {}; for (const [k, c] of Object.entries(tot)) bd[k] = Math.round(1000 * c / pall) / 10;
    if (all < pall) bd.gone = Math.round(1000 * (pall - all) / pall) / 10;
    const st = !segs.length ? 'GONE' : tot.stack ? (tot.reg ? 'SPILL' : 'STACK') : tot.reg ? 'REG' : tot.mem ? 'MEM' : 'VALUE';
    out.push({n: `${v.n}[${i}]`, inl: v.inl, p: v.p, line: v.line, sz: es, st, bd, tmp: false,
              vec: v.arr[3] ? v.arr[2] : null, segs, cp: [], parent: v.i, el: i, idle: v.idle});
  }
  return out;
}
function prep(f){
  if (f._prep) return;
  f._prep = true;
  const base = f.vars.length;
  for (let i = 0; i < base; i++){ const v = f.vars[i]; v.i = i; if (v.arr) for (const e of elements(f, v)) f.vars.push(e); }
  f.vars.forEach((v, i) => {
    v.i = i;
    const rc = new Set();
    for (const s of v.segs) for (const r of regsOf(s)) rc.add(regClass(r));
    for (const c of (v.cp || [])) for (const r of c.regs) rc.add(regClass(r));
    v.rc = rc;
  });
  const lr = {}; for (const L of f.loops) lr[L.id] = L.rows || [];
  for (const v of f.vars) if (v.idle) v.idleRows = new Set(v.idle.flatMap(id => lr[id] || []));
  if (!seeded.has(cur) && DATA.pins && DATA.pins.length){ addTL(f.vars.filter(v => DATA.pins.includes(v.n) && v.parent == null)); }
  seeded.add(cur);
}
// filters of the Variables tab: within a group any chip matches, across groups all must
const WHERE = [['gpr', 'GPR', v => v.rc.has('gpr')], ['simd', 'SIMD', v => v.rc.has('simd')], ['mask', 'mask', v => v.rc.has('mask')],
  ['stack', 'stack', v => !!(v.bd.stack)], ['spill', 'spilled / reloaded', v => v.st === 'SPILL' || (v.cp || []).some(c => c.how === 'load')],
  ['value', 'computed', v => !!(v.bd.value)], ['mem', 'memory', v => !!(v.bd.mem)], ['gone', 'optimized out', v => !v.segs.length]];
const KINDS = [['param', 'parameters', v => v.p && !v.tmp], ['local', 'locals', v => !v.p && !v.tmp && !v.inl], ['inl', 'inlined', v => !!v.inl],
  ['vec', 'SIMD types', v => !!v.vec || !!(v.arr && v.arr[3])], ['arr', 'arrays & elements', v => !!v.arr || v.parent != null],
  ['tmp', 'compiler temporaries', v => v.tmp]];
function vmatch(v, q){
  const terms = (q || '').toLowerCase().split(/[\s,]+/).filter(Boolean);
  if (!terms.length) return true;
  return terms.some(t => t[0] === ':' ? String(v.line) === t.slice(1)
                     : t[0] === '@' ? (v.inl || '').toLowerCase().includes(t.slice(1))
                     : v.n.toLowerCase().includes(t));
}
function listVars(f){
  const W = WHERE.filter(x => vfil.where.has(x[0])), K = KINDS.filter(x => vfil.kind.has(x[0]));
  return f.vars.filter(v => vmatch(v, vsearch) && (!W.length || W.some(x => x[2](v))) && (!K.length || K.some(x => x[2](v))));
}
function laneVars(f){
  prep(f);
  const pos = v => { const k = onTL.indexOf(vkey(v)); return k < 0 ? onTL.length : k; };
  return f.vars.filter(v => onTimeline(v) || v.i === sel).sort((a, b) => pos(a) - pos(b) || a.i - b.i);
}
const $ = id => document.getElementById(id);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const hasHeat = DATA.funcs.some(f => f.heat);

function funcLabel(i){
  const f = DATA.funcs[i];
  const sp = f.vars.filter(v => !v.tmp && (v.st==='SPILL'||v.st==='STACK')).length;
  const rl = reloads(f), sr = serious(f);
  const tags = [f.inlines ? 'inlines ' + f.inlines.join(', ') : '', f.heat ? f.heat.share.toFixed(1) + '% hot' : '', sp ? `${sp} on stack` : '', rl ? `${rl} reload${rl>1?'s':''}` : '',
                sr ? `${sr} issue${sr>1?'s':''}` : ''].filter(Boolean).join(', ');
  return (f.bin && DATA.multi ? `[${f.bin}]  ` : '') + f.name + (tags ? `  (${tags})` : '');
}
function reloads(f){ return f.vars.reduce((n, v) => n + (v.cp||[]).filter(c => c.how === 'load').length, 0); }
function serious(f){ return f.findings.filter(x => x.sev === 'high' || x.sev === 'medium').length; }

function init(){
  const fs = $('fn');
  const order = DATA.funcs.map((f, i) => i);
  if (hasHeat) order.sort((a, b) => ((DATA.funcs[b].heat||{}).total||0) - ((DATA.funcs[a].heat||{}).total||0));
  FORDER = order;
  let best = order[0] || 0;
  if (!hasHeat){
    let bn = -1;
    DATA.funcs.forEach((f, i) => { const n = reloads(f) * 3 + serious(f); if (n > bn){ bn = n; best = i; } });
  }
  cur = best; fillFuncs('');
  fs.onchange = () => { if (fs.value !== '') goFunc(+fs.value); };
  $('fq').oninput = e => fillFuncs(e.target.value);
  $('fq').onkeydown = e => { if (e.key === 'Enter'){ const o = [...fs.options].find(o => o.value !== ''); if (o) goFunc(+o.value); } };

  $('src').onchange = e => { showSrc = e.target.checked; render(); };
  $('next').onclick = () => jump(1); $('prev').onclick = () => jump(-1);
  $('llm').onclick = copyLLM; $('mclose').onclick = () => $('modal').style.display = 'none';
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    if (e.key === 'j') jump(1); else if (e.key === 'k') jump(-1);
    else if (e.key === '/'){ e.preventDefault(); tab = 'vars'; $('drawer').classList.remove('closed'); renderTabs(); $('vsearch').focus(); }
    else if (e.key === 'Escape'){ $('modal').style.display = 'none'; }
  });
  const v = $('view');
  v.addEventListener('click', e => {
    const a = e.target.closest('[data-act]');
    if (a){
      const act = a.dataset.act;
      if (act === 'quick'){
        const f = DATA.funcs[cur], q = a.dataset.q;
        addTL(f.vars.filter(v => v.parent == null && (q.startsWith('spilled') ? !v.tmp && (v.st === 'SPILL' || v.st === 'STACK') :
          q.startsWith('SIMD') ? v.rc.has('simd') : q === 'GPRs' ? !v.tmp && v.rc.has('gpr') : v.p)));
      }
      else if (act === 'lanes') allLanes = !allLanes;
      else if (act === 'next') rowPage++;
      else if (act === 'prev') rowPage = Math.max(0, rowPage - 1);
      render(act !== 'lanes');
      return;
    }
    const rm = e.target.closest('[data-rm]');
    if (rm){ const vi = +rm.dataset.rm; delTL([DATA.funcs[cur].vars[vi]]); if (sel === vi) sel = -1; render(); return; }
    const t = e.target.closest('[data-v]'); if (!t) return;
    const vi = +t.dataset.v; sel = (sel === vi) ? -1 : vi; render();
  });
  v.addEventListener('mousemove', tip); v.addEventListener('mouseleave', () => $('tip').style.display='none');
  $('panel').addEventListener('click', e => {
    const ad = e.target.closest('[data-add]');
    if (ad){
      const f = DATA.funcs[cur], v = f.vars[+ad.dataset.add];
      if (onTimeline(v)) delTL([v]); else addTL([v]);
      render(); return;
    }
    const ch = e.target.closest('[data-chip]');
    if (ch){ const [g, id] = ch.dataset.chip.split(':'); const S = vfil[g]; S.has(id) ? S.delete(id) : S.add(id); fillVarList(); return; }
    const bulk = e.target.closest('[data-bulk]');
    if (bulk){
      const f = DATA.funcs[cur];
      if (bulk.dataset.bulk === 'add') addTL(listVars(f));
      else if (bulk.dataset.bulk === 'rm') delTL(listVars(f));
      else { onTL = []; vfil.where.clear(); vfil.kind.clear(); }
      render(); return;
    }
    const pv = e.target.closest('[data-pv]');
    if (pv){
      const vi = +pv.dataset.pv, v = DATA.funcs[cur].vars[vi];
      addTL([v]); sel = vi; render();
      if (v.segs.length) goRow(v.segs[0].r0);
      return;
    }
    const t = e.target.closest('[data-go]'); if (!t) return;
    const [fi, row, vname] = t.dataset.go.split('|');
    if (+fi !== cur) goFunc(+fi);
    if (vname){ const f = DATA.funcs[cur]; prep(f); const vi = f.vars.findIndex(x => x.n === vname); if (vi >= 0){ sel = vi; addTL([f.vars[vi]]); } render(); }
    goRow(+row);
  });
  new ResizeObserver(() => document.documentElement.style.setProperty('--hh', $('top').offsetHeight + 'px')).observe($('top'));
  render(true);
}

let FORDER = [];
function shortName(n){ const s = n.replace(/\(.*$/, ''); return s.length > 48 ? '…' + s.slice(-47) : s; }
function goFunc(fi){
  cur = fi; sel = -1; rowPage = 0;
  const fs = $('fn'); if (![...fs.options].some(o => o.value === String(fi))) { $('fq').value = ''; fillFuncs(''); }
  fs.value = cur; render(true);
}
function fillFuncs(q){
  const fs = $('fn'), ql = q.trim().toLowerCase(), opts = [];
  const hits = FORDER.filter(i => !ql || DATA.funcs[i].name.toLowerCase().includes(ql));
  if (ql && !hits.includes(cur)) opts.push(`<option value="">${hits.length ? hits.length + ' matching function' + (hits.length > 1 ? 's' : '') + ' (pick one, or press Enter for the first)' : 'no function matches'}</option>`);
  for (const i of hits) opts.push(`<option value="${i}">${esc(funcLabel(i))}</option>`);
  fs.innerHTML = opts.join('');
  fs.value = hits.includes(cur) ? String(cur) : '';
}
function disp(v, r){
  const si = v.at[r];
  if (si < 0) return null;
  const ci = v.ca[r];
  if (ci >= 0) return {key: 'c' + ci, k: 'reg', c: v.cp[ci], s: v.segs[si]};
  const s = v.segs[si];
  return {key: 's' + si, k: s.k, lab: s.lab, s};
}

function markRows(f){
  const s = new Set(f.ev.map(e => e.r));
  for (const v of f.vars) for (const c of (v.cp||[])) s.add(c.r0);
  return [...s].sort((a, b) => a - b);
}
function goRow(r){
  let view = $('view'), el = view.querySelector(`.r[data-r="${r}"]`);
  if (!el){
    const j = VIS.indexOf(r);
    if (j < 0) return;
    rowPage = Math.floor(j / ROW_PAGE); render(); view = $('view');
    el = view.querySelector(`.r[data-r="${r}"]`);
    if (!el) return;
  }
  view.scrollTop = el.offsetTop - view.clientHeight / 2;
  el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
}
function jump(dir){
  const f = DATA.funcs[cur], view = $('view');
  const marks = new Set(markRows(f));
  const els = [...view.querySelectorAll('.r[data-r]')].filter(el => marks.has(+el.dataset.r));
  if (!els.length) return;
  const mid = view.scrollTop + view.clientHeight / 2;
  let t = dir > 0 ? els.find(el => el.offsetTop > mid + 2) : [...els].reverse().find(el => el.offsetTop < mid - 2);
  if (!t) t = dir > 0 ? els[0] : els[els.length - 1];
  goRow(+t.dataset.r);
}

function highlight(row, seg, copy){
  const ops = row.o || '';
  const spans = [];
  if (seg && seg.cr && seg.cr.length && row.mo)
    for (const [s, e, c, w] of row.mo)
      if (seg.cr.some(([cc, sz]) => c < cc + sz && cc < c + w)) spans.push([s, e]);
  const hl = (seg ? seg.hl : []).concat(copy ? copy.hl : []);
  const re = hl.length ? new RegExp('\\b(' + hl.map(reEsc).join('|') + ')\\b', 'g') : null;
  const plain = t => re ? esc(t).replace(re, '<mark>$1</mark>') : esc(t);
  spans.sort((a, b) => a[0] - b[0]);
  let out = '', p = 0;
  for (const [s, e] of spans){ if (s < p) continue; out += plain(ops.slice(p, s)) + '<mark>' + esc(ops.slice(s, e)) + '</mark>'; p = e; }
  return out + plain(ops.slice(p));
}

function render(reset){
  const f = DATA.funcs[cur], view = $('view');
  const keep = reset ? [0,0] : [view.scrollTop, view.scrollLeft];
  const fr = f.frame || {};
  $('meta').textContent = `${f.bin && DATA.multi ? f.bin+' · ' : ''}${f.file}${f.line?':'+f.line:''} · 0x${f.addr} · ${f.size} bytes` +
    (fr.bytes != null ? ` · frame ${fr.bytes} B` : '') + (f.heat ? ` · ${f.heat.share.toFixed(1)}% of ${f.heat.unit}` : '');
  let vars = laneVars(f);
  const nAll = vars.length;
  if (!allLanes && vars.length > LANE_CAP){
    // keep the most relevant lanes: the selected one, spilled/reloaded ones, params, then by coverage
    const evn = {}; for (const e of f.ev) evn[e.v] = (evn[e.v] || 0) + 1;
    const score = v => (v.i === sel ? 1e9 : 0) - onTL.indexOf(vkey(v)) * 1e6 + (evn[v.i] || 0) * 100 + ((v.st === 'SPILL' || v.st === 'STACK') ? 500 : 0) +
      (v.p ? 200 : 0) + v.segs.reduce((a, s) => a + s.r1 - s.r0 + 1, 0) / 50;
    const keepSet = new Set(vars.slice().sort((a, b) => score(b) - score(a)).slice(0, LANE_CAP).map(v => v.i));
    vars = vars.filter(v => keepSet.has(v.i));
  }
  const R = f.rows.length;
  for (const v of vars){
    v.at = new Int32Array(R).fill(-1);
    v.segs.forEach((s,si) => { for (let r=s.r0; r<=s.r1; r++) v.at[r] = si; });
    v.ca = new Int32Array(R).fill(-1);
    (v.cp||[]).forEach((c,ci) => { for (let r=c.r0; r<=c.r1; r++) v.ca[r] = ci; });
  }
  const vis = []; f.rows.forEach((row,r) => { if (showSrc || row.t !== 's') vis.push(r); });
  VIS = vis;
  const pages = Math.max(1, Math.ceil(vis.length / ROW_PAGE));
  if (rowPage >= pages) rowPage = pages - 1;
  const j0 = rowPage * ROW_PAGE, j1 = Math.min(vis.length, j0 + ROW_PAGE);
  const evAt = {}; for (const e of f.ev) (evAt[e.r] = evAt[e.r] || []).push(e);
  const hzAt = {}; for (const h of f.hz) (hzAt[h.r] = hzAt[h.r] || []).push(h);
  const sv = sel >= 0 ? f.vars[sel] : null;
  const maxd = Math.max(0, ...f.rows.map(r => r.d || 0));
  const gw = maxd ? 8 + maxd * 7 + 10 : 0, hw = f.heat ? 56 : 0;
  view.style.setProperty('--hw', hw + 'px'); view.style.setProperty('--gw', gw + 'px');
  view.style.setProperty('--cols', `76px ${hw}px ${gw}px minmax(var(--asmw,380px),480px) repeat(${vars.length}, 96px)`);
  view.classList.toggle('dimmed', !!sv);
  const hmax = f.heat ? Math.max(1, f.heat.max) : 1;
  // loop depth for source rows: the smaller of the instruction rows around them
  const depth = new Int32Array(R);
  let lastD = 0;
  for (let r = 0; r < R; r++){ if (f.rows[r].t === 'i') lastD = f.rows[r].d || 0; depth[r] = f.rows[r].t === 'i' ? lastD : -1; }
  let nextD = 0;
  for (let r = R - 1; r >= 0; r--){ if (f.rows[r].t === 'i') nextD = depth[r]; else depth[r] = Math.min(nextD, r ? Math.max(0, depth[r-1]) : 0); }

  const out = [];
  out.push(`<div class="r hd"><div class="c addr">address</div><div class="c hc">${hw ? 'heat' : ''}</div><div class="c gut">${gw ? '<span class="muted" style="padding-left:4px">loop</span>' : ''}</div><div class="c asm">instruction</div>`);
  for (const v of vars){
    const bd = Object.entries(v.bd).map(([k,p]) => `<span style="width:${p}%;background:${KC[k]||'var(--chip)'}"></span>`).join('');
    const sub = v.tmp ? 'compiler temp' : v.parent != null ? 'element of ' + f.vars[v.parent].n : (v.inl ? '@'+v.inl : (v.p ? 'param' : 'local')) + (v.line ? ' :'+v.line : '');
    const rl = (v.cp||[]).some(c=>c.how==='load') ? '<span class="st RL" title="reloaded from the stack into a register">↑</span>' : '';
    out.push(`<div class="vh${v.i===sel?' sel':''}${v.tmp?' tmp':''}${v.parent!=null?' el':''}" data-v="${v.i}" title="${esc(v.n)}${v.inl?' (inlined from '+esc(v.inl)+')':''}${v.tmp?' - a value the compiler spilled to the stack; it has no source variable':''}&#10;${esc(Object.entries(v.bd).map(([k,p])=>KN[k]+' '+p+'%').join(', '))}${v.sz?'&#10;'+v.sz+' bytes':''}${v.vec?'&#10;vector '+esc(v.vec):''}">
      <div class="nm"><span class="x" data-rm="${v.i}" title="remove from the timeline">×</span>${esc(v.n)}</div><div class="sub"><span class="st ${v.st}">${v.st}</span>${rl}${esc(sub)}</div><div class="bd">${bd}</div></div>`);
  }
  out.push('</div>');
  const notes = [];
  if (!vars.length){
    const q = (lab, fn) => { const n = f.vars.filter(fn).length; return n ? `<button data-act="quick" data-q="${lab}">${lab} (${n})</button>` : ''; };
    out.push(`<div class="empty">The timeline is empty. Add variables in the <b>Variables</b> tab (<b>+</b> on a row, or filter and “add all shown”), or add: ` +
      [q('spilled / on stack', v => v.parent == null && !v.tmp && (v.st === 'SPILL' || v.st === 'STACK')), q('SIMD registers', v => v.parent == null && v.rc.has('simd')),
       q('GPRs', v => v.parent == null && !v.tmp && v.rc.has('gpr')), q('parameters', v => v.p && v.parent == null)].join('') + '</div>');
  }
  if (nAll > vars.length) notes.push(`showing ${vars.length} of ${nAll} variables (spilled/reloaded and parameters first) <button data-act="lanes">show all</button>`);
  else if (allLanes && nAll > LANE_CAP) notes.push(`showing all ${nAll} variables <button data-act="lanes">show the ${LANE_CAP} most relevant</button>`);
  if (pages > 1) notes.push(`rows ${j0 + 1}-${j1} of ${vis.length} ` +
    (rowPage > 0 ? '<button data-act="prev">previous</button> ' : '') + (rowPage < pages - 1 ? '<button data-act="next">next</button>' : ''));
  const noteHtml = notes.length ? `<div class="bignote">${notes.join(' · ')}</div>` : '';
  out.push(noteHtml);

  for (let j = j0; j < j1; j++){ const r = vis[j];
    const row = f.rows[r];
    let cls = 'r ' + row.t + (row.cold ? ' cold' : ''), left;
    let heatc = '<div class="c hc"></div>', gut = '<div class="c gut"></div>';
    if (hw && row.h){
      const pct = 100 * row.h / Math.max(1, f.heat.total);
      heatc = `<div class="c hc" title="${row.h} ${esc(f.heat.unit)} (${pct.toFixed(2)}% of this function)"><span class="hb" style="width:${Math.max(2, 30 * row.h / hmax)}px"></span><span class="hv">${pct >= 0.5 ? pct.toFixed(pct >= 10 ? 0 : 1) : ''}</span></div>`;
    }
    const d = row.t === 'i' ? (row.d || 0) : Math.max(0, depth[r]);
    if (gw && (d || row.lh != null || row.be)){
      let g = '';
      for (let i = 0; i < d; i++) g += `<span class="lv" style="left:${6 + i*7}px;opacity:${0.45 + 0.55*(i+1)/Math.max(1,maxd)}"></span>`;
      if (row.lh != null) g += `<span class="gl" style="left:${8 + d*7}px" title="loop L${row.lh} header">⟳</span>`;
      else if (row.be) g += `<span class="gl" style="left:${8 + d*7}px" title="jumps back to the loop header">↩</span>`;
      gut = `<div class="c gut" style="position:sticky">${g}</div>`;
    }
    if (row.t === 'i'){
      if (/^(call|bl|blr|jal|jalr)$/.test(row.m)) cls += ' call';
      let ops = esc(row.o);
      if (sv && sv.at && sv.at[r] >= 0){
        cls += ' live';
        const c = sv.ca[r] >= 0 ? sv.cp[sv.ca[r]] : null;
        ops = highlight(row, sv.segs[sv.at[r]], c);
      }
      const evs = (evAt[r]||[]).filter(e => vars.some(v => v.i===e.v)).map(e =>
        `<span class="ev ${e.k}" data-v="${e.v}" title="${e.k==='store'?'writes':'reads'} ${esc(f.vars[e.v].n)} ${e.k==='store'?'to':'from'} its stack slot">${e.k==='store'?'↓ ':'↑ '}${esc(f.vars[e.v].n)}</span>`).join('');
      const seen = new Set();
      const hzs = (hzAt[r]||[]).filter(h => { const k = h.kind; if (seen.has(k)) return false; seen.add(k); return true; }).map(h =>
        `<span class="hz ${h.sev}" title="${esc(h.msg)}">${esc(HZ[h.kind] || h.kind)}</span>`).join('');
      const cn = row.cn ? `<span class="cn">&lt;${esc(row.cn)}&gt;</span>` : '';
      left = `<div class="c addr">${row.a}</div>${heatc}${gut}<div class="c asm"><span class="m">${esc(row.m)}</span><span class="o">${ops}</span>${cn}${evs}${hzs}</div>`;
    } else if (row.t === 's'){
      const other = row.f !== f.file ? `<span class="sf">${esc(row.f)}</span>` : '';
      left = `<div class="c addr">line ${row.l}</div>${heatc}${gut}<div class="c asm" title="${esc(row.f)}:${row.l}  ${esc(row.x)}">${other}${esc(row.x.trim()) || '&nbsp;'}</div>`;
    } else {
      left = `<div class="c addr"></div>${heatc}${gut}<div class="c asm">${esc(row.x)}</div>`;
    }
    const lanes = vars.map((v, li) => {
      const on = v.i === sel ? ' on' : '';
      const dd = disp(v, r);
      if (!dd) return '';                // empty cells are not emitted: lanes are placed by grid column
      const gc = `grid-column:${5 + li}`;
      const pd = j > 0 ? disp(v, vis[j-1]) : null, nd = j < vis.length-1 ? disp(v, vis[j+1]) : null;
      const start = !pd || pd.key !== dd.key, end = !nd || nd.key !== dd.key;
      let lab = '';
      if (start){
        let t, lc = 'lab';
        if (dd.c) t = (dd.c.how === 'load' ? '↑ ' : '') + dd.c.regs.join(',');
        else if (pd && pd.c && pd.c.how === 'load'){ t = 'only ' + dd.lab; lc += ' re'; }
        else t = (pd ? '→ ' : '') + dd.lab;
        lab = `<span class="${lc}" style="--k:${KT[dd.k]}">${esc(t)}</span>`;
      }
      const thin = dd.c ? `<div class="tbar${start?' s':''}${end?' e':''}"></div>` : '';
      const idle = dd.k === 'stack' && v.idleRows && v.idleRows.has(r) ? ' idle' : '';
      return `<div class="ln${on}" style="${gc}" data-v="${v.i}" data-r="${r}">${thin}<div class="bar ${dd.k}${start?' s':''}${end?' e':''}${idle}" style="--k:${KC[dd.k]}"></div>${lab}</div>`;
    }).join('');
    out.push(`<div class="${cls}" data-r="${r}">${left}${lanes}</div>`);
  }
  if (pages > 1) out.push(noteHtml);
  view.innerHTML = out.join('');
  view.scrollTop = keep[0]; view.scrollLeft = keep[1];
  renderTabs();
}

// ---------------------------------------------------------------- drawer
function renderTabs(){
  const f = DATA.funcs[cur];
  const fn = f.findings.filter(x => x.sev !== 'info').length;
  prep(f);
  const tabs = [['vars', 'Variables', f.vars.filter(v => v.parent == null).length], ['findings', 'Findings', fn], ['loops', 'Loops', f.loops.length], ['frame', 'Frame', null],
                ['types', 'Types', (f.types||[]).length]];
  if (DATA.diff) tabs.push(['diff', 'Diff', DATA.diff.functions.filter(e => e.status !== 'same').length]);
  tabs.push(['build', 'Build', null]);
  const closed = $('drawer').classList.contains('closed');
  $('tabs').innerHTML = tabs.map(([id, lab, n]) => `<button class="${id===tab && !closed?'on':''}" data-tab="${id}">${lab}${n!=null?`<span class="cnt">${n}</span>`:''}</button>`).join('') +
    `<span class="sp"></span><button data-tab="_toggle" title="show or hide the details">${closed ? 'Show details ▾' : 'Hide ▴'}</button>`;
  $('tabs').onclick = e => {
    const b = e.target.closest('[data-tab]'); if (!b) return;
    if (b.dataset.tab === '_toggle') $('drawer').classList.toggle('closed');
    else { tab = b.dataset.tab; $('drawer').classList.remove('closed'); }
    renderTabs();
  };
  const P = $('panel');
  P.onchange = e => { if (e.target.id === 'finfo'){ showInfo = e.target.checked; renderTabs(); } };
  if (tab === 'findings') P.innerHTML = panelFindings(f);
  P.classList.toggle('vp', tab === 'vars');
  if (tab === 'vars'){ P.innerHTML = panelVars(f); fillVarList(); }
  else if (tab === 'loops') P.innerHTML = panelLoops(f);
  else if (tab === 'frame') P.innerHTML = panelFrame(f);
  else if (tab === 'types') P.innerHTML = panelTypes(f);
  else if (tab === 'diff') P.innerHTML = panelDiff();
  else P.innerHTML = panelBuild(f);
}
let showInfo = false;
function panelFindings(f){
  const all = f.findings.filter(x => showInfo || x.sev !== 'info');
  const nInfo = f.findings.filter(x => x.sev === 'info').length;
  const tog = `<label class="ck" style="margin:2px 0 6px"><input type="checkbox" id="finfo" ${showInfo?'checked':''}> include ${nInfo} informational item${nInfo!==1?'s':''} (spills outside loops, loop estimates, canary...)</label>`;
  const list = all.slice(0, 300);
  if (!list.length) return tog + '<p class="muted">No issues in this function.</p>';
  const h = f.heat;
  return tog + `<table class="t"><thead><tr><th>severity</th><th>kind</th><th>what</th><th>source</th><th class="n">address</th>${h?'<th class="n">heat</th>':''}</tr></thead><tbody>` +
    list.map(x => `<tr class="click" data-go="${cur}|${x.row}|${esc(x.var||'')}"><td><span class="sev ${x.sev}">${x.sev}</span></td><td class="kd">${esc(x.kind)}</td><td>${esc(x.msg)}</td><td class="kd" title="${esc(x.user_src && x.user_src !== x.src ? 'your code: ' + x.user_src + '  ' + (x.user_text||'') + '\ninlined via ' + (x.inlined_via||[]).slice().reverse().join(' → ') : '')}">${esc(x.src||'')}${x.user_src && x.user_src !== x.src ? `<br><span class="muted">← ${esc(x.user_src)}</span>` : ''}</td><td class="n kd">0x${x.addr}</td>${h?`<td class="n">${x.heat_pct!=null?x.heat_pct+'%':''}</td>`:''}</tr>`).join('') +
    '</tbody></table>' + (all.length > 300 ? `<p class="muted">${all.length - 300} more not shown.</p>` : '');
}
function panelLoops(f){
  if (!f.loops.length) return '<p class="muted">No loops in this function.</p>';
  return `<table class="t"><thead><tr><th>loop</th><th>source</th><th class="n">depth</th><th class="n">instructions</th><th class="n">bytes</th><th class="n">header offset in 64 B line</th>${f.heat?'<th class="n">heat</th>':''}<th class="n">cycles / iteration</th><th class="n">IPC</th><th>notes</th></tr></thead><tbody>` +
    f.loops.map(L => { const m = L.mca || {};
      const bn = (m.bottleneck||[]).length ? `<details><summary class="muted">bottleneck</summary><pre class="bn">${esc(m.bottleneck.join('\n'))}</pre></details>` : '';
      const note = [L.simd ? L.simd.summary : '', m.note, m.error ? 'llvm-mca: ' + m.error : '', (m.dropped||[]).length ? `skipped ${m.dropped.length} instruction(s) llvm-mca could not parse` : '', L.calls.length ? 'calls ' + L.calls.slice(0,3).join(', ') : ''].filter(Boolean).map(esc).join('<br>');
      return `<tr class="click" data-go="${cur}|${L.hdr_row}|"><td class="kd">L${L.id}${L.inner?'':' (outer)'}</td><td><span class="kd">${esc(L.line||'0x'+L.header)}</span> <span class="muted">${esc((L.src||'').slice(0,70))}</span></td><td class="n">${L.depth}</td><td class="n">${L.insns}</td><td class="n">${L.bytes}</td><td class="n">${L.align}</td>${f.heat?`<td class="n">${L.heat||0}</td>`:''}<td class="n">${m.cycles_per_iter!=null?m.cycles_per_iter:''}</td><td class="n">${m.ipc!=null?m.ipc:''}</td><td>${note}${bn}</td></tr>`; }).join('') +
    `</tbody></table><p class="muted">Cycle estimates: llvm-mca${f.loops.find(L=>L.mca&&L.mca.cpu)?' on '+esc(f.loops.find(L=>L.mca&&L.mca.cpu).mca.cpu):''}, steady state with L1 hits and perfect branch prediction; time inside called functions is not included.</p>`;
}
function panelVars(f){
  const chip = (g, [id, lab, fn]) => { const n = f.vars.filter(fn).length;
    return `<button class="chip${vfil[g].has(id) ? ' on' : ''}" data-chip="${g}:${id}"${n ? '' : ' disabled style="opacity:.4"'}>${lab}<span class="cc">${n}</span></button>`; };
  return `<div class="vctl"><input id="vsearch" class="q" type="search" placeholder="name  @inlined-from  :line" value="${esc(vsearch)}" title="Any of the words: part of the name, @ part of the inlined-from function, : declaration line (press / anywhere)">` +
    `<span class="chips"><span class="gl">in</span>${WHERE.map(x => chip('where', x)).join('')}</span>` +
    `<span class="chips"><span class="gl">kind</span>${KINDS.map(x => chip('kind', x)).join('')}</span></div>` +
    `<div class="vctl"><span id="vcount" class="muted"></span><button data-bulk="add">add all shown</button><button data-bulk="rm">remove shown</button><button data-bulk="clear">clear timeline and filters</button></div><div id="vlist"></div>`;
}
function fillVarList(){
  const f = DATA.funcs[cur], el = $('vlist'); if (!el) return;
  const inp = $('vsearch');
  if (inp && !inp.oninput) inp.oninput = e => { vsearch = e.target.value.trim(); fillVarList(); };
  for (const b of document.querySelectorAll('#panel [data-chip]')){ const [g, id] = b.dataset.chip.split(':'); b.classList.toggle('on', vfil[g].has(id)); }
  const evn = {}; for (const e of f.ev){ evn[e.v] = evn[e.v] || [0, 0]; evn[e.v][e.k === 'store' ? 0 : 1]++; }
  const rank = {SPILL: 0, STACK: 1, MEM: 2, REG: 3, VALUE: 4, GONE: 5};
  const shown = listVars(f), keep = new Set(shown.map(v => v.i));
  // parents first, their elements right under them (an element that matches brings its array along)
  const top = f.vars.filter(v => v.parent == null && (keep.has(v.i) || f.vars.some(e => e.parent === v.i && keep.has(e.i))))
    .sort((a, b) => (a.tmp - b.tmp) || ((rank[a.st] ?? 9) - (rank[b.st] ?? 9)) || a.n.localeCompare(b.n));
  $('vcount').textContent = `${shown.length} of ${f.vars.length} shown · ${laneVars(f).length} on the timeline`;
  if (!top.length){ el.innerHTML = '<p class="muted">No variable matches.</p>'; return; }
  const row = v => {
    const where = v.tmp ? 'compiler temporary' : v.parent != null ? 'element ' + v.el : (v.inl ? 'inlined from ' + v.inl : (v.p ? 'parameter' : 'local')) + (v.line ? ', line ' + v.line : '');
    const bd = Object.entries(v.bd).map(([k, p]) => KN[k] + ' ' + p + '%').join(', ') || 'no location (optimized out)';
    const [st, ld] = evn[v.i] || [0, 0];
    const on = onTimeline(v);
    const rc = [...v.rc].map(c => ({gpr: 'GPR', simd: 'SIMD', mask: 'mask', x87: 'x87'}[c])).join(' ');
    const ty = v.arr ? `${v.arr[0]} x ${v.arr[2]}` : (v.vec || '');
    const note = v.idle && v.bd.stack ? ` <span class="muted" title="No instruction in the loop reads or writes its stack slot: the variable is unused there, or the loop works on register copies the debug info does not describe.">· slot untouched in loop ${v.idle.map(i => 'L' + i).join(', ')}</span>` : '';
    return `<tr class="click${v.parent != null ? ' elr' : ''}" data-pv="${v.i}"><td><button class="add${on ? ' on' : ''}" data-add="${v.i}" title="${on ? 'remove from' : 'add to'} the timeline">${on ? '−' : '+'}</button></td>` +
      `<td><b class="mono">${esc(v.n)}</b>${ty ? ' <span class="rc">' + esc(ty) + '</span>' : ''}</td><td><span class="st ${v.st}">${v.st}</span></td><td class="rc">${rc}</td>` +
      `<td>${esc(where)}</td><td class="muted">${esc(bd)}${note}</td><td class="n">${st || ''}</td><td class="n">${ld || ''}</td></tr>`;
  };
  const rows = [];
  for (const v of top){
    rows.push(row(v));
    for (const e of f.vars) if (e.parent === v.i && (keep.has(e.i) || keep.has(v.i))) rows.push(row(e));
  }
  el.innerHTML = `<table class="t"><tr><th></th><th>variable</th><th>status</th><th>in</th><th>where</th><th>location</th><th class="n">stores</th><th class="n">reloads</th></tr>${rows.join('')}</table>`;
}
function panelFrame(f){
  const fr = f.frame || {};
  if (fr.bytes == null) return '<p class="muted">Stack frame unknown (no unwind info).</p>';
  const items = (fr.layout||[]);
  const maxsz = Math.max(8, ...items.map(e => e.size));
  let html = `<p>${fr.bytes} bytes from the caller's stack pointer down (${fr.pages} page${fr.pages!==1?'s':''}), ${fr.pushes} saved register${fr.pushes!==1?'s':''}${fr.canary?', stack protector':''}${fr.leaf?', leaf function':''}${fr.red_zone?', uses the red zone below rsp':''}.
    <span class="muted">Offsets are from the CFA (the caller's rsp before the call). The CFA is 16-byte aligned, so the dashed 64-byte line boundaries assume the best case where it is also 64-byte aligned.</span></p><div class="lay"><div class="muted">CFA offset</div><div class="muted">bytes</div><div class="muted">size</div><div class="muted">what</div>`;
  let lastLine = null;
  for (const e of items){
    const ln = Math.floor(e.off / 64);
    if (lastLine !== null && ln !== lastLine) html += `<div class="cl">64-byte line boundary</div>`;
    lastLine = ln;
    const kind = e.what.startsWith('saved') ? 'save' : (e.what === 'return address' ? 'ret' : (e.what.startsWith('compiler temporary') ? 'tmp' : ''));
    html += `<div class="kd">${e.off}</div><div class="kd">${e.size}</div><div><div class="bar2 ${kind}" style="width:${Math.max(2, 100*e.size/maxsz)}%"></div></div><div>${esc(e.what)}</div>`;
  }
  return html + '</div>';
}
function panelTypes(f){
  const keys = f.types || [];
  if (!keys.length) return '<p class="muted">No struct or class types reached from this function\'s variables (system-header types are hidden unless --all).</p>';
  return keys.map(k => { const t = DATA.types[k]; if (!t) return '';
    let rows = '', lastLine = 0;
    for (const m of t.members){
      if (m.hole_before) rows += `<tr><td class="n kd muted">${m.off - m.hole_before}</td><td class="n kd muted">${m.hole_before}</td><td colspan="2" class="bad">hole (padding)</td></tr>`;
      if (Math.floor(m.off/64) !== lastLine){ lastLine = Math.floor(m.off/64); rows += `<tr><td colspan="4" style="color:var(--loop);font-size:11px">— cache line ${lastLine} (byte ${lastLine*64}) —</td></tr>`; }
      rows += `<tr><td class="n kd">${m.off}</td><td class="n kd">${m.size}</td><td class="kd">${esc(m.name)}${m.bits?` <span class="muted">:${m.bits}</span>`:''}</td><td class="kd muted">${esc(m.type)}${m.crosses_line?' <span class="bad">crosses a 64-byte line</span>':''}</td></tr>`;
    }
    if (t.tail_padding) rows += `<tr><td></td><td class="n kd muted">${t.tail_padding}</td><td colspan="2" class="bad">tail padding</td></tr>`;
    return `<p><b class="kd">${esc(t.kind)} ${esc(t.name)}</b> <span class="muted">${t.size} bytes, ${t.lines} cache line${t.lines!==1?'s':''}, ${t.holes} bytes of holes${t.decl?', declared '+esc(t.decl):''}</span></p><table class="t auto" style="margin-bottom:12px"><thead><tr><th class="n">offset</th><th class="n">size</th><th>member</th><th>type</th></tr></thead><tbody>${rows}</tbody></table>`;
  }).join('');
}
const DM = [['size','size'],['frame','frame'],['loops','loops'],['spilled_vars','stack vars'],['temps','temps'],['reloads_in_loops','reloads in loops'],['spills_in_loops','stores in loops'],['calls_in_loops','calls in loops'],['sf_stalls','SF stalls'],['heavy_calls','heavy calls'],['inner_loop_cycles','Σ inner-loop cycles/iter']];
function panelDiff(){
  const d = DATA.diff;
  const ch = d.functions.filter(e => e.status !== 'same'), same = d.functions.length - ch.length;
  const item = x => `<li><span class="kd">${esc(x.kind)}</span>${x.var?' <b class="kd">'+esc(x.var)+'</b>':''} <span class="muted">at</span> <span class="kd">${esc(x.src)}</span>${x.count>1?' <span class="muted">×'+x.count+'</span>':''}</li>`;
  const body = ch.map(e => {
    const a = e.a || {}, b = e.b || {}, gi = e.gb != null ? e.gb : e.ga;
    let metrics = '';
    if (e.status === 'changed'){
      metrics = DM.filter(([k]) => a[k] !== b[k]).map(([k, l]) => {
        const worse = (b[k] ?? 0) > (a[k] ?? 0) && k !== 'loops';
        return `<span class="dmx">${l} ${a[k] ?? '–'} → <b class="${k==='loops'?'':(worse?'bad':'good')}">${b[k] ?? '–'}</b></span>`; }).join('');
    } else metrics = `<span class="muted">${e.status === 'only_a' ? 'only in A (old)' : 'only in B (new)'}</span>`;
    const add = (e.added||[]), rem = (e.removed||[]);
    return `<div class="dfn"><div class="click kd" data-go="${gi}|0|" style="font-weight:650;cursor:pointer" title="open this function">${esc(e.name)}</div>
      <div class="dms">${metrics}</div>
      ${add.length ? `<div class="dl"><span class="bad">new in B</span><ul>${add.slice(0,8).map(item).join('')}${add.length>8?`<li class="muted">${add.length-8} more</li>`:''}</ul></div>` : ''}
      ${rem.length ? `<div class="dl"><span class="good">gone in B</span><ul>${rem.slice(0,8).map(item).join('')}${rem.length>8?`<li class="muted">${rem.length-8} more</li>`:''}</ul></div>` : ''}</div>`;
  }).join('');
  return `<p class="muted">A (old) = ${esc(d.a)} &nbsp; B (new) = ${esc(d.b)}${same ? ` &nbsp; · ${same} function${same>1?'s':''} unchanged` : ''}. Red = worse in B, green = better.</p>` + (body || '<p>No differences in the analysed metrics.</p>');
}
function panelBuild(f){
  return DATA.bins.map(b => `<p><b class="kd">${esc(b.name)}</b><br><span class="muted">path</span> ${esc(b.path)}${b.debug_file?`<br><span class="muted">debug info</span> ${esc(b.debug_file)}`:''}${b.build_id?`<br><span class="muted">build-id</span> <span class="kd">${esc(b.build_id)}</span>`:''}<br><span class="muted">compiler</span> ${(b.producers||[]).map(p=>`<span class="kd">${esc(p)}</span>`).join('<br>') || 'unknown'}${b.profile?`<br><span class="muted">profile</span> ${esc(b.profile)}`:''}${b.mcpu?`<br><span class="muted">llvm-mca cpu</span> ${esc(b.mcpu)}`:''}${(b.notes||[]).map(n=>`<br><span class="muted">note</span> ${esc(n)}`).join('')}</p>`).join('');
}

async function copyLLM(){
  const md = DATA.funcs[cur].md || '';
  try { await navigator.clipboard.writeText(md); const b = $('llm'); b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy for LLM', 1500); }
  catch (e) { $('mtext').value = md; $('modal').style.display = 'flex'; $('mtext').focus(); $('mtext').select(); }
}

function slotsAt(seg){ return seg.sl || []; }
function tip(e){
  const t = $('tip'), ln = e.target.closest('.ln');
  if (!ln){ t.style.display='none'; return; }
  const f = DATA.funcs[cur], v = f.vars[+ln.dataset.v], r = +ln.dataset.r;
  const si = v.at ? v.at[r] : -1;
  let html = `<b>${esc(v.n)}</b>${v.inl?' <span class="k">inlined from '+esc(v.inl)+'</span>':''}${v.tmp?' <span class="k">compiler temporary (no source variable)</span>':''}<br>`;
  if (si < 0) html += '<span class="k">no location here (not yet assigned, dead, or optimized out)</span>';
  else {
    const s = v.segs[si], a0 = f.rows[s.r0].a, a1 = f.rows[s.r1].a;
    const sl = slotsAt(s);
    html += `${KN[s.k]}: <b>${esc(sl.length ? sl.join(' ') + (s.hl.length?' + '+s.lab:'') : s.lab)}</b>` +
      (sl.length && v.sz > 16 ? ` <span class="k">(${v.sz} bytes from there)</span>` : '') +
      (v.vec ? ` <span class="k">vector ${esc(v.vec)}</span>` : '') + '<br>';
    if (s.cr && s.cr.length) html += `<span class="k">CFA${s.cr[0][0] >= 0 ? '+' : ''}${s.cr[0][0]} (offset from the caller's stack pointer)</span><br>`;
    if (s.d !== s.lab) html += `<span class="k">DWARF: ${esc(s.d)}</span><br>`;
    if (v.ca && v.ca[r] >= 0){
      const c = v.cp[v.ca[r]];
      html += `in register <b>${esc(c.regs.join(', '))}</b>` +
        (c.from ? ` <span class="k">(${c.how==='load'?'reloaded from the stack':'stored to the stack from it'} at 0x${c.from}; the stack slot still holds it)</span>` : '') + '<br>';
    }
    html += `<span class="k">0x${a0} – 0x${a1}</span><br><span class="k">click to highlight its operands</span>`;
  }
  t.innerHTML = html; t.style.display = 'block';
  const x = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8);
  const y = e.clientY + 16 + t.offsetHeight > innerHeight ? e.clientY - t.offsetHeight - 10 : e.clientY + 16;
  t.style.left = x + 'px'; t.style.top = y + 'px';
}
init();
}
</script></body></html>
'''


def html_function(F):
    """The parts of a function model the page needs (row-indexed)."""
    keep_seg = ('r0', 'r1', 'k', 'lab', 'd', 'hl', 'sl', 'cr', 'pc')
    vars_ = []
    for v in F['vars']:
        vars_.append({'n': v['n'], 'inl': v.get('inl'), 'p': v['p'], 'line': v.get('line'), 'sz': v.get('sz'),
                      'st': v['st'], 'bd': v['bd'], 'tmp': v.get('tmp', False), 'vec': v.get('vec'), 'arr': v.get('arr'), 'idle': v.get('idle'),
                      'segs': [{k: s[k] for k in keep_seg if k in s} for s in v['segs']],
                      'cp': [{k: c[k] for k in ('r0', 'r1', 'regs', 'hl', 'from', 'how')} for c in v.get('cp', [])]})
    return {'name': F['name'], 'inlines': F.get('inlines'), 'bin': F.get('bin'), 'file': F['file'], 'line': F['line'], 'addr': F['addr'],
            'size': F['size'], 'rows': F['rows'], 'vars': vars_,
            'ev': [{'r': e['r'], 'v': e['v'], 'k': e['k']} for e in F['ev']],
            'hz': [{'r': h['r'], 'kind': h['kind'], 'sev': h['sev'], 'msg': h['msg']} for h in F['hz']],
            'loops': F['loops'], 'frame': F['frame'], 'heat': F.get('heat'), 'types': F.get('types', []),
            'findings': [{k: f.get(k) for k in ('kind', 'sev', 'msg', 'src', 'addr', 'row', 'var', 'heat_pct',
                                               'user_src', 'user_text', 'inlined_via')}
                         for f in F['findings']],
            'md': F.get('md', '')}


def write_html(binaries, out_path, title, diff=None, pins=None):
    funcs, types, bins = [], {}, []
    offsets = []
    for B, fl in binaries:
        offsets.append(len(funcs))
        funcs += [html_function(F) for F in fl]
        types.update(getattr(B, 'types', {}))
        bins.append({'name': os.path.basename(B.path), 'path': B.path, 'debug_file': B.debug_file,
                     'build_id': B.build_id, 'producers': sorted({F['producer'] for F in fl if F.get('producer')}),
                     'profile': (f'{B.heat.source}: {B.heat.total_bin} of {B.heat.total_all} {B.heat.unit} in this binary'
                                 if B.heat else None),
                     'mcpu': B.mca.cpu_name if B.mca else None, 'notes': B.notes})
    if diff is not None:
        diff = json.loads(json.dumps(diff))
        for e in diff['functions']:
            e['ga'] = offsets[0] + e['a_index'] if e.get('a_index') is not None else None
            e['gb'] = offsets[1] + e['b_index'] if e.get('b_index') is not None and len(offsets) > 1 else None
    data = json.dumps({'funcs': funcs, 'types': types, 'bins': bins, 'diff': diff, 'multi': len(binaries) > 1,
                       'pins': list(pins or [])},
                      separators=(',', ':')).replace('</', '<\\/')
    html = HTML_TEMPLATE.replace('__TITLE__', title.replace('<', '&lt;')).replace('__DATA__', data)
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(html)


def _dest_src(machine, mnemonic, op_str):
    """Split operands into (destination text, source text) for store/load detection."""
    if machine in ('EM_X86_64', 'EM_386'):        # Intel syntax: dest first
        parts = op_str.split(', ', 1)
        return parts[0], parts[1] if len(parts) > 1 else ''
    if mnemonic.startswith('st'):                   # AArch64/ARM/RISC-V stores: reg, [mem]
        return op_str, ''
    return '', op_str


def function_md_for_copy(F, B, args):
    """Self-contained Markdown about one function, for pasting into an LLM chat."""
    out = [f'# regspill: `{compact_sig(F["name"])}`', '', f'full name: `{F["name"]}`']
    out.append(f'binary `{os.path.basename(B.path)}` ({B.machine.replace("EM_", "")})' +
               (f', compiler `{F["producer"]}`' if F.get('producer') else ''))
    if B.heat:
        out.append(f'profile: {B.heat.source}')
    out += ['', MD_LEGEND, '', render_function_md(F, B, args)]
    issues = group_findings(F['findings'])[:12]
    if issues:
        out += ['#### Issues', '']
        for i, g in enumerate(issues, 1):
            out.append(render_issue_md(F, g, i, 2, with_fn=False))
    out.append('')
    out.append('Full disassembly with locations:')
    out.append('```asm')
    evs = defaultdict(list)
    for e in F['ev']:
        evs[e['r']].append(('↓ ' if e['k'] == 'store' else '↑ ') + F['vars'][e['v']]['n'])
    lines = 0
    for i, r in enumerate(F['rows']):
        if r['t'] == 's':
            out.append(f'; {r["f"]}:{r["l"]}  {r["x"].strip()}')
        elif r['t'] == 'g':
            out.append(f'; ---- {r["x"]}')
        else:
            note = []
            if r.get('cn'):
                note.append(f'<{r["cn"]}>')
            if evs.get(i):
                note.append(', '.join(evs[i]))
            if r.get('lh') is not None:
                note.append(f'loop L{r["lh"]} header')
            if r.get('h') and F.get('heat'):
                note.append(f'{r["h"]} {F["heat"]["unit"]}')
            out.append(f'  {r["a"]:>8}  {r["m"]:<8} {r["o"]}' + (('   ; ' + '; '.join(note)) if note else ''))
            lines += 1
            if lines >= args.md_asm_limit:
                out.append(f'; ... truncated at {args.md_asm_limit} instructions (--md-asm-limit)')
                break
    out.append('```')
    return '\n'.join(out)


EPILOG = """examples:
  regspill.py app -f hotPath --html view.html --open      visual view of one function
  regspill.py app --perf perf.data --html view.html       with profile heat (perf record -e cycles ./app)
  regspill.py app --callgrind callgrind.out.123 ...       heat from valgrind --tool=callgrind --dump-instr=yes --demangle=no
  regspill.py app --md - -f hotPath                       Markdown report for an LLM, on stdout
  regspill.py app --json report.json                      everything, machine-readable (schema regspill/3, see docs/json-schema.md)
  regspill.py app --check [--rules rules.txt]             CI gate: exit 1 if a rule is broken (see --rules-help)
  regspill.py old_build new_build --diff [--html d.html]  what changed between two builds
  regspill.py app --struct Order                          include a struct's layout

for LLMs and agents: prefer --md (ranked findings with source lines and asm context, compact) or
--json (full model). Both are plain text without colours; --max-findings, --context, --max-functions
and --md-asm-limit bound the size. Exit codes: 0 ok, 1 check failed, 2 no usable debug info / bad input."""


def debug_level_flag(producer):
    """The option that left this compilation with line-tables-only debug info (level 1), or None. The last
    -g option on the command line decides the level: `-g -ggdb1` is level 1, `-ggdb1 -g` is level 2."""
    level, flag = None, None
    for t in producer.split():
        m = re.fullmatch(r'-g(?:gdb|dwarf|vms|xcoff\+?|stabs\+?)?([0-3])?', t)
        if m:
            level, flag = (int(m.group(1)) if m.group(1) else 2), t
        elif re.fullmatch(r'-gdwarf-[2-5]', t) and level is None:
            level, flag = 2, t
        elif t in ('-gline-tables-only', '-gmlt', '-gline-directives-only'):
            level, flag = 1, t
    return flag if level == 1 else None


def full_debug_flag(flag):
    """The level-2 spelling of a level-1 debug option: -ggdb1 -> -ggdb, -g1 -> -g."""
    m = re.fullmatch(r'(-g(?:gdb|dwarf|vms|xcoff\+?|stabs\+?)?)1', flag)
    return m.group(1) if m else '-g'


_SAFE_FLAG = re.compile(r'^-(?:O\S*|g\S*|std=\S+|march=\S+|mtune=\S+|m(?:no-)?[a-z0-9.-]+|f(?:no-)?[a-z0-9-]+'
                        r'(?:=[A-Za-z0-9_.-]+)?)$')


def _safe_producer(p):
    """Compiler name/version and code-generation flags only: no paths, -D/-I, or path-like values."""
    toks = p.split()
    head = []
    for t in toks:
        if t.startswith('-'):
            break
        head.append(t)
    flags = [t for t in toks if _SAFE_FLAG.match(t) and '/' not in t and 'prefix-map' not in t and
             not t.startswith(('-fprofile', '-fdebug', '-fmacro', '-ffile', '-frandom-seed', '-fplugin'))]
    return ' '.join(head[:4] + flags)


def doctor(path, args):
    """Diagnostic report safe to share: no symbol names, paths or source. -> text."""
    import platform
    import time
    import traceback
    out = []
    w = out.append
    w('regspill doctor report (contains no function/variable names, paths or source code)')
    try:
        import capstone
        cs_v = capstone.__version__
    except Exception:
        cs_v = '?'
    try:
        import elftools
        pe_v = elftools.__version__
    except Exception:
        pe_v = '?'
    w(f'- tool: schema {SCHEMA}, python {platform.python_version()}, pyelftools {pe_v}, capstone {cs_v}, '
      f'llvm-mca {"yes" if shutil.which(getattr(args, "mca_bin", None) or "llvm-mca") else "no"}, '
      f'compilers for CPU features: {", ".join(c for c in ("clang", "gcc") if shutil.which(c)) or "none"}')

    def where(e):
        tb = traceback.extract_tb(e.__traceback__)
        own = [f for f in tb if os.path.basename(f.filename).startswith('regspill')]
        f = (own or tb)[-1] if tb else None
        return f'{type(e).__name__} at {os.path.basename(f.filename)}:{f.lineno} ({f.name})' if f else type(e).__name__
    try:
        B = Binary(path, args)
    except NoDebugInfo as e:
        w('- debug info: NOT FOUND' + (' (' + '; '.join(l.strip() for l in str(e).splitlines()
                                                          if '/' not in l)[:300] + ')' if str(e) else ''))
        return '\n'.join(out)
    except Exception as e:
        w(f'- could not open the binary: {where(e)}')
        return '\n'.join(out)
    elf = B.elf
    etype = elf['e_type']
    kind = {'ET_EXEC': 'executable', 'ET_DYN': 'PIE or shared library', 'ET_REL': 'object file'}.get(etype, etype)
    text = elf.get_section_by_name('.text')
    w(f'- binary: ELF{elf.elfclass} {B.machine.replace("EM_", "")}, {kind}, .text {text["sh_size"] // 1024 if text else "?"} KB, '
      f'build-id {"yes" if B.build_id else "no"}, .gnu_debuglink {"yes" if elf.get_section_by_name(".gnu_debuglink") else "no"}, '
      f'.debug_info in binary {"yes" if elf.get_section_by_name(".debug_info") else "no"}')
    w(f'- debug info: {"separate file" if B.debug_file else "in the binary"}; compressed sections: ' +
      (', '.join(sorted({("zlib/zstd (SHF_COMPRESSED)" if sec["sh_flags"] & 0x800 else ".zdebug")
                         for sec in B.dwarf_elf.iter_sections() if sec.name.startswith(('.debug', '.zdebug'))
                         and (sec['sh_flags'] & 0x800 or sec.name.startswith('.zdebug'))})) or 'none'))
    st = B.debug_stats(budget_s=float(getattr(args, 'doctor_budget', 30) or 30))
    w(f'- DWARF units: {st["units"]}, versions {dict(st["versions"])}, unit types {dict(st["unit_types"])}' +
      (f', {st["bad_units"]} unreadable' if st['bad_units'] else '') +
      (f' (last error {st["last_error"]})' if st.get('last_error') else ''))
    sp = B.dw.split
    if sp.loaded or sp.missing:
        w(f'- split DWARF: {sp.loaded} units loaded from {"a .dwp" if any(x.endswith(".dwp") for x in sp.sources) else ".dwo files"}, '
          f'{len(sp.missing)} missing' + (f', {len(sp.errors)} unreadable' if sp.errors else ''))
    prods = defaultdict(int)
    for p, n in st['producers'].items():
        prods[_safe_producer(p)] += n
    for p, n in sorted(prods.items(), key=lambda t: -t[1])[:6]:
        w(f'- producer ({n} unit{"s" if n != 1 else ""}): {p}')
    pct = lambda a, b: f'{100.0 * a / b:.0f}%' if b else '-'
    w(f'- coverage ({"partial: " if st.get("partial") else ""}{st["scanned_units"]} units scanned in {st["seconds"]} s): '
      f'{st["functions_with_code"]} functions with code, {st["inlined_calls"]} inlined calls, {st["variables"]} '
      f'variables/parameters in code, {pct(st["with_location"], st["variables"])} with a location, '
      f'{pct(st["with_const"], st["variables"])} constants; location forms {dict(st["loc_forms"])}')
    funcs = B.functions(args.all)
    nrun = sum(1 for f in funcs if '[run by ' in f[0])
    w(f'- functions regspill lists: {len(funcs)}' + ('' if args.all else ' (system-header functions hidden)') +
      (f', {nrun} of them library code running your inlined code (thread/function/algorithm bodies)' if nrun else '') +
      f', with --all: {len(B.functions(True))}')
    big = sorted(funcs, key=lambda f: -sum(hi - lo for lo, hi in f[3]))[:int(getattr(args, 'doctor_sample', 6) or 6)]
    sample = []
    for i, f in enumerate(big, 1):
        size = sum(hi - lo for lo, hi in f[3])
        t0 = time.time()
        try:
            res = B.analyze(args, only={f[0]})
            F = next((x for x in res if x['addr'] == f'{f[3][0][0]:x}'), res[0] if res else None)
            if F is None:
                w(f'  - f{i}: {size} bytes: not analysed')
                continue
            sample.append(F)
            src = [v for v in F['vars'] if not v.get('tmp')]
            loc = [v for v in src if v['segs']]
            vec = [v for v in src if v.get('vec')]
            kinds = defaultdict(int)
            for x in F['findings']:
                kinds[x['kind']] += 1
            stk = sum(1 for v in src if v['st'] in ('SPILL', 'STACK'))
            w(f'  - f{i}: {size} bytes, {len(F["loops"])} loop{"s" if len(F["loops"]) != 1 else ""}, ISA {"/".join(F.get("isa", [])) or "base"}, '
              f'{len(src)} source vars ({len(loc)} located, {stk} on stack, {len(vec)} vectors), '
              f'{sum(1 for v in F["vars"] if v.get("tmp"))} temporaries, {len(F["ev"])} stack events, '
              f'findings {dict(sorted(kinds.items(), key=lambda t: -t[1])[:8])} [{time.time() - t0:.1f} s]')
        except Exception as e:
            w(f'  - f{i}: {size} bytes: analysis FAILED: {where(e)}')
    warns = B.debug_info_warnings(sample if sample else None)
    for x in warns:
        if 'WARNING: split' in x:        # do not print .dwo names: they can name the project
            x = x.split(' (e.g.')[0] + '. Pass --dwo-dir DIR or --dwp FILE.'
        w(f'- {x}')
    if not warns:
        w('- no debug-info problems detected')
    B.close()
    return '\n'.join(out)


def build_parser():
    ap = argparse.ArgumentParser(
        prog='regspill.py', formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG,
        description='Where C/C++ variables live (registers, stack, nowhere), plus loops, heat, latency hazards '
                    'and llvm-mca estimates, from an ELF binary and its DWARF debug info.')
    ap.add_argument('binary', nargs='+', help='ELF executable, shared library or object file built with -g '
                                              '(debug info may be in a separate file)')
    g = ap.add_argument_group('what to analyse')
    g.add_argument('-f', '--func', action='append', help='only functions whose demangled name contains this; repeatable')
    g.add_argument('--var', action='append', help='only variables with this exact name; repeatable')
    g.add_argument('--struct', action='append', help='also show the layout of this struct/class; repeatable')
    g.add_argument('--all', action='store_true', help='include system-header functions, inlined std:: locals and std types')
    g.add_argument('--no-inlined', action='store_true', help='hide variables of inlined callees')
    g = ap.add_argument_group('debug info')
    g.add_argument('--debug-file', metavar='FILE', help='separate debug file (default: build-id / .gnu_debuglink lookup)')
    g.add_argument('--debug-dir', metavar='DIR', action='append', help='extra debug-file directory (like GDB); repeatable')
    g.add_argument('--substitute-path', metavar='OLD=NEW', action='append',
                   help='read sources recorded under OLD from NEW (like GDB); repeatable')
    g.add_argument('--source-dir', metavar='DIR', action='append',
                   help='extra directory to find source files in by name; repeatable')
    g = ap.add_argument_group('output (default: text on stdout)')
    g.add_argument('--dwo-dir', action='append', metavar='DIR',
                   help='split DWARF (-gsplit-dwarf): also look for .dwo files here (repeatable); by default the '
                        'compile directory recorded in the binary and the binary\'s own directory are searched')
    g.add_argument('--dwp', metavar='FILE',
                   help='split DWARF package (.dwp); by default BINARY.dwp next to the binary or its .debug file')
    g.add_argument('--doctor', action='store_true',
                   help='print a diagnostic report about the binary and its debug info that is safe to share '
                        '(no function/variable names, paths or source): use it when results look wrong')
    g.add_argument('--list', action='store_true',
                   help='just list functions (name, address, size, profile share), hottest first with a profile')
    g.add_argument('--html', metavar='OUT.html', help='interactive page')
    g.add_argument('--open', action='store_true', help='open the --html page in a browser')
    g.add_argument('--md', '--llm', dest='md', metavar='OUT.md', help='Markdown report for LLMs ("-" = stdout)')
    g.add_argument('--json', metavar='OUT.json', help='full structured model ("-" = stdout)')
    g.add_argument('-v', '--verbose', action='store_true', help='text: every location range; md: bottleneck details')
    g.add_argument('--spills', action='store_true', help='text: only variables that use the stack')
    g.add_argument('--asm', action='store_true', help='text: annotated disassembly')
    g.add_argument('--max-findings', type=int, default=25, help='md: findings in the ranked list (default 25)')
    g.add_argument('--max-functions', type=int, default=12, help='md: functions described in detail (default 12)')
    g.add_argument('--context', type=int, default=3, help='md: asm lines around each finding (default 3)')
    g.add_argument('--md-asm-limit', type=int, default=400, help='Copy-for-LLM: max instructions of full listing')
    g.add_argument('--max-findings-per-func', type=int, default=8, help='text: findings per function (default 8)')
    g = ap.add_argument_group('profile heat')
    g.add_argument('--perf', metavar='perf.data', help='perf recording (runs perf script)')
    g.add_argument('--perf-script', metavar='FILE', help='text from: perf script --no-demangle -F ip,sym,symoff,dso')
    g.add_argument('--callgrind', metavar='FILE', help='callgrind.out from --dump-instr=yes --demangle=no')
    g.add_argument('--perf-bin', metavar='PATH', help='perf executable')
    g.add_argument('--profile-name', metavar='NAME', help='binary name in the profile, if it was profiled under another name')
    g = ap.add_argument_group('loop cycle estimates (llvm-mca)')
    g.add_argument('--mcpu', help='CPU model for llvm-mca, e.g. skylake, icelake-server, sapphirerapids, znver4 '
                                  '(default: native = this machine)')
    g.add_argument('--no-mca', action='store_true', help='skip llvm-mca')
    g.add_argument('--mca-bin', metavar='PATH', help='llvm-mca executable')
    g.add_argument('--mca-all-loops', action='store_true', help='estimate outer loops too (default: innermost only)')
    g.add_argument('--mca-budget', type=int, default=300, help='max llvm-mca runs (default 300)')
    g = ap.add_argument_group('CI and comparison')
    g.add_argument('--check', action='store_true', help='enforce // regspill: rules from the source; exit 1 on failure')
    g.add_argument('--rules', metavar='FILE', help='rules file (pattern: rules); implies --check')
    g.add_argument('--rules-help', action='store_true', help='list the rules')
    g.add_argument('--baseline', metavar='FILE', help='known violations (from --write-baseline): only new ones fail')
    g.add_argument('--write-baseline', metavar='FILE', help='record the current violations as the baseline')
    g.add_argument('--diff', action='store_true', help='compare two binaries (old new)')
    return ap


def default_args(**overrides):
    """Options as the CLI would set them, for library use (e.g. the MCP server)."""
    args = build_parser().parse_args(['_'])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def main():
    if hasattr(signal, 'SIGPIPE'):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = build_parser()
    if '--rules-help' in sys.argv:
        print(RULES_HELP)
        return 0
    args = ap.parse_args()
    if args.diff and len(args.binary) != 2:
        ap.error('--diff needs exactly two binaries: old new')

    binaries = []
    for path in args.binary:
        if not os.path.isfile(path):
            print(f'{path}: no such file', file=sys.stderr)
            return 2
        if getattr(args, 'doctor', False):
            print(doctor(path, args))
            continue
        try:
            B = Binary(path, args)
        except NoDebugInfo as e:
            if str(e):
                print('\n'.join('  ' + l for l in str(e).splitlines()), file=sys.stderr)
            print(f'{path}: no DWARF debug info found. Build with -g, keep it in the binary, or point to the '
                  f'separate file with --debug-file / --debug-dir.', file=sys.stderr)
            return 2
        if B.debug_file:
            print(f'{os.path.basename(path)}: using debug info from {B.debug_file}', file=sys.stderr)
        if args.list:
            rows = [(f, B.heat_of(f[3]) if B.heat else 0) for f in B.functions(args.all)
                    if not args.func or any(x in f[0] for x in args.func)]
            if B.heat:
                rows.sort(key=lambda t: -t[1])
            if len(args.binary) > 1:
                print(f'# {path}')
            for f, h in rows:
                pct = f'{100.0 * h / B.heat.total_bin:6.2f}%  ' if B.heat and B.heat.total_bin else ''
                print(f'{pct}0x{f[3][0][0]:<8x} {sum(hi - lo for lo, hi in f[3]):>6}  {f[0]}')
            B.close()
            continue
        funcs = B.analyze(args)
        for w in B.debug_info_warnings(funcs):
            B.notes.insert(0, w)
            print(f'{os.path.basename(path)}: {w}', file=sys.stderr)
        if args.html:
            for F in funcs:
                F['md'] = function_md_for_copy(F, B, args)
        binaries.append((B, funcs))
    if args.list or getattr(args, 'doctor', False):
        return 0
    try:
        if not any(funcs for _, funcs in binaries):
            print('No matching functions with code found.' +
                  ('' if args.all else ' (Functions from system headers are hidden; try --all.)'), file=sys.stderr)
            return 2
        diff = diff_builds(binaries[0][0], binaries[0][1], binaries[1][0], binaries[1][1]) if args.diff else None
        checks = None
        new_checks, fixed = None, []
        if args.check or args.rules or args.baseline or args.write_baseline:
            checks = run_checks(binaries, load_rule_file(args.rules) if args.rules else [])
            if args.write_baseline:
                write_baseline(checks, args.write_baseline)
                print(f'wrote baseline {args.write_baseline} ({len(checks)} violation(s))', file=sys.stderr)
            if args.baseline:
                new_checks, fixed = apply_baseline(checks, args.baseline)
        wrote = False
        if args.html:
            names = ', '.join(os.path.basename(b) for b in args.binary)
            write_html(binaries, args.html, f'regspill · {names}', diff, pins=args.var)
            print(f'wrote {args.html}', file=sys.stderr)
            wrote = True
            if args.open:
                webbrowser.open('file://' + os.path.abspath(args.html))
        for opt, render in (('json', lambda: render_json(binaries, diff, checks)),
                            ('md', lambda: render_markdown(binaries, args, diff, checks))):
            dest = getattr(args, opt)
            if dest:
                text = render()
                if dest == '-':
                    print(text)
                else:
                    with open(dest, 'w', encoding='utf-8') as fh:
                        fh.write(text)
                    print(f'wrote {dest}', file=sys.stderr)
                wrote = True
        if not wrote and (checks is None or args.verbose or args.asm or args.spills or diff is not None):
            for B, funcs in binaries:
                if len(binaries) > 1:
                    print(color(f'==== {B.path}', 'bold'))
                print(render_text(B, funcs, args))
            if diff is not None:
                print(render_diff_text(diff))
        if checks is not None:
            stream = sys.stderr if (args.json == '-' or args.md == '-') else sys.stdout
            failing = checks if new_checks is None else new_checks
            if new_checks is not None:
                print(color(f'regspill check: {len(checks)} violation(s), {len(checks) - len(new_checks)} in the '
                            f'baseline, {len(new_checks)} new' + (f', {sum(f["count"] for f in fixed)} fixed since the '
                                                                  f'baseline' if fixed else ''),
                            'SPILL' if new_checks else 'REG'), file=stream)
            elif checks:
                print(color(f'regspill check: {len(checks)} violation(s)', 'SPILL'), file=stream)
            else:
                print(color('regspill check: all rules passed', 'REG'), file=stream)
            for c in failing:
                print(f'  {"NEW " if new_checks is not None else ""}{c["binary"]}: {c["function"]}: {c["rule"]} at '
                      f'0x{c["addr"]} ({c["src"] or "?"}): {c["msg"]}', file=stream)
            if args.write_baseline and not args.baseline:
                return 0
            return 1 if failing else 0
        return 0
    finally:
        for B, _ in binaries:
            B.close()


if __name__ == '__main__':
    sys.exit(main())
