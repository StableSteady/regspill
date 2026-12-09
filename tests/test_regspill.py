"""End-to-end tests: compile the examples with GCC, run regspill, check facts verified against the asm.

    python3 -m pytest -q tests/
Needs g++ and objcopy; llvm-mca tests are skipped when it is missing.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, 'regspill.py')
MCP = os.path.join(ROOT, 'regspill_mcp.py')
EX = os.path.join(ROOT, 'examples')

pytestmark = pytest.mark.skipif(not shutil.which('g++') or not shutil.which('objcopy'), reason='needs g++ and objcopy')


def run(*args, ok=(0,)):
    r = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, timeout=600)
    assert r.returncode in ok, r.stderr[-2000:]
    return r


def model(binary, *extra):
    r = run(binary, '--json', '-', *extra)
    return json.loads(r.stdout)


def fn(doc, name, bi=0):
    hits = [F for F in doc['binaries'][bi]['functions'] if F['name'].startswith(name)]
    assert hits, f'{name} not in {[F["name"] for F in doc["binaries"][bi]["functions"]]}'
    return hits[0]


def var(F, name):
    return next(v for v in F['variables'] if v['name'] == name)


@pytest.fixture(scope='session')
def builds(tmp_path_factory):
    d = tmp_path_factory.mktemp('build')
    out = {}

    def cc(src, name, *flags):
        p = str(d / name)
        subprocess.run(['g++', '-g', *flags, os.path.join(EX, src), '-o', p], check=True)
        return p
    out['O2'] = cc('sample.cpp', 'sample_O2', '-O2')
    out['O0'] = cc('sample.cpp', 'sample_O0', '-O0')
    full = cc('workload.cpp', 'workload_full', '-O3', '-std=c++17')
    out['wl'] = str(d / 'workload')
    subprocess.run(['objcopy', '--only-keep-debug', full, out['wl'] + '.debug'], check=True)
    subprocess.run(['objcopy', '--strip-debug', f'--add-gnu-debuglink={out["wl"]}.debug', full, out['wl']], check=True)
    out['align'] = cc('align.cpp', 'align', '-O2', '-mavx2')
    out['simd'] = cc('simd.cpp', 'simd', '-O3', '-march=x86-64-v3')
    out['simd_nvz'] = cc('simd.cpp', 'simd_nvz', '-O3', '-march=x86-64-v3', '-mno-vzeroupper')
    out['simd_novec'] = cc('simd.cpp', 'simd_novec', '-O3', '-march=x86-64-v3', '-fno-tree-vectorize')
    out['heavy'] = cc('simd_heavy.cpp', 'simd_heavy', '-O3', '-march=x86-64-v3', '-maes', '-mpclmul', '-mvaes',
                      '-mvpclmulqdq', '-mmovdiri', '-mmovdir64b', '-std=c++17', '-fopenmp-simd')
    out['dir'] = str(d)
    return out


def test_schema_and_addresses(builds):
    doc = model(builds['O2'], '--no-mca')
    assert doc['schema'] == 'regspill/3'
    F = fn(doc, 'reload_loop')
    assert F['address'].startswith('0x')
    assert all(a.startswith('0x') for i in F['issues'] for a in i['addrs'])
    assert all(L['header'].startswith('0x') for L in F['loops'])


def test_register_and_stack_homes(builds):
    doc = model(builds['O2'], '--no-mca')
    assert var(fn(doc, 'addr_taken'), 'x')['status'] == 'STACK'          # address taken
    sum_ = fn(doc, 'sum')
    assert var(sum_, 'n')['status'] == 'REG'
    pressure = fn(doc, 'pressure')
    assert any(v['status'] == 'SPILL' for v in pressure['variables']), 'register pressure should spill something'


def test_reload_into_register_is_found(builds):
    # GCC keeps naming n's stack slot while the loop uses a reloaded copy in esi
    F = fn(model(builds['O2'], '--no-mca'), 'reload_loop')
    n = var(F, 'n')
    assert n['status'] == 'SPILL'
    assert any(c['how'] == 'load' and c['registers'] == ['esi'] for c in n['register_copies'])
    assert len(F['loops']) >= 1


def test_O0_everything_on_stack_and_moves_followed(builds):
    F = fn(model(builds['O0'], '--no-mca'), 'pressure')
    assert all(v['status'] == 'STACK' for v in F['variables'] if v['kind'] != 'temporary')
    a = var(F, 'a')
    assert any(len(c['registers']) == 2 for c in a['register_copies']), 'reload then mov should give two registers'


def test_split_debug_temporaries_and_frame(builds):
    doc = model(builds['wl'], '--no-mca')
    assert doc['binaries'][0]['debug_file'].endswith('workload.debug')
    lz = fn(doc, 'lz_compress')
    assert lz['frame']['bytes'] > 65536 and lz['frame']['pages'] >= 17
    kinds = {k for i in lz['issues'] for k in i['kinds']}
    assert 'reload-in-loop' in kinds
    assert any(v['kind'] == 'temporary' for v in lz['variables']), 'the memcpy call spills compiler temporaries'
    assert any('lit' in i['vars'] for i in lz['issues'])


def test_inline_attribution_to_user_code(builds):
    dj = fn(model(builds['wl'], '--no-mca'), 'dijkstra')
    # the pair built by pq.push({nd, e.to}) is written in two pieces and read back as 16 bytes
    stalls = [i for i in dj['issues'] if 'sf-stall' in i['kinds']]
    assert stalls
    assert any('pq.push' in (i.get('user_text') or '') for i in stalls)
    assert any(i.get('inlined_via') for i in stalls)


def test_realigned_stack(builds):
    F = fn(model(builds['align'], '--no-mca'), 'aligned_work')
    buf = var(F, 'buf')
    assert buf['status'] == 'STACK'
    assert buf['locations'][0]['where'].startswith('[rsp')
    assert F['frame']['realign'] == 32
    ev = {(e['variable'], e['kind']) for e in F['events']}
    assert ('buf', 'store') in ev


def test_markdown_for_llms(builds):
    md = run(builds['wl'], '--no-mca', '--md', '-').stdout
    assert '## Top issues' in md and 'things to try:' in md and '```asm' in md
    assert 'your code:' in md


def test_check_baseline_and_exit_codes(builds, tmp_path):
    rules = os.path.join(EX, 'rules.txt')
    r = run(builds['wl'], '--no-mca', '--check', '--rules', rules, ok=(1,))
    assert 'violation' in r.stdout
    base = str(tmp_path / 'base.json')
    run(builds['wl'], '--no-mca', '--rules', rules, '--write-baseline', base)
    r = run(builds['wl'], '--no-mca', '--rules', rules, '--baseline', base)
    assert '0 new' in r.stdout


def test_diff(builds):
    r = run(builds['O0'], builds['O2'], '--diff', '--no-mca')
    assert 'Diff:' in r.stdout


@pytest.mark.skipif(not shutil.which('llvm-mca'), reason='needs llvm-mca')
def test_llvm_mca_estimates(builds):
    F = fn(model(builds['wl'], '--mcpu', 'skylake'), 'sha::transform')
    est = [L['mca']['cycles_per_iter'] for L in F['loops'] if L.get('mca')]
    assert est and all(0 < c < 100 for c in est)


def test_jcc_depends_on_cpu(builds):
    md_icl = run(builds['wl'], '--mcpu', 'icelake-server', '--no-mca', '--json', '-').stdout
    assert '"jcc-erratum"' not in md_icl
    md_skl = run(builds['wl'], '--mcpu', 'skylake', '--no-mca', '--json', '-').stdout
    assert '"jcc-erratum"' in md_skl


def test_html(builds, tmp_path):
    out = str(tmp_path / 'v.html')
    run(builds['wl'], '--no-mca', '--html', out)
    html = open(out, encoding='utf-8').read()
    assert 'const DATA = ' in html and 'Copy for LLM' in html
    for ui in ('id="fq"', 'function panelVars', 'data-chip="${g}:${id}"', 'data-add=', 'data-rm=', "['simd', 'SIMD'"):
        assert ui in html
    assert '"pins":[]' in html                     # the timeline starts empty
    run(builds['wl'], '--no-mca', '--var', 'n', '--html', out)
    assert '"pins":["n"]' in open(out, encoding='utf-8').read()


SIMD_ARRAYS = r'''
#include <immintrin.h>
#include <array>
__attribute__((noinline)) void acc4(const __m256i* p, int n, __m256i* out) {
    __m256i acc[4] = {};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 4; ++j)
            acc[j] = _mm256_add_epi64(acc[j], _mm256_xor_si256(p[i * 4 + j], acc[(j + 1) & 3]));
    for (int j = 0; j < 4; ++j) out[j] = acc[j];
}
__attribute__((noinline)) void acc20(const __m256i* p, int n, __m256i* out) {
    std::array<__m256i, 20> a{};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 20; ++j)
            a[j] = _mm256_add_epi64(_mm256_mul_epu32(a[j], p[i]), a[(j + 7) % 20]);
    for (int j = 0; j < 20; ++j) out[j] = a[j];
}
__attribute__((noinline)) float mixed(const float* x, int n) {
    __m128 s[2] = {_mm_setzero_ps(), _mm_setzero_ps()};
    long cnt = 0;
    for (int i = 0; i + 8 <= n; i += 8) {
        __m128 a = _mm_loadu_ps(x + i), b = _mm_loadu_ps(x + i + 4);
        s[0] = _mm_add_ps(s[0], a); s[1] = _mm_add_ps(s[1], b);
        cnt += _mm_movemask_ps(_mm_cmpgt_ps(a, b));
    }
    __m128 t = _mm_add_ps(s[0], s[1]);
    return _mm_cvtss_f32(t) + (float)cnt;
}
int main() { alignas(32) __m256i buf[80] = {}, out[20]; float f[64] = {};
             acc4(buf, 4, out); acc20(buf, 4, out); return (int)mixed(f, 64); }
'''


def test_simd_arrays(tmp_path):
    src = tmp_path / 'sa.cpp'
    src.write_text(SIMD_ARRAYS)
    exe = str(tmp_path / 'sa')
    subprocess.run(['g++', '-std=c++20', '-O3', '-march=x86-64-v3', '-ggdb', '-Wno-ignored-attributes', str(src), '-o', exe],
                   check=True)
    doc = model(exe, '--no-mca')
    fn = {f['name'].split('(')[0]: {v['name']: v for v in f['variables']} for f in doc['binaries'][0]['functions']}
    s = fn['mixed']['s']
    assert s['array'] == {'count': 2, 'element_bytes': 16, 'element_type': '__m128'}
    regs = [[p['where'] for p in loc['pieces']] for loc in s['locations'] if loc.get('pieces') and loc['kind'] == 'reg']
    assert any(len(r) == 2 and all(re.fullmatch(r'xmm\d+', x) for x in r) for r in regs), regs
    acc = fn['acc4']['acc']
    assert acc['array']['count'] == 4 and acc['array']['element_type'] == '__m256i'
    # GCC's location says "stack" for the whole function, but the loop keeps acc in ymm registers
    assert acc['status'] == 'STACK' and acc.get('stack_slot_untouched_in_loops')
    a = fn['acc20']['a']                         # 20 vectors > 16 ymm registers: really in memory in the loop
    assert a['array'] == {'count': 20, 'element_bytes': 32, 'element_type': '__m256i'}
    assert not a.get('stack_slot_untouched_in_loops')
    txt = run(exe, '--no-mca', '-f', 'acc4').stdout
    assert '[4 x __m256i]' in txt and 'stack slot untouched in loop L0' in txt


THREAD_LAMBDA = r'''
#include <thread>
#include <atomic>
extern int ext(int);
std::atomic<long> sink;
static inline long mix(long acc, int k) { long t = acc ^ k; for (int r = 0; r < k; ++r) t += ext(r); return t; }
__attribute__((noinline)) long hotPath(const long* p, int n) { long acc = 0; for (int i = 0; i < n; ++i) acc = mix(acc + p[i], ext(i)); return acc; }
int main(int argc, char**) {
    long buf[64] = {1, 2, 3};
    std::thread th([&] {
        long total = 0;
        for (int rep = 0; rep < argc * 1000; ++rep) total += hotPath(buf, 64) * ext(rep);
        sink = total;
    });
    th.join();
    return (int)sink.load();
}
'''


@pytest.mark.parametrize('lto', [False, True])
def test_thread_lambda_is_listed(tmp_path, lto):
    (tmp_path / 'a.cpp').write_text(THREAD_LAMBDA)
    (tmp_path / 'b.cpp').write_text('int ext(int x) { return x * 7 + 1; }\n')
    exe = str(tmp_path / 'tl')
    subprocess.run(['g++', '-std=c++20', '-O3', '-ggdb', '-pthread', *(['-flto'] if lto else []),
                    str(tmp_path / 'a.cpp'), str(tmp_path / 'b.cpp'), '-o', exe], check=True)
    listing = run(exe, '--list').stdout
    assert re.search(r'lambda in main\S* at a\.cpp:10 \[run by std::thread::_State_impl::_M_run\(\)\]', listing), listing
    doc = model(exe, '--no-mca', '-f', 'lambda')
    F = doc['binaries'][0]['functions'][0]
    assert F['line'] == 10 and F['file'].endswith('a.cpp')
    names = {v['name'] for v in F['variables']}
    assert {'total', 'rep'} <= names and '__fn' not in names        # library internals stay hidden
    txt = run(exe, '--no-mca', '-f', 'mix').stdout                   # -f also finds inlined copies
    assert 'contains an inlined copy of mix (matched -f)' in txt


def _rpc(proc, mid, method, params=None):
    proc.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'method': method, 'params': params or {}}) + '\n')
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_mcp_server(builds):
    p = subprocess.Popen([sys.executable, MCP], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    try:
        init = _rpc(p, 1, 'initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                         'clientInfo': {'name': 't', 'version': '0'}})
        assert init['result']['serverInfo']['name'] == 'regspill'
        p.stdin.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) + '\n')
        tools = _rpc(p, 2, 'tools/list')['result']['tools']
        assert {'open_binary', 'function_report', 'issues', 'asm', 'variable', 'where_is'} <= {t['name'] for t in tools}

        def call(mid, tool, **a):
            r = _rpc(p, mid, 'tools/call', {'name': tool, 'arguments': a})['result']
            return r['isError'], r['content'][0]['text']
        err, txt = call(3, 'open_binary', binary=builds['wl'], mca=False)
        assert not err and 'workload.debug' in txt
        err, txt = call(4, 'function_report', binary=builds['wl'], function='lz_compress')
        assert not err and 'lit' in txt and 'Issues' in txt
        err, txt = call(5, 'variable', binary=builds['wl'], function='hash64', name='len')
        assert not err and 'reload' in txt
        err, txt = call(6, 'function_report', binary=builds['wl'], function='sort_orders')
        assert err and 'matches 2 functions' in txt
        err, txt = call(7, 'where_is', binary=builds['wl'], address='0x0')
        assert err
    finally:
        p.stdin.close()
        p.wait(timeout=30)


def test_list(builds):
    out = run(builds['O2'], '--list').stdout
    assert 'reload_loop(int, int)' in out and '0x' in out


def test_skill_matches_cli():
    """Every --flag the skill tells Claude to use must exist, so the skill cannot drift from the tool."""
    import re
    skill = open(os.path.join(ROOT, 'skills', 'regspill', 'SKILL.md'), encoding='utf-8').read()
    ref = open(os.path.join(ROOT, 'skills', 'regspill', 'reference', 'issue-kinds.md'), encoding='utf-8').read()
    m = re.match(r'---\nname: regspill\ndescription: (.+)\n---\n', skill)
    assert m and len(m.group(1)) < 1024
    help_text = subprocess.run([sys.executable, TOOL, '--help'], capture_output=True, text=True).stdout
    tool_flags = set(re.findall(r'--[a-z][a-z-]+', help_text))
    external = {'--break-system-packages', '--tool', '--dump-instr', '--demangle', '--check'}
    used = set(re.findall(r'(?<![\w-])--[a-z][a-z-]+', skill + ref)) - external
    missing = {f for f in used if f not in tool_flags}
    assert not missing, f'skill mentions flags the CLI lacks: {missing}'
    assert '--check' in tool_flags


# ---------------------------------------------------------------- SIMD
def kinds(F):
    return {f['kind'] for f in F['findings']}


def test_simd_vector_variables(builds):
    doc = model(builds['simd'], '--no-mca')
    dot = fn(doc, 'dot_avx2')
    s0 = var(dot, 's0')
    assert s0['vector'].startswith('__m256') and '8 x float' in s0['vector']
    assert any(l['where'].startswith('ymm') for l in s0['locations']), 'a __m256 lives in a ymm register'
    comp = fn(doc, 'compress_positive')
    assert any(l['where'].startswith('zmm') for l in var(comp, 'v')['locations'])
    assert any(l['where'] == 'k1' or l['where'].startswith('k') for l in var(comp, 'm')['locations']), 'mask in k reg'


def test_simd_loop_profile(builds):
    doc = model(builds['simd'], '--no-mca')
    dot = fn(doc, 'dot_avx2')['loops'][0]['simd']
    assert dot['width'] == 256 and dot['packed'] >= 4 and not dot.get('chain')
    strict = fn(doc, 'sum_strict')
    L = strict['loops'][0]['simd']
    assert L['packed'] == 0 and L['scalar_fp'] >= 4 and L['chain']['ops'] >= 4
    assert {'scalar-loop', 'fp-chain'} <= kinds(strict)
    assert fn(doc, 'scale512')['loops'][0]['simd']['width'] == 512
    assert fn(doc, 'gather_sum')['loops'][0]['simd'].get('gather') == 1
    # the loop header is in an intrinsics header: the loop names the user's line
    g = fn(doc, 'gather_sum')['loops'][0]
    assert g['line'].startswith('simd.cpp:') and g.get('lib_line', '').startswith('avx2intrin.h')


def test_simd_vector_spills(builds):
    doc = model(builds['simd'], '--no-mca')
    kp = fn(doc, 'kernel_pressure')
    vp = [f for f in kp['findings'] if f['kind'] == 'vector-pressure']
    assert vp and vp[0]['sev'] == 'high' and '16 of 16' in vp[0]['msg']
    ac = fn(doc, 'across_call')
    assert 'vector-pressure' in kinds(ac)
    assert any(f['kind'] == 'reload-in-loop' and f.get('var') == 'acc' for f in ac['findings']), \
        'a __m256 spilled around a call is a reload in the loop, not ignored as a big object'
    # plain 16-byte struct copies in non-SIMD code are not vector pressure
    wl = model(builds['wl'], '--no-mca')
    assert not any('vector-pressure' in kinds(F) for F in wl['binaries'][0]['functions'])


def test_simd_cpu_specific(builds):
    znver3 = model(builds['simd'], '--no-mca', '--mcpu', 'znver3')
    assert any(f['kind'] == 'isa' for f in fn(znver3, 'scale512')['findings'])
    assert any(f['kind'] == 'gather' and f['sev'] in ('medium', 'high') for f in fn(znver3, 'gather_sum')['findings'])
    zen4 = model(builds['simd'], '--no-mca', '--mcpu', 'znver4')
    assert not any(f['kind'] == 'isa' for f in fn(zen4, 'scale512')['findings'])
    assert any(f['kind'] == 'compress-store' and f['sev'] == 'high' for f in fn(zen4, 'compress_positive')['findings'])
    skx = model(builds['simd'], '--no-mca', '--mcpu', 'skylake-avx512')
    assert 'avx512-freq' in kinds(fn(skx, 'scale512'))
    spr = model(builds['simd'], '--no-mca', '--mcpu', 'sapphirerapids')
    assert 'avx512-freq' not in kinds(fn(spr, 'scale512'))


def test_simd_vzeroupper_and_legacy_sse(builds):
    doc = model(builds['simd'], '--no-mca')
    assert not any('vzeroupper' in kinds(F) for F in doc['binaries'][0]['functions']), 'GCC inserts vzeroupper'
    assert 'sse-legacy' in kinds(fn(doc, 'sse_sum4'))
    nvz = model(builds['simd_nvz'], '--no-mca')
    assert 'vzeroupper' in kinds(fn(nvz, 'dot_avx2'))
    # returning a __m256 / calling a function that takes or returns one needs no vzeroupper
    assert 'vzeroupper' not in kinds(fn(nvz, 'build_through_memory'))
    assert not any(f['kind'] == 'vzeroupper' and 'build_through_memory' in f['msg']
                   for f in fn(nvz, 'use_built')['findings'])


def test_simd_rules_and_diff(builds, tmp_path):
    rules = tmp_path / 'rules.txt'
    rules.write_text('dot_avx2: vectorized, min-vector-width=256, no-vector-spills, no-fp-chains\n'
                     'sum_strict: vectorized\n'
                     'scale512: max-vector-width=256\n'
                     'kernel_pressure: no-vector-spills\n'
                     'saxpy: no-spils\n')
    r = run(builds['simd'], '--check', '--rules', str(rules), '--no-mca', ok=(1,))
    out = r.stdout
    assert 'dot_avx2' not in out
    assert 'sum_strict' in out and 'vectorized' in out
    assert 'max-vector-width' in out and 'no-vector-spills' in out
    assert 'unknown rule `no-spils`' in out
    assert 'REG ' not in out and 'loop L0' not in out, '--check prints only the verdict'
    d = run(builds['simd'], builds['simd_novec'], '--diff', '--md', '-', '--no-mca').stdout
    assert 'vector_width 256→0' in d and 'new: scalar-loop' in d


# ---------------------------------------------------------------- AVX2 / VAES / VPCLMULQDQ / MOVDIRI
def test_isa_per_function_and_pretty_types(builds):
    doc = model(builds['heavy'], '--no-mca')
    assert fn(doc, 'aes_ctr_vaes')['isa'] == ['AVX2', 'VAES']
    assert 'VPCLMULQDQ' in fn(doc, 'fold256x4')['isa']
    assert fn(doc, 'ring_doorbells')['isa'] == ['MOVDIRI']
    assert fn(doc, 'submit_descs')['isa'] == ['MOVDIR64B']
    assert 'PCLMUL' in fn(doc, 'find_structurals')['isa']
    assert fn(doc, 'aes_cbc_encrypt')['name'].startswith('aes_cbc_encrypt(__m128i const*')
    loops = fn(doc, 'submit_descs')['loops']
    assert not any((L.get('simd') or {}).get('width') == 512 for L in loops), 'movdir64b is not a 512-bit vector op'


def test_isa_mismatch_uses_compiler_features(builds):
    hsw = model(builds['heavy'], '--no-mca', '--mcpu', 'haswell')
    msgs = {F['name'].split('(')[0]: [f['msg'] for f in F['findings'] if f['kind'] == 'isa']
            for F in hsw['binaries'][0]['functions']}
    assert any('VAES' in m for m in msgs['aes_ctr_vaes'])
    assert any('VPCLMULQDQ' in m for m in msgs['fold256x4'])
    assert any('MOVDIRI' in m for m in msgs['ring_doorbells'])
    assert any('MOVDIR64B' in m for m in msgs['submit_descs'])
    assert not msgs['find_structurals'], 'haswell has PCLMUL and AVX2'
    icx = model(builds['heavy'], '--no-mca', '--mcpu', 'icelake-server')
    assert not any(f['kind'] == 'isa' for f in fn(icx, 'aes_ctr_vaes')['findings'])
    assert any(f['kind'] == 'isa' for f in fn(icx, 'ring_doorbells')['findings']), 'icelake-server has no MOVDIRI'


def test_crypto_chains(builds):
    doc = model(builds['heavy'], '--no-mca')
    assert 'crypto-chain' in kinds(fn(doc, 'aes_cbc_encrypt'))       # CBC: one block depends on the previous
    assert 'crypto-chain' in kinds(fn(doc, 'fold128'))
    assert 'crypto-chain' not in kinds(fn(doc, 'aes_ctr_vaes'))       # 8 independent blocks
    assert 'crypto-chain' not in kinds(fn(doc, 'fold256x4'))          # 4 folding streams
    assert fn(doc, 'aes_cbc_encrypt')['loops'][0]['simd']['crypto'] == {'kind': 'aes', 'ops': 10, 'streams': 1}


def test_store_ordering(builds):
    doc = model(builds['heavy'], '--no-mca')
    assert 'nt-order' in kinds(fn(doc, 'stream_copy('))
    assert 'nt-order' not in kinds(fn(doc, 'stream_copy_fenced'))
    assert 'direct-store' in kinds(fn(doc, 'ring_doorbells'))
    fence = [f for f in fn(doc, 'submit_descs')['findings'] if f['kind'] == 'fence']
    assert fence and fence[0]['sev'] == 'info', 'a needed sfence after direct stores is not a problem'


def test_vector_memory_shapes(builds):
    doc = model(builds['heavy'], '--no-mca')
    assert 'vector-array' in kinds(fn(doc, 'sort64'))
    assert 'vector-pressure' in kinds(fn(doc, 'softmax'))            # spilled constant reloaded in the loop
    assert 'shuffle-bound' in kinds(fn(doc, 'forces_aos'))           # AoS de-interleaving
    assert 'fp-chain' not in kinds(fn(doc, 'mandel_row')), 'a recurrence (z = z*z + c) is not a reduction'
    assert any(f['kind'] == 'slow-simd-op' and 'dpps' in f['msg'] for f in fn(doc, 'dots4')['findings'])


def test_isa_rule(builds, tmp_path):
    rules = tmp_path / 'rules.txt'
    rules.write_text('aes_ctr_vaes: isa=x86-64-v3\nfind_structurals: isa=haswell\nring_doorbells: isa=no-such-cpu\n'
                     'stream_copy: no-nt-order\n')
    out = run(builds['heavy'], '--check', '--rules', str(rules), '--no-mca', ok=(1,)).stdout
    assert 'aes_ctr_vaes' in out and 'VAES instruction' in out
    assert 'find_structurals' not in out
    assert 'isa=no-such-cpu' in out
    assert 'stream_copy(float*, float const*, unsigned long, int volatile*): no-nt-order' in out
    assert 'stream_copy_fenced' not in out


def test_legacy_sse_isa_and_tzcnt(tmp_path):
    src = tmp_path / 't.cpp'
    src.write_text('''#include <cstdint>
#include <cstddef>
#include <immintrin.h>
__attribute__((noinline)) int ctz(uint64_t x) { return __builtin_ctzll(x); }
__attribute__((noinline)) int pc(uint64_t x) { return __builtin_popcountll(x); }
__attribute__((noinline)) void shuf(uint8_t* p, size_t n) {
    for (size_t i = 0; i + 16 <= n; i += 16)
        _mm_storeu_si128((__m128i*)(p + i), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + i)), _mm_set1_epi8(3)));
}
int main(int c, char**) { uint8_t b[64] = {}; shuf(b, 64); return ctz(c) + pc(c) + b[3]; }
''')
    exe = str(tmp_path / 't')
    subprocess.run(['g++', '-O2', '-g', '-march=x86-64-v2', str(src), '-o', exe], check=True)
    doc = model(exe, '--no-mca', '--mcpu', 'x86-64')
    assert fn(doc, 'shuf')['isa'] == ['SSSE3'] and 'isa' in kinds(fn(doc, 'shuf'))
    assert 'isa' in kinds(fn(doc, 'pc'))                       # popcnt is not in baseline x86-64
    assert 'isa' not in kinds(fn(doc, 'ctz')), 'tzcnt is rep bsf: older CPUs run it as bsf, no fault'
    assert not any('isa' in kinds(F) for F in model(exe, '--no-mca', '--mcpu', 'x86-64-v2')['binaries'][0]['functions'])


def test_no_vector_spills_covers_vector_arrays(builds, tmp_path):
    rules = tmp_path / 'r.txt'
    rules.write_text('sort64: no-vector-spills\n')
    out = run(builds['heavy'], '--check', '--rules', str(rules), '--no-mca', ok=(1,)).stdout
    assert 'sort64' in out and 'no-vector-spills' in out


def test_vzeroupper_only_for_legacy_sse_callees(builds):
    nvz = model(builds['simd_nvz'], '--no-mca')
    main = [f['msg'] for f in fn(nvz, 'main')['findings'] if f['kind'] == 'vzeroupper']
    assert any('sse_sum4' in m for m in main), 'the callee runs legacy SSE: transition'
    assert not any('stack_chk_fail' in m or 'Unwind_Resume' in m for m in main), 'error paths are not reported'
    calls = [f['msg'] for f in fn(nvz, 'across_call')['findings'] if f['kind'] == 'vzeroupper']
    assert not any('ext_scale' in m for m in calls), 'VEX-only callee in the binary: GCC omits vzeroupper too'


def test_findings_quote_the_instruction_operand(builds):
    doc = model(builds['simd'], '--no-mca')
    f = next(f for f in fn(doc, 'across_call')['findings'] if f['kind'] == 'reload-in-loop')
    assert f['msg'].split('reloaded from ')[1].split(' inside')[0] in f['asm']


def test_pressure_hotspot_summary(builds):
    doc = model(builds['wl'], '--no-mca')
    for F in doc['binaries'][0]['functions']:
        n = sum(1 for f in F['findings'] if f['kind'] in ('reload-in-loop', 'spill-in-loop'))
        assert ('pressure-hotspot' in kinds(F)) == (n >= 40), F['name']


# ---------------------------------------------------------------- debug-info setups seen at work
@pytest.fixture(scope='module')
def dbg_builds(tmp_path_factory):
    """examples/simd_heavy.cpp in the debug-info layouts that hid variables before."""
    d = tmp_path_factory.mktemp('dbg')
    src = os.path.join(ROOT, 'examples', 'simd_heavy.cpp')
    flags = ['-O3', '-march=x86-64-v3', '-maes', '-mpclmul', '-mvaes', '-mvpclmulqdq', '-mmovdiri', '-mmovdir64b',
             '-std=c++17', '-fopenmp-simd']
    out = {}

    def build(name, cxx, *extra, exe='bin'):
        bd = d / name
        bd.mkdir()
        subprocess.run([cxx, *flags, *extra, src, '-o', exe], cwd=bd, check=True)
        out[name] = str(bd / exe)
    build('plain5', 'g++', '-g')
    build('plain4', 'g++', '-gdwarf-4')
    build('split5', 'g++', '-g', '-gsplit-dwarf')
    build('split4', 'g++', '-gdwarf-4', '-gsplit-dwarf')
    build('g1', 'g++', '-g1')
    if shutil.which('clang++'):
        build('clang_plain', 'clang++', '-g')
        build('clang_split', 'clang++', '-g', '-gsplit-dwarf')
        if shutil.which('llvm-dwp'):
            dwp_dir = d / 'clang_dwp'
            dwp_dir.mkdir()
            shutil.copy(out['clang_split'], dwp_dir / 'bin')
            subprocess.run(['llvm-dwp', '-e', 'bin', '-o', str(dwp_dir / 'bin.dwp')], cwd=d / 'clang_split', check=True)
            out['clang_dwp'] = str(dwp_dir / 'bin')
        build('clang_lines', 'clang++', '-gline-tables-only')
    # a split build whose .dwo was moved away from the compile directory
    moved = d / 'moved'
    (moved / 'dwo').mkdir(parents=True)
    tmpb = d / 'tmpbuild'
    tmpb.mkdir()
    subprocess.run(['g++', *flags, '-g', '-gsplit-dwarf', src, '-o', 'bin'], cwd=tmpb, check=True)
    shutil.move(str(tmpb / 'bin'), str(moved / 'bin'))
    for f in os.listdir(tmpb):
        if f.endswith('.dwo'):
            shutil.move(str(tmpb / f), str(moved / 'dwo' / f))
    out['moved'] = str(moved / 'bin')
    out['moved_dwo_dir'] = str(moved / 'dwo')
    return out


def _summary(doc):
    fs = doc['binaries'][0]['functions']
    return {F['name']: (sorted((v['name'], v['status']) for v in F['variables']),
                        sorted((f['kind'], f['addr']) for f in F['findings'])) for F in fs}


def test_split_dwarf_matches_plain(dbg_builds):
    plain = _summary(model(dbg_builds['plain5'], '--no-mca'))
    assert _summary(model(dbg_builds['split5'], '--no-mca')) == plain
    if 'clang_split' in dbg_builds:
        cplain = _summary(model(dbg_builds['clang_plain'], '--no-mca'))
        assert _summary(model(dbg_builds['clang_split'], '--no-mca')) == cplain
        if 'clang_dwp' in dbg_builds:
            assert _summary(model(dbg_builds['clang_dwp'], '--no-mca')) == cplain


def test_split_dwarf4_gnu(dbg_builds):
    plain = model(dbg_builds['plain4'], '--no-mca')
    split = model(dbg_builds['split4'], '--no-mca')
    p, s = _summary(plain), _summary(split)
    assert p.keys() == s.keys()
    for k in p:
        assert [n for n, _ in p[k][0]] == [n for n, _ in s[k][0]], k
        assert p[k][1] == s[k][1], k          # identical findings


def test_missing_dwo_warns_and_dwo_dir_finds_it(dbg_builds):
    r = run(dbg_builds['moved'], '--no-mca', '--md', '-', ok=(2,))
    assert 'WARNING: split DWARF' in r.stderr and '--dwo-dir' in r.stderr
    doc = model(dbg_builds['moved'], '--no-mca', '--dwo-dir', dbg_builds['moved_dwo_dir'])
    assert sum(len(F['variables']) for F in doc['binaries'][0]['functions']) > 100


def test_no_variable_info_warns(dbg_builds):
    for key in ('g1', 'clang_lines'):
        if key not in dbg_builds:
            continue
        r = run(dbg_builds[key], '--no-mca', '--md', '-')
        assert 'WARNING: the debug info has no variable information' in r.stderr
        assert 'WARNING: the debug info has no variable information' in r.stdout   # also in the report


def test_doctor_is_safe_to_share(dbg_builds):
    out = run(dbg_builds['split5'], '--doctor', '--no-mca').stdout
    doc = model(dbg_builds['plain5'], '--no-mca')
    names = {F['name'].split('(')[0] for F in doc['binaries'][0]['functions']}
    names |= {v['name'] for F in doc['binaries'][0]['functions'] for v in F['variables'] if v['kind'] != 'temporary'
              and len(v['name']) > 3}
    import re
    leaked = {n for n in names if re.search(r'(?<![\w-])' + re.escape(n) + r'(?![\w-])', out)}
    assert not leaked, leaked
    assert not re.search(r'(?:^|[\s(`\'"=])/[A-Za-z0-9_.]', out), 'no absolute paths'
    assert os.path.dirname(dbg_builds['split5']) not in out
    assert 'split DWARF: 1 units loaded' in out and 'f1:' in out and 'source vars' in out
    g1 = run(dbg_builds['g1'], '--doctor', '--no-mca').stdout
    assert 'WARNING: the debug info has no variable information (built with -g1)' in g1


def test_ggdb1_lto_names_the_flag(tmp_path):
    """The user's work setup: GCC, -ggdb1 -gz=zlib -flto, debug info in a separate file via debuglink."""
    src = os.path.join(ROOT, 'examples', 'sample.cpp')
    flags = ['-O3', '-march=x86-64-v3', '-flto', '-fuse-linker-plugin', '-gz=zlib']
    texts = {}
    for lvl in ('-ggdb1', '-ggdb'):
        d = tmp_path / lvl.strip('-')
        d.mkdir()
        exe = str(d / 'app')
        subprocess.run(['g++', *flags, lvl, src, '-o', exe], check=True)
        subprocess.run(['objcopy', '--only-keep-debug', exe, exe + '.debug'], check=True)
        subprocess.run(['objcopy', '--strip-debug', '--add-gnu-debuglink=' + exe + '.debug', exe], check=True,
                       cwd=str(d))
        subprocess.run(['objcopy', '-O', 'binary', '-j', '.text', exe, exe + '.text'], check=True)
        texts[lvl] = open(exe + '.text', 'rb').read()
        r = run(exe, '--no-mca', '--md', '-')
        if lvl == '-ggdb1':
            assert 'no variable information (built with -ggdb1)' in r.stderr
            assert 'Rebuild with -ggdb instead of -ggdb1' in r.stderr and 'link line' in r.stderr
        else:
            assert 'WARNING' not in r.stderr
    assert texts['-ggdb1'] == texts['-ggdb'], 'the debug level must not change the code'


def test_zstd_in_binary_equals_zlib(tmp_path):
    """zstd-compressed debug sections inside the binary must give the same results (frames included)."""
    src = os.path.join(ROOT, 'examples', 'workload.cpp')
    docs = {}
    for z in ('zlib', 'zstd'):
        exe = str(tmp_path / z)
        r = subprocess.run(['g++', '-O3', '-g', f'-gz={z}', src, '-o', exe], capture_output=True, text=True)
        if r.returncode:
            pytest.skip(f'g++ cannot -gz={z} here')
        docs[z] = _summary(model(exe, '--no-mca'))
        assert 'call-frame' not in run(exe, '--no-mca', '--md', '-').stderr
    assert docs['zlib'] == docs['zstd']
