"""End-to-end tests: compile the examples with GCC, run regspill, check facts verified against the asm.

    python3 -m pytest -q tests/
Needs g++ and objcopy; llvm-mca tests are skipped when it is missing.
"""
import json
import os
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
