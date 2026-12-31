"""Contract tests for simultaneous and delayed solver costs in offline traces."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_timing import analyze


def fixture(path, *, seed=7, elapsed=True):
    n, tail = 350, 220
    size = n+tail
    rows = np.zeros((size+1, 59))
    rows[:, 0] = np.arange(size+1)
    rows[:n, 56:] = [.8, 0., .8]
    source = np.zeros((size, 7))
    source[:, 2:5] = -1
    write = np.zeros((size, 19))
    write[:, 0] = 1
    timing = np.zeros((size, 4))
    timing[:, 2] = .2
    ms = np.tile([1., 2., 500., 0., 1.], (size, 1))
    entry = -1
    if path == 'A':
        ms[:, 1] = 7.
        ms[:, 3] = 3.
        ms[0, 1] = 8.
        source[:, 0] = 1
        source[:, 1] = np.arange(1, size+1)
        source[1:, 2] = 1
        source[3:, 3:5] = 1
        write[1:, 4:6] = 1
        write[3:, 6] = 1
        timing[[1, 3], 1] = [4., 2.]
    else:
        source[:, 0] = 2
        timing[::2, 0] = 1.
        if path == 'D0':
            entry = 374
            timing[entry+1:, 0] = 0.
            write[entry:, 1] = 1.
    timing[:, 3] = ms[:, 1]
    case = dict(path=path, seed=seed, name=path+'-WQ', key='WQ')
    result = dict(case=json.dumps(case), fault='', source=source, rows=rows, timing=timing,
                  write=write, ms=ms, wall=310., setup_seconds=3., boot=path!='A',
                  entry=entry, arm0=np.zeros(4), stand=np.zeros(12), mu=np.full(4,.80))
    if elapsed:
        result['elapsed_ms'] = ms[:, 0]+ms[:, 1]+.5
    return result


def run(tmp_path, *samples, paths=('A','B','D0')):
    files = []
    for i, sample in enumerate(samples):
        files.append(tmp_path/f'{i}.npz')
        np.savez(files[-1], **sample)
    return analyze(files, paths)


def get(report, path, phase='all', event='all', metric='native'):
    return next(row for row in report['breakdown'] if row['path']==path
                and row['phase']==phase and row['event']==event and row['metric']==metric)


def test_same_ticks_and_exclusive_active_intervals(tmp_path):
    data = run(tmp_path, fixture('A'), fixture('B'), fixture('D0'))
    json.dumps(data, allow_nan=False)
    assert not data['excluded']
    assert get(data,'A')['over10_pct'] == pytest.approx(100/570)
    assert get(data,'A','first')['p50_ms'] == 11.
    assert get(data,'A','warm')['ticks'] == 349
    assert get(data,'A','steady')['ticks'] == 200
    assert get(data,'A','all','compute')['ticks'] == 2
    assert get(data,'A','first_compute','compute')['max_ms'] == 10.
    assert get(data,'A','all','submit','solver_host')['mean_ms'] == 4.
    assert get(data,'A','all','receive','solver_host')['mean_ms'] == 2.
    assert get(data,'A','all','compute','other_control')['mean_ms'] == pytest.approx(3.8)
    assert get(data,'A','warm','all','instrumented')['p50_ms'] == 12.5
    assert get(data,'B','steady')['p50_ms'] == 4.5
    assert get(data,'B','steady','all','without_contact')['p50_ms'] == 3.5
    assert get(data,'D0','released','compute')['ticks'] == 13
    assert get(data,'D0','released','other')['ticks'] == 207
    pair = next(row for row in data['relative'] if row['phase']=='steady'
                and row['reference']=='A' and row['candidate']=='D0')
    assert pair['p95_ratio'] == pytest.approx(10./4.5)
    assert data['totals'][0]['wall_s'] == 310.


def test_legacy_split_does_not_mix_with_elapsed(tmp_path):
    a, b = fixture('A',elapsed=False), fixture('B',elapsed=False)
    data = run(tmp_path,a,b,paths=('A','B'))
    assert get(data,'B')['profile'] == 'split'
    assert get(data,'B')['mean_ms'] == 4.
    assert not run(tmp_path,a,fixture('B'),paths=('A','B'))['relative']


def test_whole_cycle_keeps_trial_boundaries_and_strict_deadline(tmp_path):
    cases = [fixture(p, seed=s) for s in (7, 8) for p in ('A','B')]
    for item in cases:
        item['ms'][:,2] = 4.
        item['cycle_ms'] = np.full(570, 10. if item['boot'] else 20.)
        item['cycle_ms'][[0, 1, -1]] = 21.
    report = run(tmp_path,*cases,paths=('A','B'))
    cycle = get(report,'B',metric='cycle')
    assert cycle['over10'] == 6 and cycle['longest_over10'] == 2
    assert cycle['total_ms'] == 2*(567*10+3*21)
    cases[0]['cycle_ms'][1] = .1
    assert not run(tmp_path,*cases[:2],paths=('A','B'))['relative']


@pytest.mark.parametrize('invalid',['source','timing','write','short','seed','observer',
                                    'arm','command','elapsed','nonfinite','fault','counter'])
def test_exclude_unmatched_or_incomplete_evidence(tmp_path, invalid):
    b = fixture('B')
    if invalid in ('source','timing'):
        b.pop(invalid)
    elif invalid == 'write':
        b['write'][2, 0] = 2
    elif invalid == 'short':
        b['rows'] = b['rows'][:-1]
    elif invalid == 'seed':
        b = fixture('B', seed=9)
    elif invalid == 'observer':
        b['source'][6, 4] = 3
    elif invalid == 'arm':
        b['arm0'][0] = .01
    elif invalid == 'command':
        b['rows'][1, 56] = 0.
    elif invalid == 'elapsed':
        b['elapsed_ms'][22] = 2.
    elif invalid == 'nonfinite':
        b['ms'][1, 0] = np.nan
    elif invalid == 'fault':
        b['fault'] = 'lost_support'
    elif invalid == 'counter':
        b['write'][2, 5] = 1
    data = run(tmp_path,fixture('A'),b,fixture('D0'))
    assert len(data['excluded']) == 3
    assert not data['relative']
