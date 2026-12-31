"""Read-only GH15/16 geometry controls and three independent GH17–19 cohorts."""
from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from ..experiments import go2_robust_handover_fused as fused
from ..experiments import go2_robust_handover_gains as gains
from ..experiments import go2_robust_handover_geometry as geometry
from ..experiments import go2_robust_handover_prime as prime
from ..experiments.go2_robust_integration import GPU
from .go2_repair_transfer import analyze, load, stats
from .go2_robust_acceptance_integration import clock_evidence
from .go2_robust_acceptance_registry import fingerprint, read, require


IMAGE = 'sha256:ded33b0663dff0a62e1779a21c3e0a5b75f0b7ab7b04c5b3e07463ecc66ed25d'
# The geometry-only WQ path ran second in GH15. GH16 project ran first.
REFERENCE = {
    15: {'WQ': 'e8411fcf27bac864bb81c534581ba9cdce93b048445d2d1b23738f1488d3b73b',
         'SE': 'd828b17d99037fcb76bc5c587de183db65674da47274ede37593f60ad541f923'},
    16: {'WQ': '98f75df11834ef80bfc089ede7ac5575b1e6d9d8756b67f2a897321befa7895e',
         'SE': 'bc0a14cda7dde1ccaea23631372419e19f5d2d3a3341639619737d6d5021dd56'}}
WORKERS = {15: 'geometry', 16: 'fused', 17: 'prime', 18: 'prime', 19: 'gains', 20: 'yaw'}
SWITCHES = {'WQ': (227, 273, 332, 382), 'SE': (220, 260, 319, 367)}
EXACT = ('rows', 'write', 'source', 'history', 'packet_error', 'stage', 'phase',
         'finish', 'infer', 'wait', 'reasons', 'fault', 'arm0', 'mu', 'stand',
         'injected', 'pos', 'quat', 'links', 'solver_spec', 'handover_taken',
         'handover_early', 'handover_rollback', 'handover_received', 'handover_first',
         'overlay_sent', 'overlay_received', 'overlay_pinned', 'overlay_graph',
         'overlay_prescribed', 'geometry_counts', 'timing_names', 'first_fields',
         'handover_fields', 'overlay_fields')


def manifest(path):
    pairs = [line.split(maxsplit=1) for line in path.read_text().splitlines()]
    files = {name: digest for digest, name in pairs}
    require(files and len(files) == len(pairs), 'empty or duplicate manifest '+str(path))
    return files


def expected_pins(folder, number, original):
    pins = dict(original)
    extras = {15: (), 16: ('entry', 'fused'), 17: ('prime',), 18: ('prime',),
              19: ('prime', 'gains'), 20: ('prime', 'yaw')}[number]
    for extra in extras:
        name = 'go2_robust_handover_'+extra+'.py'
        pins['/trial/src/'+name] = fingerprint(Path(__file__).parents[1]/'experiments'/name)
    for name, digest in pins.items():
        if name.startswith('/trial/src/'):
            path = folder/name.removeprefix('/trial/')
            require(not path.is_symlink() and fingerprint(path) == digest, 'changed staged '+name)
    if number >= 17:
        require(fingerprint(folder/'study-config.yaml') == pins['/opt/elesim/config/config.yaml'],
                'changed study configuration')
    return pins


def process(folder, number, plan):
    name = folder.name
    logs = folder/'logs'
    start, end = [s.split() for s in (logs/'queue').read_text().splitlines()]
    worker = 'go2_robust_handover_'+WORKERS[number]+'.py'
    require(start[:2] == ['START', name] and start[3:] == [worker, '--plan',
            '/trial/plans/'+plan.name, '--out', '/out'] and end[:3] == ['END', name, '0'],
            'wrong process or plan '+name)
    begin, finish = datetime.fromisoformat(start[2]), datetime.fromisoformat(end[3])
    require(finish > begin, 'invalid process clock')
    log = (logs/(name+'.log')).read_text()
    require(IMAGE+' '+GPU in log and GPU+', NVIDIA RTX A6000' in log
            and 'batch_scorer=cuda_sm86 visible_gpus=1 samples=4096 iterations=4' in log
            and 'backend=jax_mppi solve_hz=50 torque_hz=100.0' in log, 'wrong GPU or solver')
    if number >= 17:
        require(log.count('CTS_STARTUP ') == 1 and
                ('CTS_STARTUP '+str(number in (18, 19))+' ') in log, 'process startup count')
    inputs = manifest(logs/(name+'.sha256'))
    require(inputs.get('plans/'+plan.name) == fingerprint(plan), 'unverified worker plan')
    for path, digest in inputs.items():
        require(path.startswith(('plans/', 'src/', 'd100/')) and '..' not in Path(path).parts
                and fingerprint(folder/path) == digest, 'changed worker input '+path)
    return dict(start=start[2], end=end[3], seconds=(finish-begin).total_seconds(),
                command=start[3:], gpu=GPU, image=IMAGE, verified_inputs=len(inputs))


def startup(z, number, key):
    primed, first = number in (18, 19), key == 'WQ'
    times, hashes = z['cts_probe_ms'], z['cts_probe_sha256']
    count = 3 if primed and first else 0
    ms = float(z['cts_startup_ms'])
    require(bool(z['cts_primed']) == primed and bool(z['cts_process_first']) == first
            and times.shape == hashes.shape == (count,) and np.isfinite(ms)
            and np.isfinite(times).all() and (times > 0.).all(), 'invalid startup evidence')
    if count:
        require(ms >= times.sum() and len(set(hashes)) == 1
                and re.fullmatch('[0-9a-f]{64}', str(hashes[0])), 'warmup probe mismatch')
    else:
        require(ms == 0., 'spurious warmup cost')
    out = dict(startup_ms=ms, probe_ms=times.tolist(), probe_sha256=hashes.tolist())
    if number == 19:
        a, _, b, _ = SWITCHES[key]
        np.testing.assert_array_equal(z['gain_fields'], ['tick', 'requested', 'delivered'])
        np.testing.assert_array_equal(z['gain_events'], [[a, 6, 2], [b, 6, 2], [410, 4, 2]])
        out['gain_events'] = z['gain_events'].tolist()
    else:
        require('gain_events' not in z and 'gain_fields' not in z, 'unexpected gain treatment')
    return out


def compare(z, baseline):
    for field in EXACT:
        a, b = z[field], baseline[field]
        require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
                'geometry replay differs at '+field)


def metrics(a, key):
    require(a['complete'] and a['k'] == 630, 'incomplete transfer')
    require(np.array_equal(a['solver_spec'], [4096, 4, .02, 12]), 'solver quality changed')
    for clock, fields in (('handover_ms', 'handover_fields'), ('overlay_ms', 'overlay_fields')):
        values = a[clock]
        require(values.shape == (630, len(a[fields])) and np.isfinite(values).all()
                and (values >= 0.).all(), 'invalid timer '+clock)
    for clock in ('handover_precompute_ms', 'worker_setup_ms'):
        require(np.isfinite(a[clock]) and a[clock] >= 0., 'invalid setup time')
    status, _, _ = analyze(a)
    clock = clock_evidence(a, 'hybrid')
    require(not clock['unverified_return'] and status['motion_ok'] and status['live'] == 4
            and status['home100'] and not status['revoked'] and status['packet_delta'] == 0.
            and status['return_without_fresh_solve'] == status['expired'] == status['failures'] == 0
            and status['accepted'] == status['submit'] == status['receive'] == status['measured'],
            'ownership, packet or transfer failure')
    n = np.arange(630)
    change = np.flatnonzero(a['change'] & (n < 410))
    np.testing.assert_array_equal(change, SWITCHES[key])
    back = change[1::2]
    for field in ('handover_taken', 'handover_received', 'handover_early',
                  'overlay_sent', 'overlay_received'):
        np.testing.assert_array_equal(a[field], back)
    require(not a['handover_rollback'].size, 'unexpected rollback')
    np.testing.assert_array_equal(a['handover_first'], [[k, 1, 1, 2, 1, 1, 1, 1, 1, 0, 1] for k in back])
    np.testing.assert_array_equal(a['source'][back, 4], back)
    np.testing.assert_array_equal(a['write'][:, 0], 1.)
    np.testing.assert_array_equal(a['rows'][-100:, 9], 1.)
    require(np.all(a['timing_ms'][:, :3] > 0.) and a['infer'][210] and a['t']['infer'][210] > 0.,
            'missing controller, contact, physics or first actor clock')
    np.testing.assert_array_equal(a['tick'], a['timing_ms'][:, :3].sum(axis=1))
    control = a['control']
    windows = dict(first_cts=np.isin(n, change[::2]), moving=n < 410, release_first=n == 410,
                   prep=np.isin(n+1, back), approach=n < 210)
    for name, mask in windows.items():
        clock['clocks'][name] = {c:stats(a[c], mask) for c in ('control', 'tick', 'instrumented')}
    rows = []
    for k in sorted(set([0, 210, 212, 410, *change, *(back-1), *a['case']['edges']])):
        rows.append(dict(tick=int(k), command=a['rows'][k, 56:59].tolist(), owner=int(a['owner'][k]),
                         control_ms=control[k], physics_ms=a['t']['physics'][k],
                         with_physics_ms=a['tick'][k], infer_ms=a['t']['infer'][k],
                         solver_ms=a['t']['solver'][k], observer_included_ms=a['instrumented'][k]))
    return dict(clock=clock, status=status, milestones=rows, first_infer_ms=a['t']['infer'][210],
                first_mppi_ms=a['tick'][back].tolist(), before_mppi_ms=a['tick'][back-1].tolist(),
                first_cts_ms=a['tick'][change[::2]].tolist(), release_ms=a['tick'][410],
                setup_ms=float(a['handover_precompute_ms']), solver_spec=a['solver_spec'].tolist(),
                one_writer_ticks=630, first_mppi_within_10ms=bool((a['tick'][back] <= 10.).all()),
                tracking=bool(status['tracking']), study_pass=bool(status['passed']))


def cohort_summary(cases):
    first = np.array([t for c in cases for t in c['first_mppi_ms']])
    require(first.shape == (4,), 'incomplete return denominator')
    return dict(first_mppi_ms=first.tolist(), within_10ms=int((first <= 10.).sum()),
                median_ms=float(np.median(first)), p95_ms=float(np.percentile(first, 95)),
                previous_within_10ms=sum(int(t <= 10.) for c in cases for t in c['before_mppi_ms']),
                first_cts_within_10ms=sum(int(t <= 10.) for c in cases for t in c['first_cts_ms']),
                overlap_over10=sum(c['clock']['clocks']['overlap']['tick']['over10'] for c in cases),
                overlap_ticks=sum(c['clock']['clocks']['overlap']['tick']['ticks'] for c in cases),
                startup_ms=cases[0].get('startup_ms'), first_wq_infer_ms=cases[0]['first_infer_ms'],
                tracking_passes=sum(c['tracking'] for c in cases),
                study_passes=sum(c['study_pass'] for c in cases))


def paired_deltas(after, before):
    """Charge startup separately, then compare matched ticks in both directions."""
    result = []
    for a, b in zip(after['cases'], before['cases'], strict=True):
        require(a['key'] == b['key'], 'changed pair order')
        points = {m['tick']:m for m in b['milestones']}
        delta = {m['tick']:{key:m[key]-points[m['tick']][key] for key in
                           ('control_ms', 'physics_ms', 'with_physics_ms', 'infer_ms')}
                 for m in a['milestones']}
        result.append(dict(key=a['key'], delta_ms=delta,
                           first_infer_ms=a['first_infer_ms']-b['first_infer_ms'],
                           startup_ms=a['startup_ms']-b['startup_ms'],
                           setup_ms=a['setup_ms']-b['setup_ms'],
                           wall_ms=1000*(a['clock']['wall_s']-b['clock']['wall_s'])))
    return result


def audit(root, through=19, preflight=False):
    prior = root.parent/'go2-repair-1215g1'
    plans = {15: geometry.study(prior), 16: fused.study(prior),
             17: prime.study(prior, primed=False), 18: prime.study(prior, primed=True),
             19: gains.study(prior)}
    series, controls = {}, {}
    pins = probe = previous_end = None
    for number in range(15, through+1):
        label = f'gh{number}'
        folder = root/label
        plan = folder/'plans'/({15:'handoverGeometry', 16:'handoverFused'}.get(number, label)+'.json')
        require(read(plan) == plans[number], 'changed command plan '+label)
        if number >= 17:
            (gains if number == 19 else prime).jobs(plans[number])
        cases = [c for c in plans[number] if c['path'] == 'project']
        require([c['key'] for c in cases] == ['WQ', 'SE'], 'unpaired project inputs')
        report = series[label] = dict(plan_sha256=fingerprint(plan), cases=[])
        if pins is not None:
            expected = expected_pins(folder, number, pins)
        if preflight and number >= 17:
            report.update(preflight_only=True, worker=WORKERS[number], staged_pins=len(expected))
            continue
        proc = report['process'] = process(folder, number, plan)
        if previous_end is not None:
            require(datetime.fromisoformat(proc['start']) >= previous_end, 'concurrent cohort runs')
        previous_end = datetime.fromisoformat(proc['end'])
        hashes = manifest(folder/'logs'/(label+'.outputs'))
        if number >= 17:
            require(set(hashes) == {'results/'+c['name']+'.npz' for c in cases}, 'wrong trial pair')
        for c in cases:
            key = c['key']
            name = 'results/'+c['name']+'.npz'
            path = folder/name
            digest = fingerprint(path)
            require(digest == hashes.get(name) and digest == REFERENCE.get(number, {}).get(key, digest),
                    'changed physical archive '+name)
            a = load(path)
            require(a['case'] == c and str(a['study_plan_sha256']) == report['plan_sha256'],
                    'changed trial registration')
            actual = json.loads(str(a['pins']))
            if pins is None:
                pins = actual
                expected = expected_pins(folder, number, pins)
            require(actual == expected, 'changed pinned geometry or runtime '+label)
            with np.load(path, allow_pickle=False) as z:
                if number == 15:
                    controls[key] = {k:z[k] for k in EXACT}
                else:
                    compare(z, controls[key])
            entry = metrics(a, key)
            entry.update(key=key, sha256=digest, exact_geometry=True)
            if number >= 17:
                entry.update(startup(a, number, key))
                if key == 'WQ' and number >= 18:
                    if probe is not None:
                        require(probe == entry['probe_sha256'], 'different CTS warmup action')
                    probe = entry['probe_sha256']
            report['cases'].append(entry)
        report['summary'] = cohort_summary(report['cases'])
        if number >= 17:
            for entry, ref in zip(report['cases'], series['gh16']['cases'], strict=True):
                entry['delta_first_mppi_vs_gh16_ms'] = (
                    np.array(entry['first_mppi_ms'])-ref['first_mppi_ms']).tolist()
        if number >= 18:
            report['minus_previous'] = paired_deltas(report, series[f'gh{number-1}'])
    return dict(public_development_only=True, preflight_only=preflight, through=through,
                confirmed_equal_fields=list(EXACT), geometry_pins=pins, cohorts=series)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--through', type=int, choices=(16, 17, 18, 19), default=19)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.through, args.preflight)
    encoded = json.dumps(report, default=lambda v: v.item(), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded+'\n')
    for name, row in report['cohorts'].items():
        print(name, row.get('summary', 'staged inputs only'))


if __name__ == '__main__':
    main()
