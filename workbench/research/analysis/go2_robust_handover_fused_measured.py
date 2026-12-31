"""Validate GH22 against real GH21 ownership, output, timing and solver records."""
from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from . import go2_robust_handover_prime as prime
from . import go2_robust_handover_submit as submit
from .go2_repair_transfer import load
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_handover_budget import intervals, profile
from .go2_robust_handover_costs import split, summarize

RUNNER = 'go2_robust_handover_fused_measured.py'


def inputs(root):
    files, plan = submit.inputs(root)
    files['plans/gh22.json'] = files.pop('plans/gh21.json')
    files['src/'+RUNNER] = fingerprint(Path(__file__).parents[1]/'experiments'/RUNNER)
    folder = root/'gh22'
    for name, digest in files.items():
        path = folder/name
        require(path.resolve() == path.absolute() and fingerprint(path) == digest,
                'changed host study input '+name)
    require(read(folder/'plans/gh22.json') == plan, 'wrong GH22 cases')
    return files, plan


def process(folder):
    logs = folder/'logs'
    start, end = [s.split() for s in (logs/'queue').read_text().splitlines()]
    require(start[:2] == ['START', 'gh22'] and start[3:] == [RUNNER, '--plan',
            '/trial/plans/gh22.json', '--out', '/out'] and end[:3] == ['END', 'gh22', '0'],
            'wrong GH22 invocation')
    log = (logs/'gh22.log').read_text()
    seconds = (datetime.fromisoformat(end[3])-datetime.fromisoformat(start[2])).total_seconds()
    require(seconds > 0 and prime.IMAGE+' '+prime.GPU in log and prime.GPU+', NVIDIA RTX A6000' in log
            and 'batch_scorer=cuda_sm86 visible_gpus=1 samples=4096 iterations=4' in log
            and 'backend=jax_mppi solve_hz=50 torque_hz=100.0' in log
            and log.count('CTS_STARTUP ') == 1 and 'CTS_STARTUP True ' in log,
            'wrong GPU, solver or startup')
    return dict(start=start[2], end=end[3], seconds=seconds, gpu=prime.GPU, image=prime.IMAGE)


def coverage(a):
    trace = a['measured_packet']
    solves = np.flatnonzero(np.diff(a['write'][:, 5], prepend=0) > 0)
    require(trace.shape == (len(solves), 3) and np.isfinite(trace).all() and len(solves) > 0,
            'incomplete packet history')
    np.testing.assert_array_equal(trace[:, 0], solves)
    np.testing.assert_array_equal(a['source'][solves, 4], solves)
    dt = np.diff(solves, prepend=solves[0])*.01
    dt[np.isin(solves, a['handover_received'])] = 0.
    np.testing.assert_array_equal(trace[:, 1], (dt > 0) & (dt < .24))
    np.testing.assert_allclose(trace[:, 2], dt, rtol=0, atol=1.e-7)
    return dict(solves=len(solves), warm=int(trace[:, 1].sum()), returns=len(a['handover_received']))


def cohorts(a):
    parts = split(a)
    first, later, held = np.zeros((3, len(a['tick'])), dtype=bool)
    for k, _, follow, hold in intervals(a):
        first[k] = True
        later |= follow
        held |= hold
    return {name: summarize({k: v[mask] for k, v in parts.items()}, a['tick'][mask])
            for name, mask in [('first', first), ('subsequent', later), ('held', held)]}


def audit(root):
    baseline = submit.audit(root)
    folder = root/'gh22'
    files, plan = inputs(root)
    require(prime.manifest(folder/'logs/gh22.sha256') == files, 'wrong compiled inputs')
    outputs = prime.manifest(folder/'logs/gh22.outputs')
    require(set(outputs) == {'results/'+c['name']+'.npz' for c in plan}, 'wrong measured outputs')
    report = dict(public_only=True, process=process(folder), cases=[])
    for c, previous in zip(plan, baseline['cases'], strict=True):
        key = c['key']
        name = 'results/'+c['name']+'.npz'
        old, now = root/'gh21'/name, folder/name
        require(key == previous['key'] and fingerprint(now) == outputs[name]
                and fingerprint(old) == previous['sha256'], 'changed transfer archives')
        with np.load(old, allow_pickle=False) as z, np.load(now, allow_pickle=False) as current:
            prime.compare(current, z)
            for field in ('cts_probe_sha256', 'gain_events', 'gain_fields'):
                np.testing.assert_array_equal(current[field], z[field])
            pins = json.loads(str(z['pins']))
        pins['/trial/src/'+RUNNER] = files['src/'+RUNNER]
        a = load(now)
        require(a['case'] == c and str(a['study_plan_sha256']) == files['plans/gh22.json']
                and json.loads(str(a['pins'])) == pins, 'wrong trial source or plan')
        proof = str(a['measured_parity'])
        setup = float(a['measured_compile_ms'])
        require(re.fullmatch('[0-9a-f]{64}', proof) and np.isfinite(setup) and setup > 0,
                'missing compiled proof')
        if report['cases']:
            require((proof, setup) == (report['parity_digest'], report['compile_and_probe_ms']),
                    'expected one preflight per worker')
        report.update(parity_digest=proof, compile_and_probe_ms=setup)
        row = prime.metrics(a, key)
        row.update(prime.startup(a, 19, key))
        row.update(key=key, sha256=outputs[name], baseline_sha256=previous['sha256'],
                   packets=coverage(a), submissions=submit.split(a), intervals=profile(a),
                   gh21=cohorts(load(old)), gh22=cohorts(a))
        report['cases'].append(row)
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    data = audit(root)
    (root/'gh22/checks/fused-measured.json').write_text(json.dumps(data, indent=2, allow_nan=False,
                default=lambda x: x.item())+'\n')
