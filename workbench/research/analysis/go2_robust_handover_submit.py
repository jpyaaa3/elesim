"""GH21 observer parity, asynchronous request clocks and real owner ticks."""
from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_robust_handover_submit import FIELDS
from . import go2_robust_handover_prime as prime
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_repair_transfer import load

RUNNER = 'go2_robust_handover_submit.py'
BASE = {'SE': 'ff93e343be9ef80ec8cd7d2a9023792e1fe2c3e569bd6b5c302674447f61bb55',
        'WQ': '57635b168bfb309fd419a38baea44f28a1126c3cefbafff0e19600394586e3b8'}


def process(folder):
    logs = folder/'logs'
    start, end = [line.split() for line in (logs/'queue').read_text().splitlines()]
    require(start[:2] == ['START', 'gh21'] and start[3:] == [RUNNER, '--plan',
            '/trial/plans/gh21.json', '--out', '/out'] and end[:3] == ['END', 'gh21', '0'],
            'unexpected GH21 worker')
    seconds = (datetime.fromisoformat(end[3])-datetime.fromisoformat(start[2])).total_seconds()
    log = (logs/'gh21.log').read_text()
    require(seconds > 0 and prime.IMAGE+' '+prime.GPU in log and prime.GPU+', NVIDIA RTX A6000' in log
            and 'batch_scorer=cuda_sm86 visible_gpus=1 samples=4096 iterations=4' in log
            and 'backend=jax_mppi solve_hz=50 torque_hz=100.0' in log
            and log.count('CTS_STARTUP ') == 1 and 'CTS_STARTUP True ' in log,
            'wrong process clock, device or startup')
    return dict(start=start[2], end=end[3], seconds=seconds, gpu=prime.GPU, image=prime.IMAGE)


def inputs(root):
    folder = root/'gh21'
    files = prime.manifest(root/'gh19/logs/gh19.sha256')
    files['plans/gh21.json'] = files.pop('plans/gh19.json')
    files['src/'+RUNNER] = fingerprint(Path(__file__).parents[1]/'experiments'/RUNNER)
    for name, digest in files.items():
        path = folder/name
        require(path.resolve() == path.absolute() and fingerprint(path) == digest, 'changed input '+name)
    plan = read(folder/'plans/gh21.json')
    prime.gains.jobs(plan)
    return files, plan


def split(a):
    np.testing.assert_array_equal(a['submit_fields'], FIELDS)
    data = a['submit_trace']
    require(data.shape == (2, 4) and np.isfinite(data).all() and np.all(data[:, 1:] > 0),
            'missing measured clock')
    np.testing.assert_array_equal(data[:, 0], a['handover_received'])
    result = []
    for tick, wrapper, copy, convert in data:
        k = int(tick)
        spans = dict(zip(a['overlay_fields'], a['overlay_ms'][k], strict=True))
        inner, total = spans['optimizer'], spans['solver_impl']
        require(0 < inner <= wrapper and wrapper+copy <= total <= spans['dispatch_work']
                and convert <= spans['receipt'] and spans['host_overlap'] == 0,
                'timing spans do not nest')
        result.append(dict(tick=k, optimizer_ms=inner, wrapper_ms=wrapper, copy_request_ms=copy,
                           array_ms=convert, implementation_other_ms=total-wrapper-copy,
                           dispatch_ms=spans['dispatch_work'], receipt_ms=spans['receipt'],
                           control_ms=a['control'][k], physics_ms=a['t']['physics'][k],
                           total_ms=a['tick'][k]))
    return result


def audit(root):
    folder = root/'gh21'
    files, plan = inputs(root)
    require(prime.manifest(folder/'logs/gh21.sha256') == files, 'changed worker manifest')
    hashes = prime.manifest(folder/'logs/gh21.outputs')
    require(set(hashes) == {'results/'+c['name']+'.npz' for c in plan}, 'unexpected outputs')
    report = dict(public_only=True, process=process(folder), cases=[])
    for case in plan:
        key = case['key']
        name = 'results/'+case['name']+'.npz'
        before, now = root/'gh19'/name, folder/name
        require(fingerprint(before) == BASE[key] and fingerprint(now) == hashes[name],
                'changed measured archives')
        with np.load(before, allow_pickle=False) as old, np.load(now, allow_pickle=False) as new:
            prime.compare(new, old)
            for field in ('gain_fields', 'gain_events', 'cts_probe_sha256'):
                np.testing.assert_array_equal(new[field], old[field])
            pins = prime.expected_pins(folder, 19, json.loads(str(old['pins'])))
        pins['/trial/src/'+RUNNER] = files['src/'+RUNNER]
        a = load(now)
        require(a['case'] == case and str(a['study_plan_sha256']) == files['plans/gh21.json']
                and json.loads(str(a['pins'])) == pins, 'unregistered run')
        record = prime.metrics(a, key)
        record.update(prime.startup(a, 19, key))
        record.update(key=key, baseline_sha256=BASE[key], sha256=hashes[name], submissions=split(a))
        report['cases'].append(record)
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    report = audit(root)
    (root/'gh21/checks/submit.json').write_text(json.dumps(report, indent=2,
                default=lambda v: v.item(), allow_nan=False)+'\n')
