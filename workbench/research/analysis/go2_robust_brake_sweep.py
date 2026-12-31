"""Measured sliding load during release, matched public WQ and WE brake impulses."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from ..experiments import go2_robust_brake_sweep as sweep
from ..experiments.go2_robust_reserve_cases import _hashes
from . import go2_robust_rail_contrast as baseline
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_arm_exposure import exposure


def registration(folder, stage=False):
    original = folder.parent/'ra03'
    cases = baseline.registration(original)
    require(read(original/'plans/ra03.json') == cases, 'changed public controls')
    model = folder/'plans/trained.npz'
    if stage and not model.exists():
        shutil.copyfile(original/'plans/trained.npz', model)
    result = []
    for i in (2, 5):
        for delay in sweep.DELAYS:
            for role in (('trained', 'off') if i == 2 else ('off', 'trained')):
                c, = [deepcopy(row) for row in cases if row['name'] == f'sweep-{i}--{role}']
                require(c['events'][0]['trigger'] == 'brake' and c['robust']['sha256'] == fingerprint(model),
                        'wrong impulse or model')
                c.update(name=f'brake-sweep-{i}-{delay}--{role}', reverse_sweep_delay=delay)
                event, = [e for e in c['events'] if e['type'] == 'arm']
                event.update(path='reversed_rail', tick=delay, end=delay+c['n'])
                c.update(_hashes(c))
                sweep.check(c)
                result.append(c)
    return result


def audit(folder):
    from .go2_robust_acceptance_trials import rescore, check_condition
    from .go2_robust_acceptance_contribution import contrast
    from .go2_robust_training_sensors import _check
    from .go2_robust_training_audit import replay
    plan = folder/'plans/ra04.json'
    cases = registration(folder)
    require(cases == read(plan), 'changed registration')
    with np.load(folder/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = dict(z)
    groups = []
    with sweep.active():
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            group = dict(key=a['key'], planned=sweep.check(a))
            traces = {}
            for row in (a, b):
                c = dict(row, boot=True)
                role = c['name'].split('--')[-1]
                check_condition(a, c)
                path = folder/'results'/(c['name']+'.npz')
                with np.load(path, allow_pickle=False) as z:
                    raw = traces[role] = dict(z)
                require(str(raw['plan_hash']) == fingerprint(plan), 'wrong plan')
                info = _check(raw, c, learned=True, off=role == 'off')
                error = replay(raw, c, folder/'plans/trained.npz', stand['feet'])
                motion = rescore(path, c, stand, role)
                require(motion['solver_free'] and motion['independent'], 'solver dependence')
                if role == 'off':
                    require(not raw['robust_targets'][:, 14:26].any(), 'residual leakage')
                targets = raw['arm_target']
                expected = np.stack([sweep.target(c, k) for k in range(len(targets))])
                np.testing.assert_allclose(targets, expected, rtol=0., atol=1.e-7)
                observed = exposure(raw, c) if len(targets) > c['n'] else None
                group[role] = dict(sha256=fingerprint(path), motion=motion, replay=error,
                                   measured=observed, sensors=info, arm=baseline.measured(raw),
                                   passed=motion['status']=='PASS' and not info['issues'] and
                                   observed is not None and observed['tracking'] and observed['push_after_stop'])
            group['motor'] = contrast(traces['trained'], traces['off'], role='off', shared_weights=True)
            groups.append(group)
    return dict(plan=fingerprint(plan), groups=groups)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    (folder/'checks/brake-sweep.json').write_text(json.dumps(audit(folder), indent=2,
            allow_nan=False, default=lambda v: v.item())+'\n')
