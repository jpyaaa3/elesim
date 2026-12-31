"""Synthetic CPU-only warm-up parity with a fresh Torch process on each side."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_handover_prime import jobs, prime


def test_keep_cohorts_in_separate_processes():
    plan = [dict(name=f'study-Prime-four-{key}-1214001-cold', prime_actor=False,
                 profile='four', key=key, edges=[210, 260, 310, 360], seed=1214001, n=410,
                 path='project', go2_overlay='reader', mu=1., tail=220, film=True,
                 brake=dict(mode='transfer', power=4.5) if key == 'WQ' else 'transfer')
            for key in ('WQ', 'SE')]
    assert jobs(plan)[0] == 'reader'
    for change in (dict(prime_actor=True), dict(n=420), dict(mu=.85), dict(path='overlap')):
        with pytest.raises(ValueError):
            jobs([plan[0], dict(plan[1], **change)])
    with pytest.raises(ValueError):
        jobs(plan[::-1])


def cpu_trace(primed):
    import torch
    from elesim_sim.robot.go2.home_gait import diagonal
    from elesim_sim.robot.go2.home_gait.equations import STAND_Q
    # Match the staged go2_flat_ab.build_scene CPU inference settings.
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    path = Path(diagonal.__file__).with_name('diagonal_cts.pt')
    assert sha256(path.read_bytes()).hexdigest() == (
        '3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400')
    actor = torch.jit.load(str(path), map_location='cpu').eval()
    gait = SimpleNamespace(diagonal_actor=actor, frames=np.zeros((1, 5, 45), np.float32),
                           action=np.zeros((1, 12)), cts=STAND_Q[None].copy())
    start = perf_counter()
    warm_ms = prime(actor)[0].tolist() if primed else []
    startup = (perf_counter()-start)*1000. if primed else 0.
    assert not gait.frames.any() and not gait.action.any()
    rng = np.random.default_rng(8011)
    digest, times = sha256(), []
    for k in range(64):
        sample = SimpleNamespace(
            omega=rng.normal(0., .3, (1, 3)),
            rot=Rotation.from_rotvec(rng.normal(0., .1, (1, 3))),
            q=STAND_Q[None]+rng.normal(0., .12, (1, 12)),
            dq=rng.normal(0., .25, (1, 12)))
        command = np.array([[.8 if k < 32 else -.8, 0., 0.]])
        start = perf_counter()
        diagonal.predict(gait, sample, command, False)
        times.append((perf_counter()-start)*1000.)
        for x in (gait.frames, gait.action, gait.cts):
            assert np.isfinite(x).all()
            digest.update(x.tobytes())
    print(json.dumps(dict(primed=primed, ms=times[:3], median=np.median(times),
                          warm_ms=warm_ms, startup_ms=startup, digest=digest.hexdigest())))


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='requires the CPU Torch actor')
def test_same_full_action_history_in_independent_processes():
    traces = []
    for choice in (False, True):
        run = subprocess.run([sys.executable, '-B', '-c',
                              'from workbench.tests.research.experiments.'
                              f'test_go2_robust_handover_prime import cpu_trace; cpu_trace({choice})'],
                             check=True, stdout=subprocess.PIPE, text=True)
        traces.append(json.loads(run.stdout.strip().splitlines()[-1]))
    print('CTS CPU', traces)
    assert traces[0]['digest'] == traces[1]['digest']
    assert not traces[0]['warm_ms'] and len(traces[1]['warm_ms']) == 3
