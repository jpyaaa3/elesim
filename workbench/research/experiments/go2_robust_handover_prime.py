"""Isolate first-call CTS CPU costs on the original public transfer schedule.

Each invocation starts a fresh process. The probe shares only the frozen
actor. It owns no controller, simulated entities, observation history,
action history, timing meter, command sequence or output channel.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover_geometry import GeometryBench, activate, schedule, study as geometry
else:
    from go2_robust_handover_geometry import GeometryBench, activate, schedule, study as geometry


def study(prior, *, primed):
    """Cold and primed cohorts must never share a process or JIT cache."""
    if not isinstance(primed, bool):
        raise ValueError('expected an explicit cold or primed cohort')
    suffix = 'primed' if primed else 'cold'
    return [dict(c, prime_actor=primed,
                 name=f"study-Prime-{c['profile']}-{c['key']}-{c['seed']}-{suffix}")
            for c in geometry(prior) if c['path'] == 'project']


def jobs(plan):
    if not isinstance(plan, list) or len(plan) != 2:
        raise ValueError('expected one warm-up choice and two public cases')
    primed = plan[0].get('prime_actor')
    if not isinstance(primed, bool):
        raise ValueError('explicit warm-up choice required')
    suffix = 'primed' if primed else 'cold'
    for c, key in zip(plan, ('WQ', 'SE'), strict=True):
        if (c['key'] != key or c.get('prime_actor') is not primed
                or c['name'] != f'study-Prime-four-{key}-1214001-{suffix}'
                or c['path'] != 'project' or c['go2_overlay'] != 'reader'
                or c['profile'] != 'four' or c['edges'] != [210, 260, 310, 360]
                or c['seed'] != 1214001 or c['n'] != 410 or c['tail'] != 220
                or c['mu'] != 1. or c['film'] is not True or 'evidence' in c
                or c['brake'] != (dict(mode='transfer', power=4.5) if key == 'WQ' else 'transfer')):
            raise ValueError('keep the pre-existing public cases in separate processes')
    return schedule([dict(c, path='overlap') for c in plan])


def prime(actor):
    """Warm both CPU modules on the actual batch and history layout."""
    import torch
    if actor.training or any(t.device.type != 'cpu' for t in actor.parameters()):
        raise ValueError('expected the frozen CPU CTS actor')
    timings, outputs = [], []
    # Dynamic compilation and profiling affect both of the first two calls.
    # Fresh tensors for each call. No measured data or output cache.
    with torch.inference_mode():
        for _ in range(3):
            started = perf_counter()
            h = torch.from_numpy(np.zeros((1, 5, 45), dtype=np.float32))
            latent = actor.student_encoder(h.flatten(1))
            action = actor.actor(torch.cat((latent, h[:, -1]), dim=1)).numpy()
            timings.append(1.e3*(perf_counter()-started))
            if action.shape != (1, 12) or not np.isfinite(action).all():
                raise ValueError('invalid CPU actor probe')
            outputs.append(sha256(action.tobytes()).hexdigest())
    return np.asarray(timings), np.asarray(outputs, dtype='<U64')


class PrimeBench(GeometryBench):
    def __init__(self, readers, primed):
        super().__init__(readers)
        script = Path(__file__).resolve()
        self.pins[str(script)] = sha256(script.read_bytes()).hexdigest()
        self.primed = primed
        self.actor = self.gait.diagonal_actor
        self.probe_ms, self.digests = np.empty(0), np.empty(0, dtype='<U64')
        self.setup_prime_ms = 0.
        if primed:
            start = perf_counter()
            self.probe_ms, self.digests = prime(self.actor)
            self.setup_prime_ms = 1.e3*(perf_counter()-start)
        print('CTS_STARTUP', primed, self.setup_prime_ms, self.probe_ms.tolist(), flush=True)

    def extra(self, case, source):
        out = super().extra(case, source)
        if self.actor is not self.gait.diagonal_actor or case['prime_actor'] is not self.primed:
            raise RuntimeError('changed actor or startup cohort')
        # A single process preparation, reported once with its first case.
        first = case['key'] == 'WQ'
        out.update(cts_process_first=first, cts_primed=self.primed,
                   cts_startup_ms=self.setup_prime_ms if first else 0.,
                   cts_probe_ms=self.probe_ms if first else self.probe_ms[:0],
                   cts_probe_sha256=self.digests if first else self.digests[:0])
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    profile, cases = jobs(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        bench = PrimeBench(activate(scope, profile), plan[0]['prime_actor'])
        for c, tags in cases:
            bench.run(dict(c, path='project'), args.out/(c['name']+'.npz'),
                      tags, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
