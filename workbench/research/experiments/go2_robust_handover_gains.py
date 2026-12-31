"""Single-tick leg gain writes on the public WQ/SE handover schedule.

Only two straight-line portions of the pinned research controller qualify.
Neither reads actuator gains, writes a motor target, or steps the scene before
the final pair. Damping and actual control commands always execute immediately.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover_geometry import bind
    from .go2_robust_handover_prime import PrimeBench, activate, jobs as cohort, study as prime_study
else:
    from go2_robust_handover_geometry import bind
    from go2_robust_handover_prime import PrimeBench, activate, jobs as cohort, study as prime_study


def study(prior):
    return [dict(c, name=c['name'].replace('study-Prime-', 'study-Gains-'))
            for c in prime_study(prior, primed=True)]


def jobs(plan):
    if not isinstance(plan, list) or len(plan) != 2 or any(
            not c.get('prime_actor') or not c['name'].startswith('study-Gains-') for c in plan):
        raise ValueError('expected the two public primed gain trials')
    profile, cases = cohort([dict(c, name=c['name'].replace('study-Gains-', 'study-Prime-'))
                             for c in plan])
    return profile, [(c, tag) for c, (_, tag) in zip(plan, cases, strict=True)]


class LegGains:
    """Hold only the overwritten prefix of a known KP/KV sequence.

    The last pair goes through the original setters in the original caller.
    On a refused transfer, partial sequence or exception, issue all preceding
    buffered calls in order before returning to normal failure handling.
    """
    def __init__(self, indices, tick):
        self.indices = np.asarray(indices).copy()
        if self.indices.shape != (12,) or len(np.unique(self.indices)) != 12:
            raise ValueError('expected the same twelve leg DOFs')
        self.tick = tick
        self.expected = 0
        self.calls = []
        self.events = []

    def drain(self):
        calls, self.calls = self.calls, []
        self.expected = 0
        for send, value, idx in calls:
            send(value, dofs_idx_local=idx)

    def watch(self, count):
        def wrap(original):
            def transition(*args, **kwargs):
                if self.expected or self.calls:
                    raise RuntimeError('nested gain transition')
                self.expected = count
                try:
                    return original(*args, **kwargs)
                finally:
                    self.drain()
            return transition
        return wrap

    def setter(self, kv):
        def wrap(send):
            def apply(*args, **kw):
                if not self.expected:
                    return send(*args, **kw)
                if len(args) != 1 or tuple(kw) != ('dofs_idx_local',):
                    self.drain()
                    return send(*args, **kw)
                value, dofs_idx_local = args[0], kw['dofs_idx_local']
                n = len(self.calls)
                if (n % 2 != kv or not np.array_equal(dofs_idx_local, self.indices)
                        or not isinstance(value, np.ndarray) or value.shape != (12,)
                        or not np.isfinite(value).all() or (value < 0.).any()):
                    self.drain()
                    return send(value, dofs_idx_local=dofs_idx_local)
                if n >= self.expected-2:
                    send(value, dofs_idx_local=dofs_idx_local)
                    if kv:
                        self.events.append((self.tick(), self.expected, 2))
                        self.calls.clear()
                        self.expected = 0
                        return
                    # If the final KV write fails, replay the earlier prefix
                    # and this successful KP in order before propagating.
                self.calls.append((send, value.copy(), list(dofs_idx_local)))
            return apply
        return wrap

    def attach(self, scope, robot, transfer_type, release):
        for kv, name in enumerate(('set_dofs_kp', 'set_dofs_kv')):
            bind(scope, robot, name, self.setter(kv))
        bind(scope, transfer_type, 'enter', self.watch(6))
        bind(scope, release, 'begin', self.watch(4))


class GainBench(PrimeBench):
    def __init__(self, readers):
        super().__init__(readers, True)
        # Fail closed if an intervening actuator operation could have changed.
        from elesim_sim.robot.go2.home_gait import controller, diagonal, transfer
        for module, digest in (
                (type(self.c), 'fac6ad82f7baa29a166ee641a29ae74e929465ab7d0defc2a47cfb4a32bfa2aa'),
                (self.control, '685f3d35754d642afc05cb9cccd66972d03f4510a14d3aada6b6574896ea00d6'),
                (controller, '08a1dcd5e50ff425c22fad15056811e2f1e541e677a3419619b6ca4de53bbfdd'),
                (diagonal, 'd782b14d0b3e17d83f2ed57f88c0ed8927b30380479c7482b065a6717fe12e66'),
                (transfer, '4c5b2f69a6926e604a41c040442f1d0589f8e230782cf556f160b975f388f2ca')):
            if self.pins[str(Path(inspect.getfile(module)).resolve())] != digest:
                raise RuntimeError('gain path source changed')
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(case)
        start = perf_counter()
        if (self.robot is not self.c._entity or self.robot is not self.gait.robot
                or not np.array_equal(self.gait.indices, self.c._leg_dof_idxs)
                or self.gait.style != 'loaded'):
            raise RuntimeError('unexpected leg writer or transfer')
        self.gains = LegGains(self.gait.indices, lambda: self.audit.tick)
        self.gains.attach(self.scope, self.robot, self.control.SupportedTransfer, self.driver.release)
        self.precompute_ms += 1.e3*(perf_counter()-start)

    def extra(self, case, source):
        out = super().extra(case, source)
        out['gain_fields'] = ('tick', 'requested', 'delivered')
        out['gain_events'] = np.asarray(self.gains.events, dtype=int).reshape(-1, 3)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    profile, cases = jobs(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        bench = GainBench(activate(scope, profile))
        for case, tags in cases:
            bench.run(case, args.out/(case['name']+'.npz'), tags, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
