"""Public GH20. Forecast the bounded current command at the MPPI reference time."""
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover_geometry import bind
    from .go2_robust_handover_prime import PrimeBench, activate, jobs, study as base
else:
    from go2_robust_handover_geometry import bind
    from go2_robust_handover_prime import PrimeBench, activate, jobs, study as base


def study(prior):
    return [dict(c, name=c['name'].replace('study-Prime-', 'study-Yaw-'))
            for c in base(prior, primed=False)]


def paired(plan):
    original = [dict(c, name=c['name'].replace('study-Yaw-', 'study-Prime-')) for c in plan]
    if any(not c['name'].startswith('study-Yaw-') or c['prime_actor'] for c in plan):
        raise ValueError('expected two cold yaw trials')
    profile, tags = jobs(original)
    return profile, [(c, t) for c, (_, t) in zip(plan, tags, strict=True)]


def forecast(c, sample, tick, records):
    if (not hasattr(sample, 'desired_rpy') or c._contact_gait.blocked
            or c._walking_recovery or c._settling or c._brake_step is not None
            or getattr(c._contact_gait, 'posture_hold', False)):
        return sample
    shape = c._command_shaper
    now, target = shape.current, shape.target
    # Only during a yaw change at attained longitudinal command. No lookahead
    # into the command schedule, no change to the command shaper or foot gates.
    if (not target.vx or now.vx != target.vx or now.vy or target.vy
            or now.yaw_rate == target.yaw_rate or c._cmd != now
            or sample.desired_angular_velocity_body[2] != now.yaw_rate):
        return sample
    horizon = .5*c._solver.horizon*c._solver.dt
    if abs(sample.desired_rpy[2]-sample.rpy[2]-horizon*now.yaw_rate) > 1.e-10:
        return sample
    delta = float(shape.preview_yaw_displacement([horizon])[0])
    rate = shape.preview(horizon).yaw_rate
    rpy, omega = sample.desired_rpy.copy(), sample.desired_angular_velocity_body.copy()
    rpy[2] = sample.rpy[2]+delta
    omega[2] = rate
    records.append((tick, now.yaw_rate, target.yaw_rate, horizon, shape.yaw_accel_radps2, delta, rate))
    return replace(sample, desired_rpy=rpy, desired_angular_velocity_body=omega)


class YawBench(PrimeBench):
    def __init__(self, readers):
        super().__init__(readers, False)
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(case)
        start = perf_counter()
        self.records = []

        def watch(original):
            def update(*args, **kwargs):
                result = original(*args, **kwargs)
                new = forecast(self.c, result[0], self.audit.tick, self.records)
                return (new, *result[1:]) if new is not result[0] else result
            return update
        bind(self.scope, self.c, '_sample', watch)
        self.precompute_ms += 1000*(perf_counter()-start)

    def extra(self, case, source):
        return dict(super().extra(case, source), yaw_preview=np.asarray(self.records,float).reshape(-1,7))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    profile, cases = paired(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        bench = YawBench(activate(scope, profile))
        for c, tags in cases:
            bench.run(c, args.out/(c['name']+'.npz'), tags, sha256(raw).hexdigest())
