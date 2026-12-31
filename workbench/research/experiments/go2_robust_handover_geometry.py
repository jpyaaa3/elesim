"""Serial MPPI entry with a conservative screen for overextended foot targets.

Only the accepted CTS-to-MPPI tick uses this search. Keep the original order
of the 24 samples, 16 bisections, exact IK and both landing/end checks.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover_overlay import OverlayBench, activate, bind, development, schedule
else:
    from go2_robust_handover_overlay import OverlayBench, activate, bind, development, schedule


def study(prior):
    rows = []
    for c in development(prior):
        path = 'project' if c['path'] == 'overlap' else 'overlap'
        name = f"study-Geometry-{c['profile']}-{c['key']}-{c['seed']}-{path}"
        rows.append(dict(c, go2_overlay='reader', path=path, name=name))
    return rows


class GroundSearch:
    """Filter impossible samples without changing an admissible foot's height or location."""

    def __init__(self, workspace):
        self.native = workspace
        self.grid = np.linspace(1/24, 1., 24)
        self.neutral = [workspace.foot_position_body(i, [.1 if i in (0, 2) else -.1, .9, -1.8])
                        for i in range(4)]
        self.offset = [workspace.HIP_OFFSET_BODY[leg] for leg in workspace.ALL_LEGS]
        self.length_term = 2*workspace._LENGTH**2
        self.lateral_sq = workspace._LATERAL**2
        self.calls = self.scans = self.skipped = self.checked = 0

    def project(self, leg, target_world, base_position, base_rotation, lower, upper):
        self.calls += 1
        target = np.asarray(target_world, dtype=float).copy()
        base = np.asarray(base_position, dtype=float)
        rotation = np.asarray(base_rotation, dtype=float)
        if self.native.reachable(leg, target, base, rotation, lower, upper):
            return target, True
        # For a bent knee, the maximum reach occurs at the least negative
        # allowed calf angle. Compare squared lengths in the same hip frame
        # as native IK. The guard band leaves borderline cases to that IK.
        calf = float(upper[2])
        if not -math.pi < calf < 0.:
            return self.native.project_ground_target(leg, target, base, rotation, lower, upper)
        ceiling = self.length_term*(1.+math.cos(calf)) + self.lateral_sq + 1.e-10
        offset = self.offset[leg]
        anchor = base + rotation @ self.neutral[leg]
        anchor[2] = target[2]
        delta = anchor-target
        transform = rotation.T
        self.scans += 1

        def feasible(fraction):
            point = target+fraction*delta
            body = transform @ (point-base)
            hip = body-offset
            if hip @ hip > ceiling:
                self.skipped += 1
                return False
            self.checked += 1
            q = self.native.foot_angles_body(leg, body)
            return q is not None and (lower[0] <= q[0] <= upper[0] and
                                      lower[1] <= q[1] <= upper[1] and
                                      lower[2] <= q[2] <= upper[2])

        previous = 0.
        for fraction in self.grid:
            if feasible(fraction):
                low, high = previous, fraction
                for _ in range(16):
                    middle = (low+high)/2
                    if feasible(middle):
                        high = middle
                    else:
                        low = middle
                return target+high*delta, True
            previous = fraction
        return target, False


class GeometryBench(OverlayBench):
    def __init__(self, readers):
        from elesim_sim.robot.go2 import foot_workspace
        super().__init__(None, readers, 0.)
        self.workspace = foot_workspace
        for module in (GeometryBench, foot_workspace):
            p = Path(inspect.getfile(module)).resolve()
            self.pins[str(p)] = sha256(p.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(dict(case, path='overlap'))
        start = perf_counter()
        self.search = GroundSearch(self.workspace)
        if case['path'] == 'project':
            module = inspect.getmodule(type(self.c))
            if module.project_ground_target is not self.workspace.project_ground_target:
                raise RuntimeError('Unexpected ground search binding')
            def gate(original):
                def project(*args, **kwargs):
                    if self.stage.active(self.audit.tick):
                        return self.search.project(*args, **kwargs)
                    return original(*args, **kwargs)
                return project
            bind(self.scope, module, 'project_ground_target', gate)
        self.precompute_ms += 1000.*(perf_counter()-start)

    def extra(self, case, source):
        data = super().extra(case, source)
        search = self.search
        data.update(geometry_counts=[search.calls, search.scans, search.skipped, search.checked])
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    if any(c['path'] not in ('overlap', 'project') or c['go2_overlay'] != 'reader' for c in plan):
        raise ValueError('Only paired serial trials with the same state reader are supported')
    profile, jobs = schedule([dict(c, path='overlap') for c in plan])
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        bench = GeometryBench(activate(scope, profile))
        for trial, (c, tags) in zip(plan, jobs, strict=True):
            bench.run(dict(c, path=trial['path']), args.out/(c['name']+'.npz'),
                      tags, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
