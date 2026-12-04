"""Joint-space return candidates for mobile scans and the operator Home button."""
from itertools import permutations

import numpy as np


def retracted_return_paths(current, goal, retract_limit):
    if goal[0] < current[0] - 1e-9:
        before = current.copy()
        before[0] = goal[0]
        yield 'retract_first', [before, goal]
    linear = min(current[0], goal[0], retract_limit)
    if linear < max(current[0], goal[0]) - 1e-9:
        before, after = current.copy(), goal.copy()
        before[0] = after[0] = linear
        yield 'retract_transform_extend', [before, after, goal]


def plan_home_detour(guard, start, goal, world, body, previous):
    """Yield after each certificate so DDS can process feedback between checks."""
    def candidates():
        # A single unsynchronised target covers an entire joint-space box.
        # Measured waypoints can safely narrow that box around the diagonal,
        # allowing the motors to travel together instead of in series.
        delta = abs(goal-start)
        if np.count_nonzero(delta > guard.geometry.arm.uncertainty) > 1:
            span = 8 * guard.geometry.arm.uncertainty
            count = int(np.ceil(np.max(delta/span)))
            if 1 < count <= 32:
                yield np.linspace(start, goal, count+1)[1:]
        limit = guard.bounds[0, 0] + guard.geometry.arm.uncertainty[0]
        for _, path in retracted_return_paths(start, goal, limit):
            yield path
        # Uncoordinated axes can sweep an unsafe configuration even with the
        # slide retracted. Try ordering their changes instead.
        for order in permutations(np.flatnonzero(abs(start-goal) > 1e-9)):
            q = start.copy()
            path = []
            for axis in order:
                q = q.copy()
                q[axis] = goal[axis]
                path.append(q)
            yield path

    checked = {}
    for path in candidates():
        a = start
        steps = []
        for b in path:
            if np.array_equal(a, b):
                continue
            key = (tuple(a), tuple(b), not steps)
            if key not in checked:
                try:
                    guard.require_path(a, b, world, body, previous=previous if not steps else None)
                    checked[key] = True
                except ValueError:
                    checked[key] = False
                yield None
            if not checked[key]:
                break
            steps.append(b)
            a = b
        else:
            if steps:
                yield steps
                return
