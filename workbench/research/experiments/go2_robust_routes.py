"""Choose the fixed CTS supports from the live operator and sensor history."""
from __future__ import annotations

from collections import deque

import numpy as np

if __package__:
    from .go2_repair_routes import D0_X
else:
    from go2_repair_routes import D0_X


class CommandHistory:
    """Shared by the trained policy and every learned-output ablation."""

    def __init__(self, home):
        self.home = bool(home)
        self.ages = deque(maxlen=48)
        self.gain = np.ones(3)
        self.last = np.zeros(3)
        self.turn_change = False
        self.log = []

    def update(self, k, command, stamp):
        if len(self.log) != k or not 0 <= k-stamp <= 2:
            raise ValueError('Unordered command or unusable sensor stamp')
        self.ages.append(k-stamp)
        x, y, yaw = command
        if x or y or yaw:
            if self.log and not self.log[-1][2]:
                self.turn_change = False
            elif self.last[0] > 0 and x > 0 and not y and not self.last[1]:
                self.turn_change |= bool(self.last[2] != yaw)
            else:
                self.turn_change = False
            if x or y:
                direction = ('W' if x > 0 else 'S') if x else ('A' if y > 0 else 'D')
                self.gain = np.array([1.1, 1.1, D0_X[direction]])
            else:
                self.gain = np.ones(3)
            self.last = np.array(command, copy=True)
        self.log.append((k, stamp, int(bool(x or y or yaw)), int(self.turn_change),
                         int(self.delayed_stop), *self.gain))
        return self.gain

    @property
    def delayed_stop(self):
        return not self.home and any(age == 2 for age in self.ages)

    def forward(self, base):
        """Choose on the first zero request. Never read the release schedule."""
        x, y, yaw = self.last
        if x <= 0:
            raise ValueError('Expected a forward stop')
        if y and yaw:
            return dict(base, three_axis='receive')
        if self.turn_change and not y and not self.delayed_stop:
            return dict(base, transition_finish=True)
        return base


class LandingLoads:
    """A veto on a proposed lift, shared by both sides of the RL comparison.

    A touchdown spike and its decaying tail can both exceed 5 N. Extrapolate
    only a decline, only to the present servo tick. A forecast never certifies
    ground contact. No future samples or simulated ground truth are used.
    """

    def __init__(self, *, impact_decay=False):
        self.impact_decay = impact_decay
        self.k = self.stamp = self.prior_stamp = -1
        self.loads = self.prior = None
        self.log = []

    def observe(self, k, stamp, loads):
        p = np.asarray(loads, dtype=float)
        if (k < 0 or k <= self.k or not max(0, k-2) <= stamp <= k or stamp < self.stamp
                or p.shape != (4,) or not np.isfinite(p).all()):
            raise ValueError('Invalid landing sample or timestamp')
        self.fresh = stamp != self.stamp
        if self.fresh:
            self.prior_stamp, self.prior = self.stamp, self.loads
            self.stamp, self.loads = stamp, p.copy()
        elif not np.array_equal(self.loads, p):
            raise ValueError('Contact readings changed at the same capture time')
        self.k = k

    def allow(self, done, leg, step):
        # A new leg is selected with zero swing weight. Recheck when
        # the first nonzero swing would actually withdraw the preload.
        if not done or step > 1:
            return True
        if self.prior is None or leg in done:
            raise ValueError('Missing landing history or invalid lift')
        now = self.loads[done]
        before = self.prior[done]
        horizon = (self.k-self.stamp)/(self.stamp-self.prior_stamp)
        if self.impact_decay:
            # Dissipating impacts often lose half their load on the first
            # sample. Project a retained fraction, never a growing force.
            retained = np.clip(now / np.maximum(before, 1.e-9), 0., 1.)
            lower = np.maximum(now, 0.) * retained**horizon
        else:
            lower = np.maximum(0., now + horizon*np.minimum(0., now-before))
        # Step zero chooses the toe but still has zero swing weight.
        # An impact can decay rapidly and then level out. Use the newest
        # slope at step one before committing, without a fixed extra wait.
        # Step zero is still a planted pose. Its fresh measurement counts
        # as the first sample of the pair checked before the actual swing.
        waiting = self.impact_decay and step == 0
        approved = (self.fresh and np.min(np.delete(self.loads, leg)) > 5.
                    and (waiting or before.min() > 5.) and (step == 0 or lower.min() > 5.))
        self.log.append((self.k, self.stamp, self.prior_stamp, leg, step, sum(1 << i for i in done),
                         int(self.fresh), int(approved), before.min(), now.min(), lower.min()))
        return bool(approved)


def fixed_support(case):
    """Construct the same causal fixed support on every ordinary D2 path."""
    if (case.get('path') != 'D2' or not case.get('event_stop')
            or case.get('correction') or case.get('suite') == 'R'):
        raise ValueError('Expected the unmodified compound walking controller')
    forbidden = ('observation_lead', 'timed_settle', 'arm_settle', 'floor_return',
                 'lateral_support', 'mirror_slow', 'command_history', 'guarded_landing')
    if (any(k in case for k in forbidden) or
            any(k in case['event_stop'] for k in ('three_axis', 'transition_finish'))):
        raise ValueError('Conflicting earlier development overlay')
    return dict(case, command_history=True, mirror_slow=True, guarded_landing=True, impact_decay=True,
                joint_response=dict(case['joint_response'], reverse_pivot='history'))
