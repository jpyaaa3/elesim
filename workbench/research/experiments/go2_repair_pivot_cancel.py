"""Optional, simulation-only protection for an automatic pivot cancelled in entry.

The pinned replay first knows the pivot ID when preparing the footprint.
Before that, Home already owns admission via entry_segment. A withdrawal
can replace the incoming segment before the controller processes the fault.
Use the admitted ID to block a retry of that turn, preserving the measured
brake and normal single-writer dispatch of the base controller.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_repair_pivot_control as repair
else:
    import go2_repair_pivot_control as repair


def guard_class(base, zero_command):
    class CancelGuard(base):
        def clear(self):
            super().clear()
            self.cancelled_entry = None

        def handoff(self, mpc, reason):
            segment = self.entry_segment
            if (reason != 'stand' and self.phase=='entry' and self.mode in ('cw','ccw')
                    and segment and not segment.startswith('teleop-') and self.pivot_segment is None):
                # The base latch checks pivot_segment. Do not look at the
                # replacement command or take control of any motors here.
                self.pivot_segment = self.cancelled_entry = segment
            super().handoff(mpc,reason)

        def drive(self, mpc, arm_home, moving):
            cancelled = self.cancelled_entry
            if cancelled is not None:
                if self.blocked is not None:
                    # Force the next controller to hold until the same scope
                    # has released its request and the stand is fault-free.
                    mpc.set_command(zero_command())
                    if (not moving and self.request in (None,'brake')
                            and mpc.locomotion_stage=='stand' and not mpc.fault_reason):
                        self.clear()
                        self.cancelled_entry = cancelled
                    return False
                if (self.phase=='idle' and self.segment==cancelled
                        and self.request in ('cw','ccw')):
                    self.blocked = cancelled
                    self.reason = 'cancelled automatic pivot replayed'
                    mpc.set_command(zero_command())
                    return False
            return super().drive(mpc,arm_home,moving)

    return CancelGuard


def automatic_pivot(robot, floor, indices, *, source=Path('/trial/d100')):
    """Explicit opt-in. The original diagnostic factory remains unchanged."""
    from elesim_sim.robot.go2.home_gait import controller, entry_steps, equations

    profile = source/'pivot_015_short.npz'
    if sha256(profile.read_bytes()).hexdigest()!=repair.SHORT_HASH:
        raise ValueError('wrong slow pivot profile')
    cls = repair.gait_class(controller.HomeGait,entry_steps.EntrySteps,equations.PivotSteps,
                            equations.STAND_Q,controller.Go2Command)
    gait = guard_class(cls,controller.Go2Command)(robot,floor,indices)
    with np.load(profile, allow_pickle=False) as z:
        gait.short = z['params']
    gait.warm_pivot()
    return gait
