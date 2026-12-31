"""Experimental landing adjustment for a braking trunk ahead of its foot plan."""
import numpy as np
from scipy.spatial.transform import Rotation


def catch_center(brake, sample):
    """Move the third (hind) target once, after the first diagonal has landed.

    The original world targets were chosen on entry to position control.
    Their forward error can exceed the span correction by the third swing.
    Split that error between the hind catch and the subsequent trunk return.
    The last forefoot retains its original destination. The lift decision
    and all pressure checks belong to the original controller.
    """
    leg = brake.leg
    if (leg not in (2, 3) or brake.step or not brake.guarded
            or not getattr(brake, "planted_brake", False)
            or not getattr(brake, "span_chosen", False)
            or brake.done != [leg ^ 1, leg - 2] or hasattr(brake, "catch_offset")):
        return
    ids = [leg, 3-leg]
    loads = sample.loads[0, [j for j in range(4) if j != leg]]
    if not (loads > 5.).all():
        return
    yaw = brake.attitude[2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    # A standard diagonal need not be centred on the base, especially with
    # a payload. Subtract its calibrated, level reference before projection.
    ref = Rotation.from_euler("xyz", brake.level).apply(brake.ref["feet"][ids])
    nominal = ref[:, :2].mean(axis=0) @ axis
    actual = (brake.targets[ids, :2].mean(axis=0) - sample.pos[0, :2]) @ axis
    # Preserve a 10 mm deadband and the existing horizontal swing budget.
    request = min(.030, .5*max(0., nominal-actual-.010))
    if request == 0. or sample.world_velocity[0, :2] @ axis <= 0.:
        return
    travel = np.linalg.norm(brake.targets[leg, :2] - brake.lift[:2])
    shift = min(request, .0068*1.05*brake.swing_ticks-travel)
    if shift > 0.:
        brake.catch_offset = shift*axis
        brake.targets[leg, :2] += brake.catch_offset
