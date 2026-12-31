"""Follow the floor normal when a late rear swing runs out of height correction."""
import numpy as np


def floor_reach(brake, sample, stance, measured, delta):
    """Add only the missing vertical distance, retaining the original contact gate."""
    if not brake.guarded:
        return delta
    leg = getattr(brake, "floor_leg", None)
    loads = sample.loads[0]
    if leg is None:
        leg = brake.leg
        if (leg not in (2, 3) or len(brake.done) != 2 or leg in brake.done
                or brake.step < brake.swing_ticks+2 or loads[leg] > 5.
                or not np.all(loads[:2] > 5.) or delta[leg, 2] > -.05):
            return delta
        toes = sample.feet[0, :, 2]
        if toes[leg] - max(toes[:2]) < .005:
            return delta
    elif leg != brake.leg and leg not in brake.done:
        return delta
    # The nominal body-frame clip may leave the target above the ground
    # when the base pitches. Never lower the tip past its world target.
    up = sample.rot[0].apply([0., 0., 1.])
    missing = float((stance[leg]+delta[leg]-measured[leg]) @ up)
    if not np.isfinite(missing):
        raise ValueError("nonfinite rear floor error")
    previous = getattr(brake, "floor_extra", 0.)
    seeking = (leg == brake.leg and len(brake.done) == 2 and loads[leg] <= 5.)
    extent = previous+.003 if seeking else max(0., previous-.002)
    extra = min(.020, max(0., missing), extent)
    if extra == 0.:
        brake.floor_extra = 0.
        return delta
    brake.floor_leg = leg
    brake.floor_extra = extra
    result = delta.copy()
    result[leg] -= extra*up
    return result
