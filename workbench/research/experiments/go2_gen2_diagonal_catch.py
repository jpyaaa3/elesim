"""Short first hind step when the opposite forefoot needs a long recovery."""
import numpy as np


def urgent_diagonal(brake, state, forward, reach, travel):
    """Use the existing short swing only for a short, forward-moving catch.

    The horizontal part of the path occupies 68 percent of a swing. Cap
    mean travel speed over that interval at the existing 1.05 m/s setting.
    Landing still needs both measured loads and a valid support triangle.
    """
    leg = brake.leg
    if (not brake.guarded or not brake.front_capture or brake.done
            or leg not in (2, 3) or brake.step != 0
            or brake.front_ticks != 10 or brake.swing_ticks != 12):
        return False
    if (forward @ state.world_velocity[0, :2] <= .10
            or travel > .68 * brake.front_ticks * .01 * 1.05):
        return False
    fore = 3 - leg
    if reach[fore] >= brake.ref["feet"][fore, 0]:
        return False
    spans = np.linalg.norm(brake.targets[:2, :2] - state.feet[0, :2, :2], axis=1)
    return bool(spans[fore] > .10 and spans[fore] > spans[fore ^ 1] + .04)
