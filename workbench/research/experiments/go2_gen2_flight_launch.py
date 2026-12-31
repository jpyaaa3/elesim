"""Sensor checks for an already airborne diagonal during a forward turn."""
import numpy as np


def just_lifted(state, fore):
    """The opposite diagonal supplies a local floor reference during the turn."""
    supporting = [fore ^ 1, (3-fore) ^ 1]
    ground = state.feet[0, supporting, 2].mean()
    return (state.feet[0, fore, 2] <= ground + .004
            and abs(state.omega[0, 2]) > .25)


def forefoot_ready(state, fore, neutral_reach):
    """Stop preserving the outgoing command as soon as the toe bears or reaches."""
    yaw = state.rpy[0, 2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    reach = (state.feet[0, fore, :2]-state.pos[0, :2]) @ forward
    return state.loads[0, fore] > 5. or reach >= neutral_reach
