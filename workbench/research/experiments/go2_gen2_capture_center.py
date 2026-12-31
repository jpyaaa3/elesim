"""Offline candidate for the first position command after a forward brake."""
import numpy as np


def curb_advance(brake, sample):
    """Keep half the neutral forefoot reach when braking on a short support.

    Move only the planned body and future footholds together. The measured
    anchors, incoming torque, swing ordering and touchdown guards stay intact.
    Never request reverse motion to recover an already exhausted margin.
    """
    if not brake.guarded or brake.attitude[1] <= np.deg2rad(6.):
        return
    loads = sample.loads[0]
    if loads[:2].min() <= 5. or loads[2:].sum() >= .4*loads.sum():
        return
    yaw = brake.attitude[2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    advance = (brake.center[:2] - brake.origin[:2]) @ axis
    if advance <= 0. or sample.world_velocity[0, :2] @ axis <= 0.:
        return
    reach = (sample.feet[0, :2, :2] - brake.origin[:2]) @ axis
    budget = max(0., float(np.min(reach - .5*brake.ref["feet"][:2, 0])))
    if advance > budget:
        delta = (advance - budget)*axis
        brake.center[:2] -= delta
        brake.targets[:, :2] -= delta
