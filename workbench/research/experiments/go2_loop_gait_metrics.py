"""Measure clearance, physical contacts and yaw cancellation in the Go2 gait loop."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

LEG_PARTS = ('hip', 'thigh', 'calf', 'calflower', 'calflower1', 'foot')
MAX_CYCLE_NET_DEG = .25
MAX_BOUNDARY_DRIFT_DEG = 1.


class FloorClearance:
    """Evaluate the lower surface of the URDF collision shapes in world coordinates."""

    def __init__(self, urdf, link_names, legs=('FL', 'FR')):
        urdf = Path(urdf)
        by_name = {link.get('name'): link for link in ET.parse(urdf).findall('link')}
        names = [f'{leg}_{part}' for leg in legs for part in LEG_PARTS]
        self.indices = tuple(list(link_names).index(name) for name in names)
        self.leg_count = len(legs)
        origin_xyz, origin_rot, box, cylinder_radius, half_length, sphere_radius = [], [], [], [], [], []
        for name in names:
            [collision] = by_name[name].findall('collision')
            origin = collision.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
            origin_xyz.append(xyz)
            origin_rot.append(Rotation.from_euler('xyz', rpy).as_matrix())
            [geometry] = collision.find('geometry')
            if geometry.tag not in ('box', 'cylinder', 'sphere'):
                raise ValueError(f'{name}: unsupported collision shape {geometry.tag}')
            box.append(np.fromstring(geometry.get('size', '0 0 0'), sep=' ') / 2)
            cylinder_radius.append(float(geometry.get('radius')) if geometry.tag == 'cylinder' else 0.)
            half_length.append(float(geometry.get('length', 0.)) / 2)
            sphere_radius.append(float(geometry.get('radius')) if geometry.tag == 'sphere' else 0.)
        self.origin_xyz = np.array(origin_xyz)
        self.origin_rot = np.array(origin_rot)
        self.box_half_size = np.array(box)
        self.cylinder_radius = np.array(cylinder_radius)
        self.half_length = np.array(half_length)
        self.sphere_radius = np.array(sphere_radius)

    def measure(self, positions, quats, *, knee_metrics=False):
        """Return each selected leg's gap above max(z=0, sole) and its floor clearance.

        Positions and scalar-first quaternions must already be selected in
        `indices` order. Leading batch or time dimensions are preserved. With
        knee_metrics, also return the knee pivot's height above its own sole
        and above the flat floor at z=0, in that order.
        """
        w, x, y, z = np.moveaxis(quats, -1, 0)
        z_row = np.stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), axis=-1)
        center = positions[..., 2] + np.sum(z_row * self.origin_xyz, axis=-1)
        shape_z_row = np.einsum('...ni,nij->...nj', z_row, self.origin_rot)
        axial = abs(shape_z_row[..., 2])
        # A cylinder's support combines its axial extent and the projection of
        # its radial disc. Box half extents project independently.
        extent = (
            np.sum(abs(shape_z_row) * self.box_half_size, axis=-1)
            + self.half_length * axial
            + self.cylinder_radius * np.sqrt(np.maximum(0., 1. - axial**2))
            + self.sphere_radius
        )
        lower = (center - extent).reshape(*center.shape[:-1], self.leg_count, len(LEG_PARTS))
        shaft = lower[..., :-1].min(axis=-1)
        sole = lower[..., -1]
        if knee_metrics:
            # In the Go2 URDF the calf link origin is the revolute knee pivot.
            knee = positions[..., LEG_PARTS.index('calf')::len(LEG_PARTS), 2]
            return shaft - np.maximum(0., sole), shaft, knee - sole, knee
        return shaft - np.maximum(0., sole), shaft


class FloorProbe:
    """Read geometry and unfiltered non-foot floor contacts from a Genesis Plant."""

    def __init__(self, plant, legs=('FL', 'FR')):
        import go2_flat_ab as ab

        self.robot = plant.robot
        self.floor = plant.scene.entities[0]
        names = [link.name for link in self.robot.links]
        self.clearance = FloorClearance(ab.MODEL / 'robot.physics.urdf', names, legs)
        self.local_indices = list(self.clearance.indices)
        self.foot_ids = [foot.idx for foot in plant.feet]
        self.first_link = self.robot.links[0].idx
        self.link_count = len(names)
        if [link.idx for link in self.robot.links] != list(
            range(self.first_link, self.first_link + self.link_count)
        ):
            raise ValueError('Expected contiguous Genesis link indices for the Go2')

    def geometry(self, *, knee_metrics=False):
        pos = self.robot.get_links_pos(links_idx_local=self.local_indices).cpu().numpy()
        quat = self.robot.get_links_quat(links_idx_local=self.local_indices).cpu().numpy()
        return self.clearance.measure(pos, quat, knee_metrics=knee_metrics)

    def contacts(self):
        """Return non-foot contact point count and largest per-link normal force."""
        import torch

        raw = self.robot.get_contacts(with_entity=self.floor, is_padded=True)
        link_a, link_b, valid = (raw[key] for key in ('link_a', 'link_b', 'valid_mask'))
        starts, stops = self.first_link, self.first_link + self.link_count
        a_in_robot = (starts <= link_a) & (link_a < stops)
        robot_links = torch.where(a_in_robot, link_a, link_b)
        mask = valid & (starts <= robot_links) & (robot_links < stops)
        for foot in self.foot_ids:
            mask = mask & (robot_links != foot)
        force = raw['force_a'][..., 2].abs()
        indices = torch.where(mask, robot_links - starts, self.link_count).long()
        per_link = force.new_zeros((force.shape[0], self.link_count + 1))
        per_link.scatter_add_(1, indices, torch.where(mask, force, 0.))
        counts, peak = torch.stack((mask.sum(1), per_link[:, :-1].amax(1))).cpu().numpy()
        return counts.astype(np.int32), peak


def cycle_yaw(state, heading, period=24):
    """Return half-cycle changes, whole-cycle changes, mean and peak yaw in degrees."""
    steps = len(state) - 1
    if period % 2 or period < 2 or steps % period:
        raise ValueError('Yaw analysis requires complete cycles of even length')
    w, x, y, z = np.moveaxis(state[..., 3:7], -1, 0)
    angle = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    initial = np.arctan2(np.sin(angle[0] - heading), np.cos(angle[0] - heading))
    relative = np.degrees(np.unwrap(angle, axis=0) - angle[0] + initial)
    profile = relative[1:].reshape(steps // period, period, *relative.shape[1:])
    half = np.diff(relative[::period // 2], axis=0)
    return half, np.diff(relative[::period], axis=0), profile.mean(1), abs(profile).max(1)


def within_yaw_limits(max_step_deg, max_drift_deg):
    return ((np.abs(max_step_deg) <= MAX_CYCLE_NET_DEG)
            & (np.abs(max_drift_deg) <= MAX_BOUNDARY_DRIFT_DEG))


def yaw_gate(net_deg, completed_cycles):
    """Check every completed full stride and its accumulated turn since the first pose."""
    net = np.asarray(net_deg, dtype=float)
    done = np.asarray(completed_cycles)
    if net.ndim < 1 or not len(net) or done.shape != net.shape[1:]:
        raise ValueError('Expected cycle-first yaw deltas and one completion count per rollout')
    complete = np.arange(1, len(net)+1).reshape((-1,) + (1,)*done.ndim) <= done
    valid_net = np.where(complete, net, 0.)
    max_step = np.max(abs(valid_net), axis=0)
    max_drift = np.max(abs(np.cumsum(valid_net, axis=0)), axis=0)
    passed = (done == len(net)) & within_yaw_limits(max_step, max_drift)
    return max_step, max_drift, passed
