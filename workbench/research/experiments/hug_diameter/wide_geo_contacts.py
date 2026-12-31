"""Independent contact and rigid-transport diagnostics from the ZED Mini URDF.

Solver coordinates are (-lateral, forward) at -90° roll. Calculations below
use (lateral, forward), with node0 at the origin. Lengths are millimetres.
"""
from itertools import combinations
import json

import numpy as np
from scipy.spatial import ConvexHull

from elesim_sim.simulation.contact_metrics import assembly_contact_pairs
from workbench.research.experiments.hug_interpolation.configure import asset_digest

from . import geometry as g
from .physics import projected_gap
from .roll_clearance import Assembly


def _perp(u):
    return u[..., ::-1] * [-1., 1.]


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def contact_pair(rows, diameter):
    """Return points and inward cylinder normals for both mapper contacts.

    The shank's tangent runs from -38.627811 to +89 along node9 and the
    gripper. At tip or heel, the true 2D normal radiates from the corner.
    """
    q = np.deg2rad(np.asarray([r['q_deg'] for r in rows]))
    offsets = np.asarray([0., g.MANIFEST['solver_origin_offset_mm']])
    c = (np.asarray([r['xy_mm'] for r in rows]) - offsets) * [-1., 1.]
    angles = np.cumsum(np.repeat(q / 5, 5, axis=1), axis=1)
    axial = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    origins = np.concatenate((np.zeros((len(rows), 1, 2)), 50 * np.cumsum(_perp(axial), 1)), 1)
    k = 25 / np.tan(q[:, 0] / 10)
    radius = diameter / 2
    n1 = (c + np.column_stack((k, np.full(len(k), 25.)))) / (k + radius + 35)[:, None]
    n = axial[:, -1]
    tangent = _perp(n)
    terminal = origins[:, -1]
    s = np.clip(_dot(c - terminal, tangent), -38.627811, 89.)
    n2 = (c - (terminal + 35.46 * n + s[:, None] * tangent)) / radius
    normals = np.stack([n1, n2], axis=1)
    if not np.allclose(np.linalg.norm(normals, axis=-1), 1., atol=1e-7, rtol=0):
        raise ValueError('Contact equation residual')
    points = (c[:, None, :] - radius * normals) * [-1., 1.] + offsets
    return points, normals * [-1., 1.], c, axial, origins


def _sat_lower_bound(p, q):
    """A separating axis of projected polygons lower bounds 3D separation."""
    # scipy's planar hulls are CCW, so the right normal points outward.
    axes = -_perp(np.roll(p, -1, axis=1) - p)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return ((_dot(q[:, None], axes[:, :, None])).min(2) - _dot(p, axes)).max(1)


def _self_bound(parts, skip):
    """Check non-adjacent arm pairs, including the actual co-rotating wedge."""
    lower = np.full(len(parts['node0'][0]), np.inf)
    for i, j in combinations(parts, 2):
        if frozenset((i, j)) in skip:
            continue
        p, p0, p1 = parts[i]
        q, q0, q1 = parts[j]
        gap = np.maximum(p0 - q1, q0 - p1).max(1)
        check = gap <= 0
        if np.any(check):
            a, b = p[check], q[check]
            gap[check] = np.maximum(gap[check], np.maximum(_sat_lower_bound(a, b),
                                                           _sat_lower_bound(b, a)))
        lower = np.minimum(lower, gap)
    return lower


class Transport:
    """Rigid grasp at zero linear travel, conservative for the whole 90° roll.

    Retain contact errors, unresolved projected overlaps and negative margins.
    No rigid constraint or trajectory from this calculation is applied in Sim.
    """

    def __init__(self, kernel):
        self.robot = Assembly()
        self.prep = json.loads(g._ENVELOPE.search(kernel).group(1))
        if self.prep['model_sha256'] != asset_digest():
            raise ValueError('Preparation assets have changed')
        static = []
        for name, hull, radius in self.robot.static:
            if name != 'wedge':
                xyz = self.robot.fixed[name]
                # Include the oblique front edge of the plate. Its X and Z
                # maxima occur hundreds of mm apart on the assembly.
                static.append([hull[:, 0].max() + radius, hull[:, 1].max() + radius,
                               xyz[:, 2].max() + radius,
                               ((xyz[:, 0] + 4 * xyz[:, 2]) / np.sqrt(17)).max() + radius,
                               (hull.sum(1) / np.sqrt(2)).max() + radius])
        self.protected = np.asarray(static)
        self.shapes = {}
        for name, part in self.robot.moving.items():
            index = int(name[4:]) if name.startswith('node') else 10
            xyz = self.robot.vertices(part, {})
            zx = xyz[:, [2, 0]] - [0., 41. + 50 * index]
            self.shapes[name] = (index, zx[ConvexHull(zx).vertices], xyz[:, 1])
        wedge = self.robot.fixed['wedge']
        zx = wedge[:, [2, 0]] - [0., 41.]
        self.wedge = zx[ConvexHull(zx).vertices]
        self.skip = {frozenset(p) for p in assembly_contact_pairs({k: k for k in [*self.shapes, 'wedge']})}

    def _swept_arm(self, centre, axial, origins, radius):
        size = len(centre)
        gaps, parts = {}, {}
        wedge = self.robot.fixed['wedge']
        parts['wedge'] = (np.broadcast_to(self.wedge, (size, *self.wedge.shape)),
                          wedge.min(0), wedge.max(0))
        body = np.full(size, np.inf)
        for name, (i, local, y) in self.shapes.items():
            normal = axial[:, min(i, 9)]
            matrix = np.stack([normal, _perp(normal)], axis=1)
            origin = origins[:, i]
            # Transform the centre into each part's rigid frame for disk gaps.
            v = _dot((centre - origin)[:, None], matrix)
            gaps[name] = projected_gap(v, local, radius)
            shape = local @ matrix + origin[:, None, :]
            z0, x0 = shape.min(1).T
            z1, x1 = shape.max(1).T
            low = np.column_stack((x0 + 41., np.full(size, y.min()), z0))
            high = np.column_stack((x1 + 41., np.full(size, y.max()), z1))
            parts[name] = (shape, low, high)
            # Separating axes along X, rotating radial direction or world Z.
            z_floor = -np.hypot(max(0., y.max()), np.maximum(-z0, 0.))
            limits = np.column_stack((x0 + 41., z0, z_floor,
                                      (x0 + 41. + 4 * z_floor) / np.sqrt(17),
                                      (shape.sum(2).min(1) + 41.) / np.sqrt(2)))
            fixed = (limits[:, None] - self.protected).max(axis=2).min(axis=1)
            body = np.minimum(body, np.minimum(fixed, z_floor + self.robot.world[2]))
        return gaps, _self_bound(parts, self.skip), body

    def evaluate(self, rows, diameter):
        radius = diameter / 2
        points, normals, c, axial, origins = contact_pair(rows, diameter)
        uv = c[:, [1, 0]] + [41., 0.]
        fixed = self.robot.static_gaps(uv, radius)
        if np.any(uv[:, 1] <= radius):
            raise ValueError('Initial floor lift assumption violated')
        arm, pairs, body = self._swept_arm(c, axial, origins, radius)
        proximal = np.minimum.reduce([arm[f'node{i}'] for i in range(5)])
        distal = np.minimum.reduce([arm[f'node{i}'] for i in range(5, 10)])
        jaw = np.minimum.reduce([v for k, v in arm.items() if k.startswith('gripper_')])
        xy = np.asarray([r['xy_mm'] for r in rows])
        home = np.minimum.reduce([projected_gap(xy, np.asarray(p.get('home', p['poly'])), radius)
                                  for p in self.prep['parts']])
        obstacle = np.minimum.reduce([*fixed.values(), arm['camera']])
        return dict(contact_xy_mm=points, inward_normal=normals,
                    home_gap_mm=home, proximal_gap_mm=proximal, distal_nodes_gap_mm=distal,
                    gripper_gap_mm=jaw, camera_gap_mm=arm['camera'],
                    housing_gap_bound_mm=fixed['housing'], plate_gap_bound_mm=fixed['plate'],
                    wedge_gap_mm=fixed['wedge'], protected_gap_bound_mm=obstacle,
                    self_gap_bound_mm=pairs, arm_body_bound_mm=body,
                    roll_gap_bound_mm=np.minimum.reduce((body, pairs, obstacle)),
                    floor_final_mm=self.robot.world[2] + uv[:, 1] - radius)
