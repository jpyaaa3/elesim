"""Separate a rigid 90 degree roll from observed displacement in development.

Units are mm in the world frame, relative to the fully extended roll axis.
For roll progress theta in [0, pi/2], the cylinder axis is (0,-sin,cos).
In its normal plane the nominal axis projects to (u,v)=(y-103.5,-x).
Each fixed vertex projects to (X,Y*cos+Z*sin), bounded from above by
(X,hypot(max(Y,0),max(Z,0))). The convex hull of these upper endpoints
extended down to zero bounds all relevant projections for v > 0. Rotation
of the arm and cylinder together leaves their mutual projections unchanged.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
from elesim_sim.simulation.contact_metrics import assembly_contact_pairs
from workbench.research.analysis.rebuild_mapper_collision import collision_parts
from workbench.research.experiments.hug_interpolation.configure import BUNDLE, fk
from . import geometry, tolerance
from .physics import projected_gap
from .reuse import digest


DIAMETERS = (165, 185, 200)
MOVING = {'camera', 'gripper_base', 'gripper_claw_left', 'gripper_claw_right',
          *(f'node{i}' for i in range(10))}
PROXIMAL = {f'node{i}' for i in range(5)}
URDF = BUNDLE / 'robot.physics.urdf'


def _projected_envelope(vertices):
    x, y, z = vertices.T
    upper = np.hypot(np.maximum(y, 0), np.maximum(z, 0))
    return np.column_stack((np.tile(x, 2), np.r_[upper, np.zeros_like(upper)]))


def _separated(a, b):
    """A separating axis of the projected convex polygons certifies separation."""
    if np.any(a.min(0) > b.max(0)) or np.any(b.min(0) > a.max(0)):
        return True
    for poly, other in ((a, b), (b, a)):
        edges = np.roll(poly, -1, axis=0) - poly
        axes = edges[:, [1, 0]] * [-1., 1.]
        if np.any((poly @ axes.T).max(0) < (other @ axes.T).min(0)):
            return True
    return False


class Assembly:
    def __init__(self):
        if digest(URDF) != geometry.MANIFEST['required_physics']['model_sha256']:
            raise ValueError('Assembly hash mismatch')
        self.root = ET.parse(URDF).getroot()
        self.axis = fk(self.root, 'wedge')[:3, 3]
        self.world = 1000 * (self.axis + [0., 0., .32])
        self.offset = geometry.MANIFEST['solver_origin_offset_mm'] - 1000 * (
            fk(self.root, 'node0')[0, 3] - self.axis[0])
        parts = collision_parts(self.root, BUNDLE)
        self.moving = {p['name']: p for p in parts if p['name'] in MOVING}
        fixed = [p for p in parts if p['name'] not in MOVING]
        self.fixed = {p['name']: self.vertices(p, GO2_STAND_Q) for p in fixed}
        if (len(self.fixed) + len(self.moving) != len(parts)
                or not np.allclose(self.world, [315, 0, 510]) or not np.isclose(self.offset, 103.5)):
            raise ValueError('Recheck the assembly and frame conventions')
        self.static = []
        for p in fixed:
            name = p['name']
            shape = self.fixed[name]
            # The wedge co-rotates and is represented in the final XZ frame.
            hull = shape[:, [0, 2]] if name == 'wedge' else _projected_envelope(shape)
            self.static.append((name, hull, (p['sphere'] or 0.) * 1000))

    def vertices(self, part, joints):
        t = fk(self.root, part['name'], joints)
        return 1000 * (part['vertices'] @ t[:3, :3].T + t[:3, 3] - self.axis)

    def static_gaps(self, uv, radius):
        result = {}
        for name, hull, sphere in self.static:
            if sphere:
                # A point centre swept below the upper endpoint, plus sphere radius.
                gap = np.hypot(uv[:, 0] - hull[0, 0], np.maximum(uv[:, 1] - hull[0, 1], 0))
                result[name] = gap - radius - sphere
            elif not np.any(hull[:, 1]):
                # The opposite legs remain entirely below zero in the swept projection.
                x = np.clip(uv[:, 0], hull[:, 0].min(), hull[:, 0].max())
                result[name] = np.hypot(uv[:, 0] - x, uv[:, 1]) - radius
            else:
                result[name] = projected_gap(uv, hull, radius)
        return result

    def arm(self, q_deg, uv, radius):
        """Rigid-arm clearances and nearby intended contacts. No pressure model."""
        a, b = np.deg2rad(q_deg) / 5
        pose = dict(j_wedge_node0=a, **{f'j_node{i}_node{i+1}': a if i < 4 else b for i in range(9)})
        shapes = {k: self.vertices(p, pose) for k, p in self.moving.items()}
        gaps, polygons, unchecked = {}, {}, []
        for name, shape in shapes.items():
            poly = shape[:, [0, 2]]
            polygons[name] = poly[ConvexHull(poly).vertices]
            gaps[name] = float(projected_gap(uv[None], poly, radius)[0])
            # World height under a negative-to-zero roll is H-Y*cos+Z*sin.
            lowest = -np.hypot(np.maximum(shape[:, 1], 0), np.maximum(-shape[:, 2], 0)).max()
            if lowest <= -self.world[2]:
                unchecked.append([name, 'floor'])
            for k, hull, sphere in self.static:
                if (k != 'wedge' and lowest <= self.fixed[k][:, 2].max() + sphere
                        and not np.any(poly.min(0) > hull.max(0) + sphere)):
                    unchecked.append([name, k])
        polygons['wedge'] = self.fixed['wedge'][:, [0, 2]]
        polygons['wedge'] = polygons['wedge'][ConvexHull(polygons['wedge']).vertices]
        skip = {frozenset(pair) for pair in assembly_contact_pairs({k: k for k in polygons})}
        for i, j in combinations(polygons, 2):
            if frozenset((i, j)) not in skip and not _separated(polygons[i], polygons[j]):
                unchecked.append([i, j])
        return dict(camera_mm=gaps['camera'], proximal_mm=min(gaps[k] for k in PROXIMAL),
                    distal_mm=min(gaps[k] for k in MOVING - PROXIMAL - {'camera'}),
                    unresolved_pairs=unchecked)

    def terminal(self, row, radius, link):
        """Restore only object world X while holding measured orientation and joints."""
        q = row['terminal_q']
        vertices = self.fixed[link].copy()
        if link == 'wedge':
            vertices = Rotation.from_rotvec([q[1], 0, 0]).apply(vertices)
        if link != 'plate':
            vertices[:, 0] += 1000 * q[0]
        axis = Rotation.from_quat(np.roll(row['final_quat_wxyz'], -1)).as_matrix()[:, 2]
        e = np.eye(3)[np.argmin(abs(axis))]
        e = e - axis * (e @ axis)
        e /= np.linalg.norm(e)
        frame = np.column_stack((e, np.cross(axis, e)))
        c = 1000 * np.asarray(row['final_xyz_m']) - self.world
        restored = c.copy()
        restored[0] = row['xy_mm'][1] - self.offset
        centers = np.array([c, restored])
        gaps = projected_gap(centers @ frame, vertices @ frame, radius)
        theta = q[1] + np.pi / 2
        normal = [0., np.cos(theta), np.sin(theta)]
        angle = np.arccos(np.clip(axis @ [0., -np.sin(theta), np.cos(theta)], -1, 1))
        return dict(terminal_gap_mm=float(gaps[0]), restored_x_gap_mm=float(gaps[1]),
                    retreat_mm=float(restored[0] - c[0]), inward_mm=float(-row['xy_mm'][0] - c @ normal),
                    axis_error_deg=float(np.rad2deg(angle)), progress_deg=float(np.rad2deg(theta)),
                    max_abs_axial_mm=float(abs((vertices @ axis) - (centers @ axis)[:, None]).max()))


def rigid(assembly, contacts, radius):
    xy = np.array([r['xy_mm'] for r in contacts])
    uv = np.column_stack((xy[:, 1] - assembly.offset, -xy[:, 0]))
    if not (np.all(uv[:, 1] > radius) and np.all(uv[:, 0] > 41)):
        raise ValueError('Recheck cylinder floor or retreat domain')
    gaps = assembly.static_gaps(uv, radius)
    # Sufficient one-dimensional safe interval at each fixed lateral offset.
    # Restrict X to the front of the wedge so all obstacle distances are monotone.
    lower, upper = np.full(len(uv), 41.), uv[:, 0].copy()
    for _ in range(24):
        mid = (lower + upper) / 2
        offsets = np.column_stack((mid, uv[:, 1]))
        clear = np.min(list(assembly.static_gaps(offsets, radius).values()), axis=0) > 0
        lower, upper = np.where(clear, lower, mid), np.where(clear, mid, upper)
    result = []
    for i, row in enumerate(contacts):
        arm = assembly.arm(row['q_deg'], uv[i], radius)
        values = {k: float(a[i]) for k, a in gaps.items()}
        result.append(dict(point=row['point'], rank=row['rank'], q_deg=row['q_deg'], xy_mm=row['xy_mm'],
                           feature=row['feature'], root=row['root'], mu_min=row['mu_min'],
                           uv_mm=uv[i].tolist(), static_gap_mm=values, floor_final_mm=510 + uv[i, 1] - radius,
                           static_retreat_budget_mm=float(uv[i, 0] - upper[i]) if min(values.values()) > 0 else None,
                           **arm))
    return result


def _statistics(rows):
    return {k: np.percentile([r[k] for r in rows], [0, 50, 100]).tolist()
            for k in ('terminal_gap_mm', 'restored_x_gap_mm', 'retreat_mm', 'inward_mm',
                      'axis_error_deg', 'progress_deg', 'max_abs_axial_mm')}


def audit(study, output):
    assembly = Assembly()
    records = []
    for d in DIAMETERS:
        index = study / f'extension-transfer/extension-transfer-{d}.json'
        report = study / f'results/extension-transfer-{d}.json'
        spec, measured = tolerance.read(index), tolerance.read(report)
        if (spec['diameter_mm'] != d or spec['split'] != 'development'
                or any(r['split'] != 'development' for r in spec['rows'])
                or digest(index.with_suffix('.npz')) != spec['input_sha256']
                or measured['urdf_sha256'] != digest(URDF)):
            raise ValueError('Unexpected development replay')
        verified = tolerance._verify(spec, measured, False, tolerance._profile(measured))
        contacts = [r for r in spec['rows'] if r['method'] == 'd150' and 'lane' in r]
        samples = rigid(assembly, contacts, d / 2)
        faults = []
        for r in spec['rows']:
            if 'lane' not in r:
                continue
            row = verified[r['lane']]
            links = row['fault_links'] or []
            if 'cylinder' not in links:
                continue
            link = next(k for k in links if k != 'cylinder')
            if link in ('plate', 'housing', 'wedge'):
                faults.append(dict(link=link, point=r['point'], rank=r['rank'], method=r['method'],
                                   lane=r['lane'], **assembly.terminal(row, d / 2, link)))
        by_link = Counter(f['link'] for f in faults)
        records.append(dict(diameter_mm=d, index_sha256=digest(index), report_sha256=digest(report),
                            lanes=len(verified), rigid=samples, terminal_faults=dict(by_link),
                            blockers={k: _statistics([f for f in faults if f['link'] == k]) for k in by_link},
                            restored_x_clear=sum(f['restored_x_gap_mm'] > 0 for f in faults),
                            faults=faults))
        print(d, 'static', min(min(s['static_gap_mm'].values()) for s in samples),
              'camera', min(s['camera_mm'] for s in samples),
              'unresolved', sum(bool(s['unresolved_pairs']) for s in samples),
              'restored', records[-1]['restored_x_clear'], '/', len(faults), flush=True)
    geometry._write(output, dict(
        schema='hug-diameter-roll-clearance-v2', urdf_sha256=digest(URDF), axis_mm=assembly.world.tolist(),
        diagnostic_sha256=digest(Path(__file__)),
        statistics='min, median, max', coordinates='u=y-103.5, v=-x in solver mm',
        cylinder_floor_gap_mm='510*(1-cos(theta))+(v-D/2)*sin(theta), theta in [0,pi/2]',
        scope='Fixed body, full extension, nominal solver bends, rigid locked grasp, convex URDF bounds. '
              'Terminal X restoration checks only the originally reported obstacle. No dynamics, force closure '
              'or trajectory guarantee. Axial extent over 550 mm makes the infinite cylinder conservative.',
        diameters=records))
    return records


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    audit(**vars(parser.parse_args()))
