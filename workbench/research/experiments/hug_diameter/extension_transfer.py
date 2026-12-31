"""D150 geometric correction for the three upper development diameters.

Use the measured D150 events to locate closure and the common lifting pose.
The comparison baseline is the unchanged D150 path at the same barycentric
coordinates. Only the two bend commands are modified in the other arms.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import geometry as g
from .blend import validate
from .library import read, read_bank
from .reuse import digest, write_batch


DEVELOPMENT = (165, 185, 200)
LIFT_Q3 = (-55., -47.5, -40., -32.5, -25.)
PRELOAD_DEG = (3., 7.5, 13.)
CAMERA_STEP = 8


def landmarks(path, q150, events):
    """Locate landmarks only from the aligned D150 commands and measured events."""
    events = np.asarray(events, dtype=float)
    if (events.shape != (6,) or not np.isfinite(events).all() or events[0] != 0
            or events[-1] != len(path) - 1 or np.any(np.diff(events) < 0)):
        raise ValueError('Expected six ordered D150 event knots')
    both, _, raised, hold = np.rint(events[1:5]).astype(int)
    angles = np.rad2deg(path[:, 2:]) * 5
    opened = int(np.argmax(angles[:both, 0]))
    near = opened + int(np.argmin(np.linalg.norm(angles[opened:both + 1] - q150, axis=1)))
    # The proximal and distal commands converge before roll returns to zero.
    stable = np.flatnonzero(np.linalg.norm(angles[raised:hold + 1] - angles[-1], axis=1) <= .3)
    if not len(stable) or not 0 < opened < near < raised + stable[0] <= hold:
        raise ValueError('D150 path lacks a distinct opening, closure or lifting posture')
    return opened, near, int(raised + stable[0])


def _ramp(t, start, end):
    # Trapezoidal correction velocity with 10% acceleration and braking. Its
    # peak is 1/0.9 of the mean, leaving headroom for the existing bend slew.
    u = np.clip((t - start) / (end - start), 0., 1.)
    a = .1
    return np.where(u < a, u**2 / (2 * a),
                    np.where(u > 1 - a, 1 - a - (1 - u)**2 / (2 * a), u - a / 2)) / (1 - a)


def correct(path, ticks, q150, target, lift):
    """Retain the source tracking residual around contact, then shift its finish."""
    opened, near, settled = ticks
    if not 0 < opened < near < settled < len(path):
        raise ValueError('Invalid correction intervals')
    t = np.arange(len(path))[:, None]
    grasp_shift = np.deg2rad(np.subtract(target, q150)) / 5
    lift_shift = np.deg2rad(lift) / 5 - path[-1, 2:]
    result = path.copy()
    result[:, 2:] += (_ramp(t, opened, near) * grasp_shift
                      + _ramp(t, near, settled) * (lift_shift - grasp_shift))
    return validate(result)


def _settings(diameter, kernel):
    if diameter not in DEVELOPMENT:
        raise ValueError('Outside the development study')
    methods = {'d150': None}
    for q3 in LIFT_Q3:
        try:
            lo, hi = g._bands(np.array([q3]), diameter, kernel)
            support = dict(q4_band_deg=[float(lo[0]), float(hi[0])])
        except ValueError as exc:
            support = dict(unsupported=str(exc))
        for preload in PRELOAD_DEG:
            name = f'd150-q{abs(q3):g}-p{preload:g}'
            cfg = dict(q3_deg=q3, preload_deg=preload, **support)
            if 'unsupported' not in cfg:
                # A loaded actuator command beyond the tight unloaded boundary
                # is a hypothesis for compliant closure. Never clip a limit.
                cfg['lift_deg'] = [q3, cfg['q4_band_deg'][0] - preload]
            methods[name] = cfg
    return methods


def _camera_probe():
    """Signed gap to the stationary disk at sampled commanded poses, in mm."""
    from workbench.research.analysis.rebuild_mapper_collision import collision_parts
    from workbench.research.experiments.hug_interpolation.configure import BUNDLE, fk
    from .physics import projected_gap

    root = ET.parse(BUNDLE / 'robot.urdf').getroot()
    camera, = [part for part in collision_parts(root, BUNDLE) if part['name'] == 'camera']
    origin = fk(root, 'node0')[0, 3] - g.MANIFEST['solver_origin_offset_mm'] / 1000

    def sample(prefix, xy, diameter):
        gaps = []
        for command in prefix[::CAMERA_STEP]:
            pose = dict(j_plate_housing=command[0], j_housing_wedge=command[1], j_wedge_node0=command[2])
            pose.update({f'j_node{i}_node{i+1}': command[2 if i < 4 else 3] for i in range(9)})
            t = fk(root, 'camera', pose)
            vertices = camera['vertices'] @ t[:3, :3].T + t[:3, 3]
            hull = np.column_stack((-vertices[:, 1], vertices[:, 0] - origin)) * 1000
            gaps.append(projected_gap(np.asarray(xy), hull, diameter / 2))
        return [dict(camera_gap_mm=float(min(a)), camera_tick=int(np.argmin(a) * CAMERA_STEP))
                for a in np.array(gaps).T]
    return sample


def _batch(grid, diameter, bank, methods, camera):
    rows, commands = [], []
    for point in grid:
        w = point['weights']
        q150 = np.asarray(w) @ bank['vertices']
        source = validate(np.tensordot(w, bank['paths'], axes=1))
        ticks = landmarks(source, q150, bank['events'])
        hits = point['solutions']
        diagnostics = camera(source[:ticks[0]+1], [h['xy_mm'] for h in hits], diameter) if hits else [{}]
        for method, cfg in methods.items():
            reason = cfg.get('unsupported') if cfg else None
            if not hits:
                reason = 'no_contact_solution'
            path = source
            if not reason and cfg:
                try:
                    path = correct(source, ticks, q150, point['q_deg'], cfg['lift_deg'])
                except ValueError as exc:
                    reason = str(exc)
            for rank, (hit, diagnostic) in enumerate(zip(hits or [{}], diagnostics, strict=True)):
                row = dict(hit, **diagnostic, diameter_mm=diameter, q_deg=point['q_deg'],
                           weights=w, point=point['point'], rank=rank, method=method,
                           split='development', q150_deg=q150.tolist(), landmarks=ticks)
                if reason:
                    row['unsupported'] = reason
                else:
                    row['lane'] = len(commands)
                    commands.append(path)
                rows.append(row)
    if len(commands) > 448:
        raise ValueError('Too many lanes for this development study')
    return rows, commands


def prepare(root, library, chart, output, diameters, *, sweep=False):
    """Sweep the development winner on a denser grid, separate from interpolation."""
    if (not diameters or len(set(diameters)) != len(diameters)
            or any((not 150 < d <= 200 if sweep else d not in DEVELOPMENT) for d in diameters)):
        raise ValueError('Require distinct development diameters')
    kernel = g.load_kernel(root / 'geometry/kernel.js')
    spec = read(library / 'banks.json')
    if (spec['schema'] != 'elesim-offline-hug-v1' or spec['dt_s'] != .01
            or spec['kernel_sha256'] != sha256(kernel.encode()).hexdigest()):
        raise ValueError('Incompatible D150 library')
    entry, = [r for r in spec['banks'] if r['name'] == 'd150.npz']
    bank = read_bank(library / entry['name'], entry['sha256'])
    if (bank['diameter_mm'] != 150 or bank['vertices'] != read(root / 'plans/vertex150.json')
            or bank['vertices'] != read(chart / 'lattice-150.json')['vertices']):
        raise ValueError('D150 correspondence changed')
    camera = _camera_probe()
    for d in diameters:
        file = chart / f'lattice-{d:g}.json'
        sl = read(file)
        v = g.band_vertices(d, bank['vertices'], read(root / 'plans/vertex200.json'), 150, 200, kernel=kernel)
        if sl['diameter_mm'] != d or sl['vertices'] != v:
            raise ValueError('Unexpected development chart')
        divisions = 8 if sweep else 6
        grid = g.lattice(v, divisions=divisions)
        groups = g.forward_many([r['q_deg'] for r in grid], d, kernel=kernel)
        for point, hits in zip(grid, groups, strict=True):
            point['solutions'] = hits
        if sweep:
            # Retest the D165 development winners on either side of the observed break.
            lo, hi = g._bands(np.array([-55.]), d, kernel)
            methods = {'d150': None}
            for p in (7.5, 13.):
                methods[f'd150-q55-p{p:g}'] = dict(
                    q3_deg=-55., preload_deg=p, q4_band_deg=[lo.item(), hi.item()],
                    lift_deg=[-55., lo.item() - p])
        else:
            methods = _settings(d, kernel)
        rows, commands = _batch(grid, d, bank, methods, camera)
        key = f'extend-{d:g}' if sweep else f'extension-transfer-{d:g}'
        split = 'extension' if sweep else 'development'
        for row in rows:
            row['split'] = split
        write_batch(output, key, d, rows, commands, schema='hug-diameter-d150-transfer-v1',
                    kind='D150 geometric correction', source_diameter_mm=150, split=split,
                    methods=methods, divisions=divisions, anchors_sha256=entry['sha256'],
                    events=bank['events'], camera_sample_step_ticks=CAMERA_STEP,
                    camera_scope='Stationary object and commanded opening only. Diagnostic, no admission.',
                    kernel_sha256=spec['kernel_sha256'], chart_sha256=digest(file),
                    source_sha256={name: digest(Path(__file__).with_name(name)) for name in
                                   ('extension_transfer.py', 'library.py', 'blend.py', 'geometry.py', 'geometry.js')})
        print(key, len(commands), '/', len(rows), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'library', 'chart', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('diameters', nargs='+', type=int)
    parser.add_argument('--sweep', action='store_true')
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
