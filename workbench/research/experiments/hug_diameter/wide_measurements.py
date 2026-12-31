"""Strictly join replay lanes to their original plan. No result-based selection."""
from pathlib import Path
import json

import numpy as np

from .wide_geometry import read, digest
from .geometry import MANIFEST, POLICY
from .library import command_hash


def strict_reason(row):
    """Keep original failures; require measured post-confirmation time.

    Legacy replay steps the world at index zero too, and latches grasp
    independently of the hold window. Early termination cannot prove a
    longer post-latch window than was observed.
    """
    if not row['success']:
        return row['reason']
    if row['duration_s'] > 20. or row['tick'] >= 2000:
        return 'deadline'
    if (not row['grasp'] or not row['lift'] or row['grasp_tick'] is None or
            row['hold_start_tick'] is None or
            row['tick'] + 1 - max(row['grasp_tick'], row['hold_start_tick']) < 500):
        return 'post_grasp_unverified'
    if any(row['tracking_fault']):
        return 'tracking_error'
    if (row['hold_s'] < 5 or row['contact_fraction'] < .8 or row['slip_mm'] > 10
            or row['clearance_mm'] < 20 or row['joint_fault'] or row['fault_links']
            or abs(row['terminal_q'][0]) > .002 or abs(row['terminal_q'][1]) > np.deg2rad(5)):
        return 'terminal_gate'
    return 'success'


def bindings(root, key):
    """The actual scene size and pose can differ from the planner's estimate."""
    root = Path(root)
    name = key.removeprefix('free-').removeprefix('off-')
    source = root / 'in' / f'{name}.npz'
    meta = read(source.with_suffix('.json'))
    file = root / 'out' / f'{key}.json'
    data = read(file)
    from elesim_sim.simulation.hold_evaluation import SETTINGS
    radius = data['diameter_mm']/2000
    lateral = .3*(3*radius**2+1.1**2)/12
    inertia = np.diag([lateral, lateral, .15*radius**2])
    if (data.get('schema') != 'hug-diameter-replay-v1' or data['input_sha256'] != meta['input_sha256']
            or digest(source) != data['input_sha256'] or data['diameter_mm'] != meta['diameter_mm']
            or data['free'] != key.startswith(('free-', 'off-'))
            or (data.get('stance') == 'planted_feedback') != key.startswith('free-')
            or data['legacy_mass'] or not abs(data['mass_kg'] - .3) < .0001
            or data['urdf_sha256'] != MANIFEST['required_physics']['model_sha256']
            or data['policy_sha256'] != digest(POLICY/'manifest.json') or data['settings'] != SETTINGS
            or not np.allclose(inertia,data['inertia_kg_m2'],rtol=1e-5,atol=1e-10)
            or data['dt_s'] != .01 or data['substeps'] != 4 or data['seed'] != 71
            or data['height_m'] != 1.1 or data['genesis_version'] != MANIFEST['required_physics']['genesis_version']):
        raise ValueError(f'Unexpected physics or provenance in {key}')
    with np.load(source, allow_pickle=False) as batch:
        xy = batch['xy_mm']
        measured = batch['measured_xy_mm']
        paths = batch['commands']
        if batch['diameter_mm'].item() != data['diameter_mm'] or len(xy) != len(data['rows']):
            raise ValueError(f'Unexpected scene or lane count in {key}')
    seen = set()
    for row in meta['rows']:
        lane = row.get('lane')
        if lane is None:
            if not row.get('unsupported'):
                raise ValueError(f'Missing verdict in {key}')
            yield row, None
            continue
        matched = data['rows'][lane]
        if (matched['index'] != lane or matched['diameter_mm'] != data['diameter_mm']
                or row['diameter_mm'] != data['diameter_mm']
                or ('commands_sha256' in row and command_hash(paths[lane]) != row['commands_sha256'])
                or lane in seen or matched['xy_mm'] != row['xy_mm'] or matched['xy_mm'] != xy[lane].tolist()
                or matched['measured_xy_mm'] != row.get('measured_xy_mm', row['xy_mm'])
                or matched['measured_xy_mm'] != measured[lane].tolist()):
            raise ValueError(f'Misaligned replay {key}:{lane}')
        seen.add(lane)
        yield row, matched
    if len(seen) != len(xy):
        raise ValueError(f'Incomplete join for {key}')


def metrics(root, key):
    for p, outcome in bindings(root, key):
        fields = ('diameter_mm', 'point', 'rank', 'q_deg', 'weights', 'xy_mm', 'feature', 'root',
                  'method', 'split', 'lane', 'family', 'probe', 'radius', 'direction', 'mu_min',
                  'aliases', 'commands_sha256')
        row = {f: p[f] for f in fields if f in p}
        d = p['diameter_mm']
        est = p.get('estimated_diameter_mm', d)
        measured = p.get('measured_xy_mm', p['xy_mm'])
        dx, dy = np.subtract(p['xy_mm'], measured)
        row.update(key=key, dx=dx, dy=dy, dD=d-est, estimated_diameter_mm=est, measured_xy_mm=measured,
                   free=key.startswith(('free-', 'off-')), planted=key.startswith('free-'))
        if outcome is None:
            row.update(success=None, reason=p['unsupported'], would_abort=None)
        else:
            for field in ('success', 'reason', 'grasp', 'lift', 'would_abort', 'hold_s', 'slip_mm',
                          'contact_fraction', 'tick', 'body_stop_tick', 'peak_drift_mm', 'peak_translation_mm',
                          'peak_rotation_deg', 'joint_fault', 'fault_links', 'best_hold_s', 'lift_tick',
                          'hold_interruptions', 'initial_gap_mm', 'first_step_object_penetration_mm', 'max_penetration_mm', 'grasp_tick',
                          'clearance_mm', 'hold_start_tick', 'duration_s'):
                row[field] = outcome[field]
            row['legacy_success'] = row['success']
            row['reason'] = strict_reason(outcome)
            row['success'] = row['reason'] == 'success'
            row['accepted'] = row['success'] and not row['would_abort']
            # Offset replay can deliberately place the disk across a link.
            # Report the historical verdict and exclude physically overlapping
            # starts from any advice to skip the final parking correction.
            row['initial_overlap'] = outcome['initial_gap_mm'] < 0.
            row['capture'] = row['accepted'] and not row['initial_overlap']
        yield row


def export(root, keys, filename='measurements.json'):
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate batches')
    data = [r for key in keys for r in metrics(root, key)]
    out = root / filename
    out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    return data
