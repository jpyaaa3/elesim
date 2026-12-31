"""Tabulate local load position and pressure from dense robot/object traces."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .wide_lift_audit import _local, _rot
from .geometry import MANIFEST, POLICY
from .reuse import digest


def normal_load(raw, names, object_id, ticks):
    """Resolve f_A dot n_B→A on each side and sum simultaneous contacts."""
    t, a, b = raw[:, 1:4].astype(int).T
    if not ((a == object_id) ^ (b == object_id)).all() or np.any((t < 0) | (t >= ticks)):
        raise ValueError('Expected robot/cylinder contacts through first verdict')
    other = np.where(a == object_id, b, a)
    distal = np.array([names[i].startswith('gripper_') for i in other], bool)
    proximal = np.array([names[i].startswith('node') for i in other], bool)
    magnitude = np.linalg.norm(raw[:, 7:10], axis=1)
    valid = np.linalg.norm(raw[:, 10:13], axis=1) > 1e-4
    if np.any(magnitude[valid] < .5):
        raise ValueError('Missing contact normal')
    fn = np.zeros(len(raw))
    fn[valid] = np.sum(raw[valid, 7:10]*raw[valid, 10:13], axis=1)/magnitude[valid]
    return np.column_stack([np.bincount(t[mask], fn[mask], minlength=ticks)
                            for mask in (proximal, distal)])


def support(raw, names, object_id, arm):
    """Return proximal vertical-force moment and load in the moving arm frame."""
    t, a, b = raw[:, 1:4].astype(int).T
    keep = np.array([names[i].startswith('node') for i in np.where(a == object_id, b, a)], bool)
    pose = arm[t[keep]]
    if not len(pose):
        return np.zeros((len(arm), 2))
    u = _local(pose, raw[keep, 4:7])[:, 1] * 1000.
    direction = np.where(a[keep] == object_id, 1., -1.)
    fz = np.sum(_rot(pose)[:, :, 2] * raw[keep, 10:13], axis=1) * direction
    out = np.zeros((len(arm), 2))
    np.add.at(out, t[keep], np.column_stack([u*fz, fz]))
    return out


def table(root, key, ticks):
    """Check the joined inputs and trace before using five-tick mean forces."""
    from elesim_sim.simulation.hold_evaluation import SETTINGS

    # Dense wide_probe outputs do not contain the replay schema fields.
    name = key.removeprefix('free-')
    index = json.loads((root/'in'/f'{name}.json').read_text())
    outcome = json.loads((root/'out'/f'{key}.json').read_text())
    lanes = {r['lane']: r for r in index['rows'] if 'lane' in r}
    if (digest(root/'in'/f'{name}.npz') != outcome['input_sha256']
            or index['input_sha256'] != outcome['input_sha256']
            or outcome['policy_sha256'] != digest(POLICY/'manifest.json')
            or outcome['urdf_sha256'] != MANIFEST['required_physics']['model_sha256']
            or outcome['diameter_mm'] != index['diameter_mm'] or outcome['legacy_mass']
            or not np.isclose(outcome['mass_kg'], .3) or outcome['settings'] != SETTINGS
            or outcome['free'] != key.startswith('free-')
            or (outcome.get('stance') == 'planted_feedback') != outcome['free']
            or len(lanes) != len(outcome['rows'])):
        raise ValueError('Probe plan or settings mismatch')
    with (np.load(root/'out'/f'{key}.npz', allow_pickle=False) as trace,
          np.load(root/'in'/f'{name}.npz', allow_pickle=False) as plan):
        links = trace['links'].tolist()
        names = {int(k): v for k, v in json.loads(str(trace['link_ids'])).items()}
        poses, contacts, samples, commands, joints = (
            trace[k] for k in ('poses', 'contacts', 'samples', 'commands', 'joints'))
        source = plan['commands']
        if not np.array_equal(trace['ticks'], np.arange(poses.shape[1])):
            raise ValueError('Need dense traces')
        for i, r in enumerate(outcome['rows']):
            p, n = lanes[i], r['tick']+1
            if (r['index'] != i or r['xy_mm'] != p['xy_mm'] or trace['last_ticks'][i]+1 != n
                    or not np.allclose(commands[i, :n], source[i, :n], rtol=0., atol=1.e-7)):
                raise ValueError('Trace mismatch')
            arm = poses[i, :n, links.index('wedge')]
            center = 1000.*_local(arm, samples[i, :n, :3])
            mask = (contacts[:, 0] == i) & (contacts[:, 1] < n)
            load = normal_load(contacts[mask], names, int(trace['object_index']), n)
            bearing = support(contacts[mask], names, int(trace['object_index']), arm)
            for t in ticks:
                if 2 <= t < n-2:
                    moment, fz = bearing[t-2:t+3].mean(0)
                    yield [i, p['point'], p['method'], r['reason'], t, *center[t],
                           np.rad2deg(joints[i, t, 1]), *load[t-2:t+3].mean(0),
                           moment/fz if fz > .01 else None]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('key')
    parser.add_argument('ticks', type=int, nargs='+')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(['lane', 'point', 'method', 'reason', 'tick', 'x_mm', 'u_mm', 'z_mm',
                     'roll_deg', 'proximal_N', 'distal_N', 'support_u_mm'])
    writer.writerows(table(args.root, args.key, args.ticks))
