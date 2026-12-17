"""Export Robot-only D100 capture fans from the free-body gain-profile replay."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

RADII = (2, 5, 10, 15, 20, 30)


def replay(inputs, trials):
    """Rebuild the free-body offset grid inside the installed Sim environment."""
    if __package__:
        from .d100_grid import replay_cases
        from .d100_gains import Recorder
    else:
        from d100_grid import replay_cases
        from d100_gains import Recorder

    class Outcomes(Recorder):
        def start(self, *args):
            pass

        def joints(self, *args):
            pass

        def sample(self, *args):
            pass

        def finish(self, rows):
            trials.write_text(json.dumps(rows, allow_nan=False))

    with np.load(inputs) as data:
        base = json.loads(data['rows'].item())
        policy = json.loads(data['policy'].item())
        q = data['commands'].astype(float)
    deficit = np.maximum(0., -.56 - q[:,:,2] - .5*q[:,:,3])
    q[:,:,2] += .5*deficit
    q[:,:,3] += deficit
    rows, source = [], []
    for i, r in enumerate(base):
        for direction in range(16):
            angle = direction*np.pi/8
            for radius in (0, *RADII):
                if radius == 0 and direction:
                    continue
                xy = np.array(r['xy_mm']) + radius*np.array([np.cos(angle), np.sin(angle)])
                rows.append(dict(point=r['point'], xy_mm=r['xy_mm'], actual_xy_mm=xy.tolist(),
                                 shape=radius, direction=direction))
                source.append(i)
    urdf = Path('/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf')
    replay_cases(urdf, policy, base, q, free=True, select=lambda _: (rows, source),
                 diagnostics=Outcomes(trials.parent, trials.stem))


def export(inputs, trials, dest):
    from elesim_pilot.reconstruction.hug import HugModel
    from elesim_pilot.robot_hug import robot_d100_commands

    model = HugModel(Path('payload/data/policies/hug-d100'))
    with np.load(inputs) as data:
        rows = json.loads(data['rows'].item())
        refs = data['commands'].astype(float)
    results = defaultdict(dict)
    for trial in json.loads(trials.read_text()):
        point, direction, radius = trial['point'], trial['direction'], trial['shape']
        key = direction, radius
        angle = direction*np.pi/8
        expected = np.array(trial['xy_mm']) + radius*np.array([np.cos(angle),np.sin(angle)])
        if key in results[point] or not np.allclose(expected,trial['actual_xy_mm'],rtol=0,atol=1e-8):
            raise ValueError('Invalid or duplicate D100 offset')
        results[point][key] = trial
    if len(rows) != 68 or set(results) != {r['point'] for r in rows}:
        raise ValueError('Expected the complete 68-policy study')
    profiles = {}
    for r, ref in zip(rows, refs, strict=True):
        samples = results[r['point']]
        if len(samples) != 97 or any(t['xy_mm'] != r['xy_mm'] for t in samples.values()):
            raise ValueError('Invalid reference or missing offset trials')
        if samples[0,0]['reason'] != 'success':
            raise ValueError('Failed nominal replay')
        deficit = np.maximum(0., -.56 - ref[:,2] - .5*ref[:,3])
        ref[:,2] += .5*deficit
        ref[:,3] += deficit
        np.testing.assert_array_equal(ref, robot_d100_commands(model, r))
        limits = []
        for direction in range(16):
            limit = 0
            for radius in RADII:
                if samples[direction,radius]['reason'] != 'success':
                    break
                limit = radius
            limits.append(min(r['radii_mm'][direction], limit))
        profiles[str(r['point'])] = dict(radii=limits,
            sha256=hashlib.sha256(ref.astype('<f4').tobytes()).hexdigest())
    text = json.dumps(dict(model=model.profile_hash, profiles=profiles), separators=(',', ':'))
    dest.write_text(text+'\n')
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--export', type=Path, metavar='PROFILE_JSON')
    args = parser.parse_args()
    if args.export:
        export(args.inputs, args.trials, args.export)
    else:
        replay(args.inputs, args.trials)
