"""Time warm Pilot segment certificates on two recorded command paths."""
import csv
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np

from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision


def read_paths(root):
    directory = root / 'see-total-motion/live'
    goal = json.loads((directory / 'report.json').read_text())['mobile']['arm_return']
    assert goal['segments'] == 1
    with (directory / 'telemetry.jsonl').open() as stream:
        start = next(row['host']['q'] for row in map(json.loads, stream)
                     if row['mobile'].get('phase') == 'transport')
    home = [(np.array([start[k] for k in ('linear_m', 'roll_rad', 'theta1_rad', 'theta2_rad')]),
             np.array(goal['goal_q']))]
    slider = []
    seen = set()
    for line in (root / 'linear-assist-20261128/short/pilot.log').read_text().splitlines():
        if 'RETURN_SAMPLE {' in line:
            row = json.loads(line.split('RETURN_SAMPLE ', 1)[1])
            if row['sim'] not in seen and row['assist']:
                slider.append((np.array(row['q']), np.array(row['command'])))
                seen.add(row['sim'])
    return {'slider': slider, 'Home': home}


def fixture(arm, paths, scene):
    # Orient the local axes as on a level base. Use arm-base coordinates.
    check = ScanCollision(arm, np.eye(4), reserve_tracking=True)
    axis = 0 if scene == 'body' else 2
    margin = .30 if scene == 'open' else .003
    direction = np.eye(3)[axis]
    # Position a surface with a known clearance along the recorded trajectory.
    # Include the interior of the long Home command in fixture placement.
    knots = ([a for a, b in paths] + [b for a, b in paths] if len(paths) > 1
             else np.linspace(*paths[0], 101))
    envelopes = []
    for q in knots:
        centers = check._centers(q)
        separation = centers[:, axis] - check._radii - check.margin_m - check._tracking_margin
        i = separation.argmin()
        envelopes.append((separation[i], centers[i]))
    boundary, center = min(envelopes, key=lambda item: item[0])
    middle = center.copy()
    middle[axis] = boundary - margin
    if scene == 'body':
        # Six faces of the Go2 trunk collision box in the ZED-mini URDF.
        import xml.etree.ElementTree as ET
        urdf = ET.parse('payload/data/models/assemblies/zed-mini/robot.urdf')
        box = urdf.find(".//link[@name='base']/collision/geometry/box")
        dims = np.fromstring(box.attrib['size'], sep=' ')
        samples = [np.linspace(-d/2, d/2, int(np.ceil(d/.01))+1) for d in dims]
        chunks = []
        for n in range(3):
            for sign in (-1, 1):
                axes = samples.copy()
                axes[n] = [sign*dims[n]/2]
                chunks.append(np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3))
        surface = np.vstack(chunks) + middle - direction*dims[axis]/2
    else:
        grid = np.arange(-.7, .701, .01)
        x, y = np.meshgrid(grid, grid)
        surface = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + middle
    check.add_observed(surface)
    margins = [float(check._gaps(q).min())*1000 for q in knots]
    return check, dict(points=check.tree.n, min_sampled_surplus_mm=min(margins))


def main():
    root = Path('workbench/evidence/generated')
    out = root / 'manual-collision-cpu-20261128'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    arm = ArmSelfCollision(Path('payload/data/models/planning/zed-mini'),
                           joint_uncertainty=[.001, .015, .015, .015])
    rng = random.Random(111)
    tasks = []
    scenes = {}
    paths = read_paths(root)
    for source, segments in paths.items():
        for name in ('open', 'body', 'floor'):
            checker, info = fixture(arm, segments, name)
            key = source + '_' + name
            scenes[key] = info
            checker.certify_segment(*segments[0])
            ids = list(range(len(segments))) * (2 if source == 'slider' else 128)
            tasks.extend((key, i, checker, segments[i]) for i in ids)
    rng.shuffle(tasks)
    records = []
    for key, i, checker, segment in tasks:
        start = perf_counter_ns()
        result = checker.certify_segment(*segment)
        ms = (perf_counter_ns() - start) / 1e6
        records.append((key, i, ms, result['accepted'], result['reason'],
                        result['checked_configurations'], result.get('environment_checks')))
    with (out / 'calls.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scenario','input_index','ms','accepted','reason','self_checks','env_checks'))
        writer.writerows(records)
    for key, info in scenes.items():
        rows = [r for r in records if r[0] == key]
        info.update(n=len(rows), unique_inputs=len({r[1] for r in rows}),
                    accepted=sum(int(r[3]) for r in rows),
                    p50_ms=float(np.median([r[2] for r in rows])),
                    p99_ms=float(np.percentile([r[2] for r in rows], 99)))
    (out / 'results.json').write_text(json.dumps(scenes, indent=2))
    print(json.dumps(scenes, indent=2))


if __name__ == '__main__':
    main()
