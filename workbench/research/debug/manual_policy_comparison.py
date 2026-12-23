"""Replay the Robot manual policy regression cases offline. No motor I/O."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from elesim_pilot.config import load_app_config
from elesim_pilot.robot.arm import predicted_manual
from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation, ManualArmCollision
from elesim_pilot.robot.arm.predicted_manual import ManualBudgetExceeded, PredictedManualCollision, ServoProfile
from workbench.research.debug.manual_collision_timing import ROOT, MODEL, cases
from workbench.research.debug.mounted_hug_collision import BASE, DATA, HugModel, commands


def compare(library, repeats):
    bundle = load_app_config(str(ROOT/'payload/config/pilot/config.yaml'))
    body = np.eye(4)
    body[:3, 3] = bundle.spawn_config.go2_mount_offset_m
    world = body.copy()
    world[2, 3] += .30
    guard = ManualArmCollision(MODEL)
    profile = ServoProfile(bundle.mapping_config)
    checker = PredictedManualCollision(guard, profile, library)
    rows = {}
    for name, (a, b, previous) in cases(bundle.mapping_config).items():
        if previous is None:
            rows[name] = (a, b, world, False)
    rows['clip'] = ([-.01, -1.49, .24, .1], [-.01, 1.49, .24, .1], world, True)
    rows['exit'] = ([-.039, 0., .37, -.545], [-.039, 0., .34, -.545], world, False)
    for diameter in (80, 100, 180):
        if diameter == 80:
            point = 1
            path = HugModel(DATA/'policies/hug-d100').table_for(80).paths[point]
        else:
            point, path = commands(diameter)
        for step in (500, 1000, 2000):
            q = np.clip(path[step], *guard.bounds.T)
            if np.max(abs(q-path[step])) > 1e-7:
                raise ValueError('Hug sample outside joint limits')
            rows[f'D{diameter}_{point}_{step}'] = (q, q, BASE, False)

        if diameter == 100:
            home = np.array(rows['home'][1])
            home[1] = 0.  # Pilot Home forces zero roll even with a display offset.
            final = rows[f'D100_{point}_2000'][0]
            rows[f'D100_{point}_home'] = (final, home, BASE, False)

    result = {}
    for name, (start, goal, frame, slider) in rows.items():
        samples, outcomes = [], Counter()
        for i in range(-2, repeats):
            t = time.perf_counter_ns()
            try:
                if slider:
                    target = checker.slider_target(start, goal, frame, body, [0, 1, 0, 0])
                    state = 'LIMITED' if not np.array_equal(goal, target) else 'FULL'
                else:
                    checker.require_path(start, goal, frame, body)
                    state = 'CLEAR'
            except ManualBudgetExceeded:
                state = 'UNRESOLVED'
            except ArmClearanceViolation:
                state = checker.diagnostic['state']
            elapsed = (time.perf_counter_ns()-t)*1e-6
            if i >= 0:
                samples.append(elapsed)
                outcomes[state] += 1
        result[name] = dict(outcomes=outcomes, median_ms=np.median(samples),
                            p95_ms=np.percentile(samples, 95), max_ms=max(samples),
                            last_check=checker.diagnostic)
    return result


def build_library(folder):
    library = Path(folder)/'manual.so'
    src = Path(predicted_manual.__file__).with_name('manual_sweep.cpp')
    subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(src), '-o', str(library)], check=True)
    return library


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=31)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(build_library(tmp), args.repeats), indent=2))
