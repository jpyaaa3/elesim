"""Paired CPU timings and a dense, independent geometry check. No transport or motor I/O."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from elesim_pilot.config import load_app_config
from elesim_pilot.robot.arm import predicted_manual
from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation, ManualArmCollision
from elesim_pilot.robot.arm.predicted_manual import PredictedManualCollision, ServoProfile
from elesim_protocol import ControlU, control_u_to_sim_q

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT/'payload/data/models/planning/zed-mini'


def cases(mapping):
    def preset(linear, bend):
        q = control_u_to_sim_q(ControlU(linear, 180., bend, bend), mapping)
        return [q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad]

    home, extend = preset(240., 10.), preset(20., 180.)
    straight = [-.12, 0., 0., 0.]
    near_floor = [-.001, -1.49, .18, .056]
    return {
        'linear': (straight, [-.11, 0., 0., 0.], None),
        'roll': (straight, [-.12, .1, 0., 0.], None),
        'bend1': (straight, [-.12, 0., .05, 0.], None),
        'bend2': (straight, [-.12, 0., 0., -.05], None),
        'large_roll': ([-.12, -1., -.4, .2], [-.12, 1., -.4, .2], None),
        'home': (extend, home, None),
        'extend': (home, extend, None),
        'near_home': ([-.105, .05, -.55, .51], home, None),
        'floor': (near_floor, [-.001, 1.49, .18, .056], None),
        'body': ([-.019815, -1.49, .381637, -.474031], [-.019815, 1.49, .381637, -.474031], None),
        'self': (straight, [-.12, 0., -.59, -.59], None),
        'superseded': (near_floor, near_floor, [-.001, 1.49, .18, .056]),
    }


def dense_reference(guard, profile, start, goal, world, body, count):
    # Use servo phase equations at uniform times, then the original point checker.
    delta = np.asarray(goal)-start
    d = np.abs(delta)
    peak = np.minimum(profile.speed, np.sqrt(profile.accel*d))
    ramp = peak/profile.accel
    brake = np.divide(d, peak, out=np.zeros(4), where=peak > 0)
    end = brake+ramp
    for t in np.linspace(0., end.max(), count):
        traveled = (.5*profile.accel*np.minimum(t, ramp)**2
                    + peak*np.clip(t-ramp, 0., brake-ramp))
        decel = np.clip(t-brake, 0., ramp)
        q = start + np.sign(delta)*(traveled+peak*decel-.5*profile.accel*decel**2)
        try:
            guard.require_path(q, q, world, body)
        except ValueError as exc:
            return dict(first_blocked_s=float(t), reason=str(exc))
    return dict(clear_samples=count)


def run(library, repeats, samples):
    bundle = load_app_config(str(ROOT/'payload/config/pilot/config.yaml'))
    body = np.eye(4)
    body[:3, 3] = bundle.spawn_config.go2_mount_offset_m
    world = body.copy()
    world[2, 3] += .30
    old = ManualArmCollision(MODEL)
    profile = ServoProfile(bundle.mapping_config)
    new = PredictedManualCollision(old, profile, library)
    result = {}
    for name, (start, goal, previous) in cases(bundle.mapping_config).items():
        args = (start, goal, world, body)
        row = result[name] = dict(start=start, goal=goal, previous=previous)
        timings = {'old': [], 'new': []}
        outcomes = {k: Counter() for k in timings}
        for i in range(-2, repeats):
            pair = [('old', old, (*args, previous)), ('new', new, args)]
            for label, checker, inputs in (pair if i%2 else pair[::-1]):
                before = time.perf_counter_ns()
                try:
                    checker.require_path(*inputs)
                    status = 'pass'
                except ArmClearanceViolation as exc:
                    status = str(exc)
                except ValueError as exc:
                    status = str(exc)
                elapsed = (time.perf_counter_ns()-before)*1e-6
                if i >= 0:
                    timings[label].append(elapsed)
                    outcomes[label][status] += 1
        for label, values in timings.items():
            row[label] = dict(outcomes=outcomes[label], median_ms=np.median(values),
                              p95_ms=np.percentile(values, 95), max_ms=max(values), ms=values)
        if previous is None:
            row['reference'] = dense_reference(old, profile, start, goal, world, body, samples)
    return dict(cpu=platform.machine(), world=world.tolist(), model=old.geometry.arm.artifacts,
                speed=profile.speed.tolist(), acceleration=profile.accel.tolist(),
                repeats=repeats, samples=samples, cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=31)
    parser.add_argument('--samples', type=int, default=201)
    args = parser.parse_args()
    src = Path(predicted_manual.__file__).with_name('manual_sweep.cpp')
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp)/'manual.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(src), '-o', str(library)], check=True)
        report = run(library, args.repeats, args.samples)
    report['revision'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    report['sources'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (src, Path(predicted_manual.__file__), src.with_name('manual_collision.py'))}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
