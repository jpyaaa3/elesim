"""Offline sensitivity sweep for hypothetical XM540 register-to-PWM mappings.

Run with elesim-dev python3 -m workbench.research.experiments.encoder_pd_sweep
No servo access. A simulated result cannot identify a firmware gain conversion.
"""
from __future__ import annotations

import argparse
import csv
from itertools import product
from math import pi, sqrt
import numpy as np
from numba import njit, prange
import yaml

from .encoder_settling import AXES, ROOT, OUT, TICK, loads

TARGET = OUT.parent / 'register_sensitivity'
P_GRID = (800, 1000, 1200, 1400, 1600, 1800, 2000, 2400, 2800, 3200, 3600, 4000)
D_GRID = (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
# Effective time multiplier for error derivative, NOT the simulation step.
# The last case assumes velocity in 0.229 rpm units per count instead of a tick difference.
D_SCALE = (.0005, .001, .002, TICK / (.229 * 2*pi / 60))
TASKS = ('release12', 'release2', 'profile68')


@njit
def simulate(p, d, task, J, stall, speed, viscous, static, gain_scale, d_scale,
             filt, accel, dt):
    """Rest at encoder zero, new offset or triangular profile, no additive gravity."""
    goal = (12, 2, 68)[task]
    ramp = sqrt(goal*TICK/accel)
    position = velocity = filtered = 0.
    prev = float(goal) if task != 2 else 0.
    peak = max_current = max_speed = 0.
    last1 = last0 = -1
    final_step = round(1.2 / dt)
    for i in range(final_step + 1):
        t = i*dt
        encoder = round(position / TICK)
        error = goal - encoder
        if abs(error) > 1:
            last1 = i
        if error:
            last0 = i
        peak = max(peak, -error)
        if i == final_step:
            break
        ref = float(goal)
        if task == 2 and t < 2*ramp:
            if t < ramp:
                ref = .5*accel*t*t/TICK
            else:
                ref -= .5*accel*(2*ramp-t)**2/TICK
        e = ref - encoder
        filtered += (e - prev - dt*filtered)/(dt + filt)
        prev = e
        pwm = gain_scale * (p*e/128. + d*filtered*d_scale/16.)
        # DC model only. The Robot trip threshold is not a physical torque clamp.
        current_ratio = min(1., max(-1., pwm/885.)) - velocity/speed
        max_current = max(max_current, abs(current_ratio)*4.4)
        free = current_ratio*stall - viscous*velocity
        stop = free + J*velocity/dt
        sliding = static/1.5
        capacity = static if abs(velocity) < 1.e-6 else sliding
        if abs(stop) <= capacity:
            velocity = 0.
        else:
            velocity += dt * (free - np.sign(stop)*sliding) / J
        position += velocity*dt
        max_speed = max(max_speed, abs(velocity))
    t1 = (last1+1)*dt
    t0 = (last0+1)*dt
    return (1000*t1 if t1 <= 1.10000001 else np.nan,
            1000*t0 if t0 <= 1.10000001 else np.nan, peak, float(abs(error)), max_current, max_speed)


@njit(parallel=True)
def sweep(params, dt):
    result = np.empty((len(params), 6))
    for i in prange(len(params)):
        a = params[i]
        values = simulate(a[0],a[1],int(a[2]),a[3],a[4],a[5],a[6],a[7],
                             a[8],a[9],a[10],a[11],dt)
        for k in range(6):
            result[i,k] = values[k]
    return result


def summary(stream, name, results, dt):
    # Equal scenario weights are a design decision, not a field distribution.
    cube = results.reshape(-1, len(P_GRID), len(D_GRID), 3, 6)
    writer = csv.writer(stream)
    for i, p in enumerate(P_GRID):
        for j, d in enumerate(D_GRID):
            samples = cube[:, i, j]
            overshoot = np.max(samples[:, :, 2])
            current = np.max(samples[:, :, 4])
            # Screening margins for comparison only, not verified safety limits.
            eligible = current <= 1.25 and overshoot <= 1
            score = np.nan_to_num(samples[:, :, 0], nan=1200.).mean()
            metrics = []
            for k in range(3):
                settled = samples[:, k, 0]
                success = np.isfinite(settled)
                metrics.extend([success.sum(), np.median(settled[success]) if success.any() else ''])
            writer.writerow([name, p, d, dt*1000, len(samples), int(eligible),
                             round(score, 3), int(overshoot), round(current, 4), *metrics])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--half-step', action='store_true')
    half = parser.parse_args().half_step
    dt = .00025 if half else .0005
    cases = loads()
    cfg = yaml.safe_load((ROOT/'payload/config/robot/default.yaml').read_text())['arm']
    TARGET.mkdir(parents=True, exist_ok=True)
    dest = TARGET / ('summary_half.csv' if half else 'summary.csv')
    columns = ['axis','p','d','step_ms','cases_per_test','screened_in','score','overshoot_ticks','estimated_peak_A']
    with dest.open('w', newline='') as stream:
        csv.writer(stream).writerow(columns + [f'{task}_{measure}' for task in TASKS
                                               for measure in ('settled','settled_median_ms')])
    result_keys = ['ms_1tick', 'ms_exact', 'overshoot_ticks', 'last_abs_ticks',
                   'estimated_peak_A', 'peak_rad_s']
    for axis, name in enumerate(AXES):
        stall, rpm = (10.6, 30.) if axis == 2 else (7.3, 53.)
        accel = np.deg2rad(cfg['profile_acc_'+('linear','roll','seg1','seg2')[axis]] * 21.4577)
        # Quantities referred to the horn. Do not infer friction from a stationary photograph.
        static = (.045, .15, .45) if axis < 2 else (.015, .045, .09)
        drag = (.2, .8) if axis < 2 else (.01, .08)
        params, metadata = [], []
        for pose, st, b, scale, ds, dfilter, p, d, task in product(
                cases, static, drag, (.5, 1.), D_SCALE, (.002, .010), P_GRID, D_GRID, range(3)):
            J = cases[pose][0][axis] + (.005 if axis == 2 else .002)
            params.append((p, d, task, J, stall, rpm*2*pi/60, b, st, scale, ds, dfilter, accel))
            metadata.append((pose, st, b, scale, ds, dfilter, p, d, TASKS[task]))
        values = np.array(params, dtype=float)
        results = sweep(values, dt)
        with dest.open('a', newline='') as stream:
            summary(stream, name, results, dt)
        if half:
            print(name, len(results), flush=True)
            continue
        with (TARGET/f'{name}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pose','static_nm','viscous','gain_scale','d_scale','filter_s',
                             'p','d','task',*result_keys])
            for meta, r in zip(metadata, results):
                writer.writerow((*meta, *np.round(r, 5)))
        print(name, len(results), flush=True)


if __name__ == '__main__':
    main()
