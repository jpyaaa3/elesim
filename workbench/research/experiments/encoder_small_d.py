"""Compare small D register hypotheses in an isolated shaft model (no hardware).

Run via elesim-dev python3 -m workbench.research.experiments.encoder_small_d
The nominal controller period and BOTH derivative sources are assumptions.
"""
from __future__ import annotations

import csv
from itertools import product
from math import expm1, log1p, pi, sqrt

import numpy as np
from numba import njit, prange

from .encoder_settling import AXES, OUT, TICK, loads

DEST = OUT.parent / "small_d" / "analytic"
PERIOD = .001
P_VALUES = (800, 1000, 1200, 1600, 2000)
D_VALUES = (0, 1, 2, 4, 8, 12, 16, 24, 32, 64)
# Independent hypotheses, not identified XM540 firmware equations.
SOURCES = ("tick_delta", "velocity_units", "shaft_velocity")
VELOCITY_UNIT = .229 * 2 * pi / 60
LOADS = ("none", "gravity", "small")
METRICS = ("settle_ms", "overshoot", "last_error", "max_abs_tail_error", "flips",
           "reversals", "shaft_pp_ticks", "speed_rms", "current_pp_ma", "pwm_pp", "peak_a")


@njit
def advance(pos, vel, drive, drag, static, j, interval):
    """Solve J dv/dt = drive - drag*v - Coulomb across a possible stop."""
    sliding = static / 1.5
    rate = drag / j
    if vel != 0.:
        target = (drive - np.sign(vel)*sliding)/drag
        if target*vel < 0.:
            stop = log1p(-vel/target) / rate
            if stop <= interval:
                pos += target*stop + vel/rate
                vel = 0.
                interval -= stop
    if vel == 0.:
        if abs(drive) <= static:
            return pos, 0.
        target = (drive - np.sign(drive)*sliding)/drag
    dv = (vel-target)*expm1(-rate*interval)
    return pos + target*interval - dv/rate, vel+dv


@njit
def trial(j, stall, rpm, static, viscous, gain_scale, load, p, d, source, tau, steps):
    """Fixed goal 12 ticks away, no reference kick. PWM held between samples."""
    interval = PERIOD / steps
    omega0 = rpm * 2*pi / 60
    pos = vel = filtered = 0.
    last_outside = -1
    prev = overshoot = max_error = reversals = switches = direction = 0
    peak_a = speed_sq = 0.
    min_pos = min_a = min_pwm = 1.e12
    max_pos = max_a = max_pwm = -1.e12
    for k in range(2000):
        now = round(pos / TICK)
        change = now - prev
        if source == 0:
            derivative = change
        elif source == 1:
            derivative = round(vel / VELOCITY_UNIT)
        else:
            # Ideal, unquantized velocity, to isolate differentiation noise.
            derivative = vel * PERIOD / TICK
        filtered += (derivative - filtered) * PERIOD / (tau + PERIOD)
        error = 12 - now
        if abs(error) > 1:
            last_outside = k
        overshoot = max(overshoot, -error)
        pwm = gain_scale * (p * error / 128. - d * filtered / 16.)
        pwm = min(885., max(-885., pwm))
        if k >= 1500:
            max_error = max(max_error, abs(error))
            if change and k > 1500:
                switches += 1
                if direction * change < 0:
                    reversals += 1
                direction = change
            min_pwm, max_pwm = min(min_pwm, pwm), max(max_pwm, pwm)
        prev = now
        for _ in range(steps):
            ratio = pwm/885. - vel/omega0
            amperes = 4.4 * ratio
            peak_a = max(peak_a, abs(amperes))
            if k >= 1500:
                min_pos, max_pos = min(min_pos, pos), max(max_pos, pos)
                min_a, max_a = min(min_a, amperes), max(max_a, amperes)
                speed_sq += vel * vel
            pos, vel = advance(pos, vel, stall*pwm/885. - load,
                               stall/omega0 + viscous, static, j, interval)
    settled = float(last_outside + 1) if last_outside + 1 <= 1900 else np.nan
    return (settled, float(overshoot), float(error), float(max_error), float(switches),
            float(reversals), (max_pos-min_pos)/TICK, sqrt(speed_sq/(500*steps)),
            (max_a-min_a)*1000, max_pwm-min_pwm, peak_a)


@njit(parallel=True)
def run_batch(args, steps):
    result = np.empty((len(args), 11))
    for i in prange(len(args)):
        a = args[i]
        values = trial(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],int(a[9]),a[10],steps)
        for k in range(11):
            result[i,k] = values[k]
    return result


def bias_check(cases):
    """Repeat across 0.01 to 0.10 Nm in 0.01 Nm increments on the two bend axes."""
    with (DEST / "bias_check.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["axis", "p", "d", "cases", "reversing", "mean_shaft_pp_ticks",
                    "mean_pp_ma", "settled", "median_ms", "peak_pp_ma"])
        gains = (1000, 1200, 1600)
        derivatives = (0, 2, 4, 8, 16, 32)
        for a in (2, 3):
            args = []
            stall, rpm = (10.6, 30.) if a == 2 else (7.3, 53.)
            for p, d, pose, st, b, k, source, tau, load in product(
                    gains, derivatives, cases, (.015, .045, .09), (.01, .08), (.5, 1.),
                    range(3), (.002, .01), np.arange(.01, .101, .01)):
                j = cases[pose][0][a] + (.005 if a == 2 else .002)
                args.append((j, stall, rpm, st, b, k, load, p, d, source, tau))
            results = run_batch(np.asarray(args), 2).reshape(len(gains), len(derivatives), -1, 11)
            for x, p in enumerate(gains):
                for y, d in enumerate(derivatives):
                    z = results[x, y]
                    w.writerow([AXES[a], p, d, len(z), np.sum(z[:,5] >= 3), z[:,6].mean(),
                                z[:,8].mean(), np.isfinite(z[:,0]).sum(), np.nanmedian(z[:,0]),
                                z[:,8].max()])


def summarize():
    raw = np.loadtxt(DEST / "trials_4.csv", delimiter=",", skiprows=1, usecols=range(10, 21))
    cube = raw.reshape(4, 36, len(LOADS), len(SOURCES), 2, len(P_VALUES), len(D_VALUES), 11)
    with (DEST / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["axis", "P", "D", "cases", "reversing", "max_angle_pp_ticks",
                         "mean_angle_pp_ticks", "mean_current_pp_ma", "peak_current_pp_ma",
                         "unloaded_success_of_216", "unloaded_median_settled_ms",
                         "tail_1tick_cases", "mean_speed_rms_rad_s"])
        for a, name in enumerate(AXES):
            for k, p in enumerate(P_VALUES):
                for j, d in enumerate(D_VALUES):
                    vals = cube[a, :, :, :, :, k, j, :]
                    r = vals.reshape(-1, 11)
                    t = vals[:, 0, :, :, 0]
                    writer.writerow([name, p, d, len(r), np.sum(r[:,5] >= 3), np.max(r[:,6]),
                                     np.mean(r[:,6]), np.mean(r[:,8]), np.max(r[:,8]),
                                     np.isfinite(t).sum(), np.nanmedian(t),
                                     np.sum(r[:,3] <= 1), np.mean(r[:,7])])


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    cases = loads()
    for steps in (2, 4):
        with (DEST / f"trials_{steps}.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["axis","pose","static_nm","viscous","pwm_scale","bias","source",
                        "filter_ms","p","d",*METRICS])
            for a, axis in enumerate(AXES):
                meta, args = [], []
                static = (.045, .15, .45) if a < 2 else (.015, .045, .09)
                viscous = (.2, .8) if a < 2 else (.01, .08)
                stall, rpm = (10.6, 30.) if a == 2 else (7.3, 53.)
                for row in product(cases, static, viscous, (.5,1.), LOADS, SOURCES,
                                   (2,10), P_VALUES, D_VALUES):
                    pose, st, b, scale, bias, source, tau, p, d = row
                    inertia, gravity = cases[pose]
                    load = (0., gravity[a], .05)[LOADS.index(bias)]
                    j = inertia[a] + (.005 if a == 2 else .002)
                    meta.append((axis, *row))
                    args.append((j,stall,rpm,st,b,scale,load,p,d,SOURCES.index(source),tau/1000))
                batch = run_batch(np.asarray(args), steps)
                assert np.isfinite(batch[:,1:]).all()
                w.writerows((*x, *y) for x,y in zip(meta,np.round(batch, 8)))
                print(steps, axis, len(args), flush=True)

    summarize()
    bias_check(cases)


if __name__ == "__main__":
    main()
