"""Replay delivered v10 features at 20 ms while holding the physical path fixed."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from .go2_gen2_deadline_pitch_authority import analyze, PITCH, require
from ..experiments.go2_gen2_actor import Actor, FEATURES


class Recorder(Actor):
    def __init__(self):
        self.reset()
        self.record = {}

    def features(self, k, s, side):
        self.record[k] = super().features(k, s, side)
        # Actor.step updates history, then skips action selection on None.
        return None


def features(z, end):
    history = Recorder()
    obs, phases, sensors = z["robust_feedback"], z["robust_phase"], z["rl_sensors"]
    require(len(obs) == len(phases) == len(sensors) >= end, "short sensor history")
    for k in range(end):
        row = sensors[k]
        require(row[0] == k and row[1] == int(row[1]), "invalid sensor clock")
        history.observe(k, int(row[1]), row[2:14], row[14:])
        history.step(k, brake._support(obs[k]), obs[k, :3], phases[k], None)
    for choice in z["rl_options"]:
        if choice[0] < end:
            np.testing.assert_allclose(history.record[int(choice[0])], choice[7:],
                                       rtol=0., atol=1.e-6)
    return history.record


def timing(rows, start, differences):
    rear = rows[start:start+24, 12:14]
    require(rear.shape == (24, 2) and np.isfinite(rear).all(), "invalid load trace")
    low = np.flatnonzero((rear <= 5.).all(axis=1))
    changed = np.flatnonzero(np.asarray(differences)[:, 0] > 1.e-7)
    # rows[k] precedes motor write k. An action at the first low sample is late.
    return dict(first_low_ms=10*int(low[0]) if low.size else None,
                first_change_ms=10*int(changed[0]) if changed.size else None,
                pre_low_nm=max((d[0] for d in differences[:low[0]]), default=0.)
                if low.size else None)


def replay(z, start, weights):
    info = brake.window(z, start, weights)
    require(info["complete"], "incomplete brake window")
    obs, opts, ids = z["robust_feedback"], z["rl_options"], z["rl_index"]
    goals, rows, writes = z["robust_targets"], z["rows"], z["write"]
    live = features(z, start + 24)
    deltas = [goals[start-1, 14:26]] * 3
    differences, changes = [], []
    for k in range(start, start+24):
        if k % 2 == 0:
            idx = int(ids[k//2, brake.BRAKE])
            raw = np.zeros((3, 12))
            if idx >= 0:
                held = opts[idx]
                current = live[k]
                unbounded = current.copy()
                unbounded[PITCH] = obs[k, 4]/.11
                gains = np.tanh([held[2], weights @ current, weights @ unbounded])
                raw = np.outer(gains, brake._basis(obs[k]))
                changes.append(weights * (current-held[7:]))
            deltas = [brake.bounded(r, d) for r, d in zip(raw, deltas)]
        np.testing.assert_allclose(deltas[0], goals[k, 14:26], rtol=2.e-6, atol=1.e-9)
        tau = np.stack([brake._torque(goals[k, 26:38]+d, rows[k]) for d in deltas])
        np.testing.assert_allclose(tau[0], writes[k, -12:], rtol=1.e-7, atol=4.e-6)
        differences.append(np.max(abs(tau[1:]-tau[0]), axis=1))
    require(bool(changes), "no active brake action")
    influence = np.max(np.abs(changes), axis=0)
    return dict(start=start, active=len(changes), peak_original_nm=info["peak_nm"],
                refresh_nm=max(d[0] for d in differences),
                refresh_unclip_nm=max(d[1] for d in differences),
                peak_ms=10*int(np.argmax(np.asarray(differences)[:, 0])),
                peak_logit_delta=dict(zip(FEATURES, influence)), **timing(rows, start, differences))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("base", type=Path)
    print(json.dumps(analyze(cli.parse_args().base, replay), allow_nan=False, indent=2))
