"""Measure the free-standing Go2 under a shifting arm load in CPU Genesis.

Run as a module with the Sim and protocol source roots on PYTHONPATH.
No walking, external pose commands, Hug preparation or DDS participants.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_protocol import default_start_sim_q, perception_ready_sim_q
from .hug_sim_scene import fixture, joint_row, pose, save, setup


def ramp(t):
    u = min(1., max(0., t / 3.))
    return u * u * (3. - 2. * u)


def sample(sim, t):
    controller = sim.go2._controller
    position, matrix = pose(sim.go2_entity)
    tilt = math.degrees(math.atan2(np.linalg.norm(matrix[:2, 2]), matrix[2, 2]))
    hold = controller._stance_hold
    reference = None if hold is None else hold.position
    return dict(t=t, xyz=position.tolist(), tilt_deg=tilt,
                rpy_deg=Rotation.from_matrix(matrix).as_euler('xyz', degrees=True).tolist(),
                normal_n=controller._normal_contact_forces().tolist(),
                hold_active=hold is not None,
                reference_m=None if reference is None else reference.tolist(),
                shift_m=None if hold is None else hold.shift.tolist(),
                turn_rad=None if hold is None else hold.turn.tolist(),
                stage=sim.go2.locomotion_stage, fault=sim.go2.fault_reason,
                measured=joint_row(sim.mover.measured_4dof_q()).tolist())


def run(start, output):
    _, bundle, profile = setup()
    home_q = default_start_sim_q(bundle.mapping_config)
    home = joint_row(home_q)
    ready = joint_row(perception_ready_sim_q(bundle.mapping_config))
    assert not np.allclose(home, ready)
    initial, opposite = (home, ready) if start == 'home' else (ready, home)
    boot = []
    sim, _, _, dt, _ = fixture(bundle, profile, initial_q=None if start == 'home' else ready, cylinder=False,
                                on_settle_step=lambda sim, t: boot.append(sample(sim, t)))
    rows = [boot[-1]]
    for i in range(round(44. / dt)):
        t = 4. + i * dt
        q = initial + (opposite - initial) * (ramp(t - 20.) - ramp(t - 34.))
        sim.mover.control_4dof(*q)
        sim.step()
        rows.append(sample(sim, 4. + (i + 1) * dt))

    summary = dict(start=start, boot_peak_deg=max(r['tilt_deg'] for r in boot),
                   level_start_s=next((r['t'] for r in boot if r['hold_active']), None),
                   position_lock_s=next((r['t'] for r in boot if r['reference_m'] is not None), None),
                   peak_deg=max(r['tilt_deg'] for r in rows),
                   move_peak_deg=max(r['tilt_deg'] for r in rows if r['t'] >= 20.),
                   min_foot_n=min(min(r['normal_n']) for r in rows))
    # From the perception pose, exercise a real scene reset with no Home move.
    reset = None
    if start == 'perception':
        sim.reset_environment(mapping_cfg=bundle.mapping_config)
        reset = dict(command=joint_row(sim.mover.current_4dof_q()).tolist(),
                     initial=joint_row(sim.mover.measured_4dof_q()).tolist())
        for _ in range(round(4. / dt)):
            sim.apply_sim_q(sim._spawn_hold_q)
            sim.step()
        reset['settled'] = sample(sim, 4.)
    save(output, dict(summary=summary, dt=dt, boot=boot, data=rows, reset=reset))
    print(summary, flush=True)
    assert summary['position_lock_s'] is not None
    assert all(r['reference_m'] == rows[0]['reference_m'] for r in rows)
    assert all(r['stage'] == 'stand' and not r['fault'] and r['hold_active'] for r in rows)
    assert summary['min_foot_n'] > 5.
    assert summary['peak_deg'] < 1.
    # A stationary or disconnected arm must not pass a load-change test.
    for t, goal in ((20., initial), (34., opposite), (48., initial)):
        row = min(rows, key=lambda r: abs(r['t'] - t))
        assert np.all(abs(np.array(row['measured']) - goal) <= [.001, .015, .015, .015])
    if reset is not None:
        for q in (reset['command'], reset['initial'], reset['settled']['measured']):
            assert np.all(abs(np.array(q) - home) <= [.001, .015, .015, .015]), q
        assert reset['settled']['hold_active'] and not reset['settled']['fault']
        assert reset['settled']['tilt_deg'] < 1.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', required=True, choices=('home', 'perception'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.start, args.output)
