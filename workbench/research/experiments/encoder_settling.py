"""Offline shaft response experiment. No DDS, motor bus or runtime configuration writes.

Run in elesim-dev: python3 -m workbench.research.experiments.encoder_settling
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / 'payload/data/models/assemblies/zed-mini/arm.physics-open.urdf'
OUT = ROOT / 'workbench/evidence/generated/encoder_settling/refined'
TICK = 2 * np.pi / 4095
DT = .001
# One normalized rotor per environment. Force input = net torque / physical inertia.
ROTOR = """<robot name="encoder">
<link name="fixed"><inertial><mass value="46.439844"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
<link name="shaft"><inertial><mass value="46.439844"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
<visual><geometry><box size="0.35944318 0.35944318 0.35944318"/></geometry></visual>
<collision><geometry><box size="0.35944318 0.35944318 0.35944318"/></geometry></collision></link>
<joint name="encoder" type="revolute"><parent link="fixed"/><child link="shaft"/>
<axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" effort="100000" velocity="1000"/>
<dynamics damping="0" friction="0"/></joint></robot>"""


def loads():
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(MODEL))
    data = model.createData()
    assert model.nq == 12 and list(model.names)[1:3] == ['j_plate_housing', 'j_housing_wedge']
    B = np.zeros((12, 4))
    B[0, 0] = -np.rad2deg(1) / 2000
    B[1, 1] = .5
    B[2:7, 2] = .2
    B[7:, 3] = -.2
    samples = {}
    for name, linear, roll, s1, s2 in [
        ('extend', -.01, 0, 0, 0), ('home', -.12, 0, -34, -34),
        ('side', -.06, 80, -18, 0),
    ]:
        q = np.r_[linear, np.deg2rad([roll] + [s1]*5 + [s2]*5)]
        inertia = np.diag(B.T @ pin.crba(model, data, q) @ B)
        gravity = B.T @ pin.computeGeneralizedGravity(model, data, q)
        print(name, inertia, gravity, flush=True)
        samples[name] = (inertia, gravity)
    return samples


def scene_for(n, dt=DT):
    import genesis as gs
    from payload.runtime.docker.sim.app.elesim_sim.rl.scene import init_genesis, create_scene, PhysicsConfig
    init_genesis('cpu')
    scene = create_scene(PhysicsConfig(dt=dt, substeps=1, max_collision_pairs=8))
    with tempfile.TemporaryDirectory() as temp:
        robot = Path(temp) / 'servo.urdf'
        robot.write_text(ROTOR)
        entity = scene.add_entity(gs.morphs.URDF(file=str(robot), fixed=True,
                                  visualization=False, default_armature=0.))
        scene.build(n_envs=n)
    return scene, entity


def check_rotor(scene, entity, n, dt=DT):
    import torch
    entity.control_dofs_force(torch.ones((n, 1)))
    scene.step()
    v = entity.get_dofs_velocity().cpu().numpy()
    assert np.allclose(v, dt, atol=1e-7), (v.min(), v.max())
    scene.reset()


# Gains are virtual output-shaft Nm/rad, Nm/(rad s), Nm s/rad, never servo registers.
AXES = ['Linear', 'Roll', 'Bend1', 'Bend2']
TESTS = ['release', 'profile', 'load_step']
GAINS = [(60, 0, 0), (60, 0, 1), (60, 300, 0), (60, 300, 1),
         (120, 0, 0), (120, 0, 1), (120, 600, 0), (120, 600, 1)]
GAINS.extend((120, 0, d) for d in (.125, .25, .5, .75, 1.5))
WINDOW = 1.5
HOLD = .100


def reference(t, distance, speed, accel):
    peak = np.minimum(speed, np.sqrt(distance * accel))
    ramp = peak / accel
    end = distance / peak + ramp
    x = np.where(t < ramp, .5 * accel * t**2,
                 np.where(t < end-ramp, peak * (t - .5*ramp),
                          distance - .5*accel*np.maximum(end - t, 0)**2))
    return x, end


def metrics(error, direction, dt, band=2):
    outside = np.abs(error) > band
    last = np.where(outside, np.arange(len(error))[:, None], -1).max(axis=0)
    settle = (last + 1) * dt
    settle[settle + HOLD > (len(error)-1)*dt + 1e-10] = np.nan
    peak = np.maximum(0, (-direction * error).max(axis=0))
    return settle, peak


def friction_torque(drive, velocity, inertia, viscous, sliding, dt):
    """Net shaft torque after viscous drag and impulse-limited dry friction."""
    free = drive - viscous * velocity
    # The static threshold is assumed to be 1.5 x the sliding torque.
    capacity = np.where(np.abs(velocity) < 1e-6, 1.5 * sliding, sliding)
    stop = free + inertia * velocity / dt
    # Breakaway immediately switches to sliding friction. Friction alone cannot
    # accelerate a moving shaft back through zero during one integration step.
    resistance = np.where(np.abs(stop) <= capacity, stop, np.sign(stop) * sliding)
    return free - resistance


def run(friction=False, half_step=False):
    import torch
    from itertools import product
    cases = loads()
    out = OUT
    gains, tests, regimes = GAINS, TESTS, ['baseline']
    if friction:
        out = OUT.parent / ('friction_half' if half_step else 'friction')
        gains = list(product((120, 180, 240), (0,), (0, .125, .25, .5, .75, 1.)))
        tests = ['release', 'profile']
        regimes = ['baseline', 'viscous', 'dry', 'combined']
    elif half_step:
        out = OUT.parent / 'half_step'
    dt = .0005 if half_step else DT
    rows = list(product(range(4), cases, tests, [-1, 1], range(len(gains)), regimes))
    n = len(rows)
    axis, pose, test, sign, variant, regime = (np.asarray(x) for x in zip(*rows))
    inertia = np.array([cases[p][0][a] for a,p,*_ in rows])
    load = np.array([abs(cases[p][1][a]) for a,p,*_ in rows])
    # Approximate 12 V straight-line DC torque-speed law, constant local inertia,
    # no contact/backlash. Rotor/drivetrain inertia is an explicit assumption.
    J = inertia + np.array([.002, .002, .005, .002])[axis]
    stall = np.where(axis == 2, 10.6, 7.3)
    drag = stall / (np.where(axis == 2, 30., 53.) * 2*np.pi/60)
    limit = stall * (2.5 / 4.4)
    kp, ki, kd = np.asarray(gains)[variant].T
    # Hypothetical extra assembly losses at the output shaft, independent of
    # the DC motor torque-speed slope above. Values are not field measurements.
    viscous = np.where(axis < 2, .80, .04) * np.isin(regime, ['viscous', 'combined'])
    sliding = np.where(axis < 2, .30, .03) * np.isin(regime, ['dry', 'combined'])
    cfg = yaml.safe_load((ROOT / 'payload/config/robot/default.yaml').read_text())['arm']
    names = ('linear','roll','seg1','seg2')
    speed = np.deg2rad([cfg['profile_vel_'+s] * 1.374 for s in names])[axis]
    accel = np.deg2rad([cfg['profile_acc_'+s] * 21.4577 for s in names])[axis]
    distance = 68 * TICK
    # Release: fixed target, displaced by 12 counts, zero velocity, no imposed load.
    # Profile: new goal, from rest, no imposed load. Load step: already on target,
    # then apply a constant torque equal to the local URDF gravity magnitude.
    external = np.where(test == 'load_step', sign * load, 0.)
    final = np.select([test=='release', test=='profile'], [sign*12, sign*68], 0)
    time = np.arange(round(WINDOW/dt)+1)*dt
    scene, entity = scene_for(n, dt)
    check_rotor(scene, entity, n, dt)
    print('Genesis ready', n, flush=True)
    trace = np.empty((len(time), n), dtype=np.int16)
    integral, derivative = np.zeros(n), np.zeros(n)
    last_error = np.where(test=='release', final*TICK, 0.)
    peak_torque = np.zeros(n)
    for i, t in enumerate(time):
        pos = entity.get_dofs_position().cpu().numpy().ravel()
        velocity = entity.get_dofs_velocity().cpu().numpy().ravel()
        if not (np.isfinite(pos).all() and np.isfinite(velocity).all()):
            raise ArithmeticError('nonfinite Genesis state')
        tick = np.rint(pos / TICK)
        if np.max(abs(tick)) > 500:
            raise ArithmeticError('shaft escaped test envelope')
        trace[i] = final - tick
        if i == 0:
            assert np.all(tick==0) and np.allclose(velocity, 0)
        if i == len(time)-1:
            break
        x, end = reference(t, distance, speed, accel)
        ref = np.where(test=='profile', sign*x, final*TICK)
        err = ref - tick*TICK
        derivative += (err-last_error - dt*derivative)/(.01+dt)
        last_error = err
        effort = kp*err + integral + kd*derivative
        net = np.clip(effort, -stall, stall) - drag*velocity
        torque = np.clip(net, -limit, limit)
        peak_torque = np.maximum(peak_torque, np.abs(torque))
        integrate = ((effort - drag*velocity - torque)*err <= 1e-10)
        integral += ki*err*dt*integrate
        net = torque - external
        if friction:
            net = friction_torque(net, velocity, J, viscous, sliding, dt)
        acceleration = net/J
        entity.control_dofs_force(torch.from_numpy(acceleration.astype('float32')[:, None]))
        scene.step()
    out.mkdir(parents=True, exist_ok=True)
    settle, peak = metrics(trace, sign, dt)
    tight, _ = metrics(trace, sign, dt, 1)
    exact, _ = metrics(trace, sign, dt, 0)
    end = np.where(test=='profile', end, 0.)
    np.savez_compressed(out / 'traces.npz', time=time, error_ticks=trace, goal_ticks=final)
    with (out / 'results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['trace','axis','posture','test','direction','kp','ki','kd','load_inertia',
                         'shaft_inertia','load_nm','profile_ms','settle_2tick_ms','settle_1tick_ms',
                         'settle_exact_ms','overshoot_ticks','last_tick_error','peak_torque_nm'] + (['regime', 'viscous_nm_s_rad', 'sliding_nm'] if friction else []))
        for j,(a,p,s,d,k,reg) in enumerate(rows):
            writer.writerow([j,AXES[a],p,s,d,*gains[k],inertia[j],J[j],external[j],round(end[j]*1000,2),
                             round(settle[j]*1000,2),round(tight[j]*1000,2),round(exact[j]*1000,2),peak[j],trace[-1,j],
                             round(peak_torque[j],4)] + ([reg, viscous[j], sliding[j]] if friction else []))
    print(out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--friction', action='store_true')
    parser.add_argument('--half-step', action='store_true')
    run(**vars(parser.parse_args()))
