"""GPU1 offline MPPI/CTS trials, one physical solve and one leg owner per tick.

Run as go2_repair_transfer.py in the staged Sim image. All paths share the
same plant, 180-tick approach, support observer, command schedule and solver.
The separate --stress cases are diagnostics and never expand the regression.
"""
import argparse
from copy import copy
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter as clock

import numpy as np


ROOT = Path(__file__).resolve().parent
CONFIG = Path('/opt/elesim/config/config.yaml')
PROFILES = {'two': ([210, 310], 410), 'four': ([210, 260, 310, 360], 410),
            'original': ([210, 390], 590)}
PATHS = ('mpc', 'mixed', 'shared', 'repair', 'shadow', 'retained', 'loaded', 'turn',
         'outside', 'catch', 'wrench')
TIMES = ('controller', 'contacts', 'physics', 'infer', 'solver', 'write', 'enter', 'exit', 'command')
STRESS = ('cancel', 'expiry', 'failure')


def cases(args):
    if args.novel:
        if args.stress or args.keys or args.profiles or args.seeds:
            raise ValueError('Do not filter or perturb the reserved handovers')
        schedules = json.loads(args.novel.read_text())['handover']
        if len(schedules) != 4:
            raise ValueError('Expected the four reserved handovers')
        for item in schedules:
            item['profile'] = 'novel'+str(len(item['edges']))
    elif args.stress:
        if args.profiles or set(args.paths) - set(PATHS[3:]) or 'retained' in args.paths:
            raise ValueError('Stress cases exercise the forced handover path only')
        schedules = [dict(profile=test, key=key, seed=seed, mu=1.,
                          edges=([210, 215, 225, 310] if test == 'cancel' else
                                 [210] if test == 'expiry' else [210, 310]),
                          n=264 if test == 'expiry' else 410)
                     for test in args.stress for key in args.keys or ['WQ', 'SE']
                     for seed in args.seeds or [1214001]]
    else:
        schedules = [dict(profile=name, key=key, seed=seed, mu=1.,
                          edges=PROFILES[name][0], n=PROFILES[name][1])
                     for name in args.profiles or PROFILES
                     for seed in args.seeds or [1214001, 1214005]
                     for key in args.keys or ['WQ', 'SE']]
    for i, item in enumerate(schedules):
        power = getattr(args, 'forward_power' if item['key'] == 'WQ' else 'backward_power', None)
        brake = args.brake
        if power is not None:
            if not 1. <= power <= 6. or args.brake not in ('transfer', 'ramp'):
                raise ValueError('Brake power requires a ramp and must be between 1 and 6')
            brake = dict(mode=args.brake, power=power)
        for path in args.paths[::1 if i % 2 == 0 else -1]:
            name = 'transfer-{profile}-{key}-{seed}-'.format(**item) + path
            yield dict(item, name=name, path=path, brake=brake, tail=220, film=args.film)


def schedule(case):
    edges, n = case['edges'], case['n']
    if (edges != sorted(set(edges)) or not 0 < edges[0] <= edges[-1] < n or
            case['key'] not in ('WQ', 'SE')):
        raise ValueError('Invalid manual handover profile')
    ticks = np.arange(n+case['tail']+1)
    cmd = np.zeros((len(ticks), 3))
    cmd[:n, 0] = .8 if case['key'] == 'WQ' else -.8
    cmd[:n, 2] = cmd[:n, 0]
    for start, end in zip(edges[::2], edges[1::2]+[n]):
        cmd[start:end, 2] = 0.
    sequence = ticks.copy()
    if case['profile'] == 'expiry':
        # Last straight packet at 214. Withhold updates through the whole
        # stop, leaving the receiver to neutralise the intent at tick 264.
        sequence[214:] = 214
    return cmd, sequence


class Meter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.infer = self.enter = self.exit = 0.
        self.calls = 0

    def watch(self, method, name):
        def timed(*args, **kwargs):
            self.calls += int(name == 'infer')
            start = clock()
            try:
                return method(*args, **kwargs)
            finally:
                setattr(self, name, getattr(self, name) + clock()-start)
        return timed


def packet_error(state, gait, sample, convert):
    """Supplementary read-only comparison. Never feed observer state into control."""
    if state is None:
        return np.zeros(8)
    packet = convert(gait, state, sample.loads)
    return np.r_[1., [np.max(abs(getattr(packet, key)-getattr(sample, key)))
                       for key in ('pos', 'rpy', 'world_velocity', 'omega', 'q', 'dq', 'feet')]]


class Bench:
    def __init__(self):
        # Only maintained staged modules and installed dependencies are imported.
        import elesim_sim.robot.go2 as go
        go.__path__.insert(0, str(ROOT))
        import go2_flat_ab as ab
        import go2_compound_trial as trial
        import go2_repair_transfer_control as control
        import go2_compound_boot as boot
        from elesim_sim import runtime
        from elesim_sim.robot.go2.home_gait import controller, diagonal, transfer
        from elesim_sim.robot.go2 import pympc_jax, pympc_solver

        trial.ab = ab
        self.ab, self.runtime, self.control, self.boot = ab, runtime, control, boot
        self.config = ab.load_app_config(str(CONFIG), mode='remote')
        self.resources = ab.build_scene()
        self.scene, self.robot, legs, _, self.arms, self.mpc, _ = self.resources
        self.c = self.mpc._controller
        self.impl = self.c._solver._solver
        if (self.c._solver.backend != 'jax_mppi' or not getattr(self.impl, '_batch_score', None)
                or (self.impl.samples, self.impl.iterations, self.impl.dt, self.impl.horizon)
                != (4096, 4, .02, 12) or self.c._dt != .01):
            raise RuntimeError('MPPI must use the original 4096x4 CUDA solver and 100 Hz loop')
        np.testing.assert_array_equal(np.asarray(legs)[ab.LEG_ORDER], self.mpc._leg_dof_idxs)
        self.gait = control.SharedGait(self.robot, ab.trial_floor, self.mpc._leg_dof_idxs)
        staged = (ab, trial, boot, control, controller, diagonal, transfer, type(self.c),
                  control.RepairFinish, control.RepairFinish.__base__)
        paths = [Path(inspect.getfile(m)).resolve() for m in staged]
        if any(ROOT not in p.parents for p in paths):
            raise RuntimeError(f'Missing staged source: {paths}')
        paths.extend(Path(inspect.getfile(m)) for m in
                     (runtime, pympc_solver, pympc_jax, type(self.c._state_reader)))
        paths.extend([CONFIG, Path(__file__), ROOT/'home_gait/diagonal_cts.pt',
                      ROOT/'home_gait/loaded_stand.npz', ab.MODEL/'robot.physics.urdf'])
        self.pins = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
        print('TRANSFER_SETUP', json.dumps(self.pins), self.c._config, flush=True)
        self.meter = Meter()
        self.audit = trial.Audit(self.robot, legs, self.c)
        diagonal.predict = self.meter.watch(control.predict_intent(diagonal.predict), 'infer')
        for name in ('enter', 'exit'):
            # Measure the entire override once, including fresh-support vetoes.
            for cls in (control.SupportedTransfer, transfer.MovingTransfer):
                original = getattr(cls, name)
                if cls is transfer.MovingTransfer:
                    # The override calls the base. Skip nested baseline timing.
                    def baseline(obj, *a, _raw=original, _wrapped=self.meter.watch(original, name), **kw):
                        return (_raw if isinstance(obj, control.SupportedTransfer) else _wrapped)(obj, *a, **kw)
                    setattr(cls, name, baseline)
                else:
                    setattr(cls, name, self.meter.watch(original, name))
        self.accepts = self.failures = 0
        self.inject = False
        self.injected = -1
        dispatch = self.impl.dispatch_control

        def checked(*args, **kwargs):
            finish, wait = dispatch(*args, **kwargs)

            def receive():
                try:
                    # Discard one actual submitted result before commit.
                    if self.inject and self.injected < 0:
                        wait()
                        self.injected = self.audit.tick
                        raise pympc_solver.NoFiniteTrajectory('injected nonfinite trajectory')
                    result = finish()
                except pympc_solver.NoFiniteTrajectory:
                    self.failures += 1
                    raise
                self.accepts += 1
                return result
            return receive, wait
        self.impl.dispatch_control = checked

    def reset(self, case):
        ab, gait, mpc, cfg = self.ab, self.gait, self.mpc, self.config
        self.inject, self.injected = False, -1
        self.impl.seed = case['seed']
        gait.style = case['path']
        gait.repair = case['path'] in self.control.REPAIRS
        gait.clear()
        mpc._home_gait = None if case['path'] == 'mpc' else gait
        self.home = ab.POSES['home']
        ab.reset_case(*self.resources, self.home)
        self.mu = self.boot.set_foot_friction(self.robot, self.c._config.physical_friction, case['mu'])
        mpc._gait_arm_home = True
        self.mover = self.runtime.SimMover(self.robot, cfg.sim_param, cfg.joint_limit, 10, 5,
                linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge',
                bend_joint_names=['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)],
                control_mode='ideal', mapping_cfg=cfg.mapping_config)
        self.mover.set_4dof_instant(*self.home)
        for tick in range(-180, 0):
            self.mover.control_4dof(*self.home)
            if mpc._home_gait is not None:
                gait.receive(None, tick)
            self.control.set_intent(mpc, (0., 0., 0.))
            mpc.step()
            self.scene.step()
            mpc.capture_physics_contacts()
        if mpc.locomotion_stage != 'stand' or mpc.fault_reason or self.audit.kind != 'position':
            raise RuntimeError('Invalid initial Stand')
        self.arm0 = ab.array(self.robot.get_dofs_position(dofs_idx_local=self.arms)).copy()
        gait.sensor_dtype = self.arm0.dtype
        self.observer = copy(gait)
        self.observer.capture_loads()
        self.stand = self.audit.output.copy()
        self.driver = self.control.ManualControl(mpc, gait, case['path'], self.stand, case['brake'])
        self.audit.reset()
        self.accepts = self.failures = 0

    def run(self, case, dest):
        self.reset(case)
        gait, meter, driver, audit = self.gait, self.meter, self.driver, self.audit
        controller, observer, mpc = self.c, self.observer, self.mpc
        cmd, sequence = schedule(case)
        total = len(cmd)-1
        rows = np.empty((total+1, 59))
        times = np.empty((total, len(TIMES)))
        sensors = np.empty((total, 3))
        writes = np.empty((total, 19))
        owners = np.empty((total, 7), dtype=int)
        history = np.empty((total, 9), dtype=int)
        packet = np.empty((total, 8))
        stage, phase, finish, reasons, pos, quat = [], [], [], [], [], []
        reason = fault = ''
        started = clock()
        for k, u in enumerate(cmd):
            arm_begin = clock()
            self.mover.control_4dof(*self.home)
            sensed = clock()
            s = observer.sample()
            measured = clock()
            if case['film'] and not k % 4:
                pos.append(self.ab.array(self.robot.get_links_pos()).reshape(-1, 3).copy())
                quat.append(self.ab.array(self.robot.get_links_quat()).reshape(-1, 4).copy())
            rows[k] = np.r_[k, s.pos[0], np.rad2deg(s.rpy[0]), int(controller._walking_recovery),
                            int(controller._brake_step is not None), int(observer.in_stand(s)),
                            s.loads[0], s.world_velocity[0], s.omega[0], s.q[0], s.dq[0], s.feet.ravel(), u]
            stage.append(mpc.locomotion_stage)
            phase.append(gait.phase if mpc._home_gait else 'mpc')
            finish.append(driver.release.phase if driver.release else '')
            if gait.reason != reason:
                reason = gait.reason
                reasons.append((k, reason))
            if (driver.fault or mpc.fault_reason or s.pos[0, 2] < .20 or abs(s.rpy[0, :2]).max() > .55):
                fault = str(driver.fault or mpc.fault_reason or 'body_envelope')
                break
            if k == total:
                break
            audit.begin(k)
            meter.reset()
            self.inject = (case['profile'] == 'failure' and k >= case['edges'][1]
                           and owners[k-1, 0] == 2)
            begin = clock()
            driver.command(int(sequence[k]), cmd[sequence[k]])
            submitted = clock()
            driver.step(audit)
            controlled = clock()
            self.scene.step()
            stepped = clock()
            mpc.capture_physics_contacts()
            captured = clock()
            observer.capture_loads()
            sensors[k] = [sensed-arm_begin, measured-sensed, clock()-captured]
            if not np.array_equal(driver.vector, u):
                raise RuntimeError(f'Unexpected intent at {k}')
            times[k] = [controlled-begin, captured-stepped, stepped-controlled, meter.infer,
                        audit.solve_time, audit.write_time, meter.enter, meter.exit, submitted-begin]
            writes[k, :7] = [audit.writes, int(audit.kind == 'position'), *audit.counts.values()]
            writes[k, 7:] = audit.output
            owners[k] = audit.record()
            history[k] = [meter.calls, gait.transfer.wait, getattr(gait.transfer, 'deferred', 0),
                          self.accepts, self.failures, driver.intent.age, int(driver.intent.expired),
                          int(driver.armed), int(driver.intent.owner_sign)]
            packet[k] = packet_error(driver.packet, gait, s, self.control.sample_packet)
            if audit.writes != 1 or audit.owner not in (1, 2, 3):
                raise RuntimeError(f'Unexpected motor writer {k}: {audit.writes} {audit.owner}')
        elapsed = clock()-started
        tmp = dest.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f, rows=rows[:k+1], case=json.dumps(case), source=owners[:k],
                    write=writes[:k], timing_names=TIMES, timing_ms=times[:k]*1000, stage=stage,
                    phase=phase, finish=finish, history=history[:k], packet_error=packet[:k],
                    infer=history[:k, 0], wait=history[:k, 1], fault=fault, reasons=json.dumps(reasons),
                    wall=elapsed, pins=json.dumps(self.pins, sort_keys=True), arm0=self.arm0,
                    mu=self.mu, stand=self.stand, pos=pos, quat=quat, injected=self.injected,
                    links=[link.name for link in self.robot.links], extra_ms=1000*sensors[:k])
        tmp.replace(dest)
        print('TRANSFER_RESULT', case['name'], k, round(elapsed, 3), 'fault', fault,
              'owners', np.unique(owners[:k, 0], return_counts=True), 'stage', stage[-1],
              'home100', bool(k == total and rows[k-99:k+1, 9].all()), 'injected', self.injected,
              'packet_delta', packet[:k, 1:].max(initial=0.), reasons, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--paths', nargs='+', choices=PATHS, default=['mpc', 'mixed', 'repair', 'retained'])
    parser.add_argument('--profiles', nargs='+', choices=PROFILES)
    parser.add_argument('--keys', nargs='+', choices=['WQ', 'SE'])
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--brake', choices=['transfer', 'guard', 'ramp', 'landing'], default='transfer')
    parser.add_argument('--forward-power', type=float)
    parser.add_argument('--backward-power', type=float)
    parser.add_argument('--film', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--novel', type=Path)
    mode.add_argument('--stress', nargs='+', choices=STRESS)
    args = parser.parse_args()
    plans = list(cases(args))
    args.out.mkdir(exist_ok=True, parents=True)
    bench = Bench()
    for case in plans:
        dest = args.out/(case['name']+'.npz')
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                if case != json.loads(str(old['case'])) or bench.pins != json.loads(str(old['pins'])):
                    raise ValueError(f'Existing incompatible output {dest}')
            continue
        bench.run(case, dest)


if __name__ == '__main__':
    main()
