"""Instrumented, simulation-only D100 replay from a measured post-scan pose.

Run as a staged workbench worker in the matching Sim image. The baseline
uses the run39 stand/no-teleop paths and the installed leg controller.
"""
import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_repair_pivot_control as repair
else:
    import go2_repair_pivot_control as repair


CONFIG = Path('/opt/elesim/config/config.yaml')
EXPECTED = {
    'config.yaml': 'c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565',
    'snapshot.npz': '39039f0756b9934de443e0ccbdbcb8fc8592bc3825c2308df8f077d8b238a026',
    'controller.py': '0cb0bbcff52123a5aaa88742130d0bc97b98e223115d19bb99e2bc9ce4a1be2e',
    'entry_steps.py': '961f9aae3a21d3f05e62c32c7e40d102b1ada9964ad997c559e5988d23cd5778',
    'pympc_controller.py': 'fcb70fa09ca9cc84127a95a4ceb86aafed256151cd8814561d543e422daa103e',
    'pympc_jax.py': '9da55d9f95c6a8c803ddec813613aac49a413cc0ad9065ec5526a4ead3dce13a',
    'pivot_015_short.npz': repair.SHORT_HASH,
}
PATHS = ('gated', 'direct', 'delayed', 'hold', 'repair', 'reject', 'handoff')
PILOT_STOP = .085
HOME_RELEASE = .8*(.5+.24) + PILOT_STOP
GOAL = np.deg2rad(-18.16)


def parking_yaw(yaw):
    """Replay the turn-only Pilot limits assuming free swept segments.

    The grasp approach and any translation overlap require the real Pilot.
    """
    error = np.arctan2(np.sin(GOAL-yaw), np.cos(GOAL-yaw))
    if abs(error) <= PILOT_STOP:
        return 0., 'brake'
    speed = min(.15, max(.055, .8*abs(error)))
    request = ('cw' if error < 0 else 'ccw') if abs(error)>HOME_RELEASE else 'brake'
    return float(np.sign(error)*speed), request


def pin_data(paths):
    pins = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    mismatch = [name for name, value in EXPECTED.items() if pins.get(name) != value]
    if mismatch:
        raise ValueError('Changed replay inputs: '+', '.join(mismatch))
    return pins


def preload(snapshot, kp, forward):
    """Approximate the missing previous joint command from recorded vertical loads."""
    rot = Rotation.from_quat(snapshot['quat_wxyz'][[1, 2, 3, 0]])
    tau = []
    for i, q in enumerate(snapshot['q_leg_major'].reshape(4, 3)):
        def height(angles):
            return rot.apply(forward(i, angles))[2]
        dz = np.array([(height(q+e)-height(q-e))/2.e-6 for e in np.eye(3)*1.e-6])
        tau.extend(-snapshot['loads'][i]*dz)
    return snapshot['q_leg_major'] + np.array(tau)/kp


def measured_entry(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Changed entry snapshot')
    with np.load(path, allow_pickle=False) as archive:
        s = dict(archive)
    if (not s['home_enabled'] or str(s['request'])!='cw' or not str(s['segment'])
            or s['contact_history'].shape!=(3,4,3) or not np.all(s['contact_history'][:,:,2]>5.)
            or not np.array_equal(s['command'],[0.,0.,-.15])
            or s['leg_target'].shape!=(12,) or s['rng'].shape!=(2,)
            or len(s['qpos'])!=len(s['dq_full'])+1 or s['indices'].shape!=(12,)
            or not all(np.isfinite(v).all() for v in s.values() if v.dtype.kind in 'fiu')):
        raise ValueError('Incomplete supported clockwise entry')
    np.testing.assert_array_equal(s['qpos'][s['indices']+1],s['q_leg_major'])
    np.testing.assert_array_equal(s['dq_full'][s['indices'].reshape(4,3).T.ravel()],s['dq'])
    return s


class PivotBench:
    def __init__(self, source, measured=None):
        import go2_flat_ab as ab
        import go2_compound_trial as trial
        from go2_compound_boot import set_foot_friction
        from elesim_sim import runtime
        from elesim_sim.robot.go2 import pympc_controller, pympc_jax
        from elesim_sim.robot.go2.home_gait import controller, entry_steps, equations
        from elesim_sim.robot.go2.foot_workspace import foot_position_body

        self.ab, self.runtime = ab, runtime
        self.controller = controller
        self.set_friction = set_foot_friction
        self.forward = foot_position_body
        trial.ab = ab
        snap, profile = source/'snapshot.npz', source/'pivot_015_short.npz'
        self.pins = pin_data([CONFIG, snap, profile, Path(__file__)] + [
            Path(inspect.getfile(m)) for m in (controller, entry_steps, equations, pympc_controller,
                                               pympc_jax, runtime, repair, ab, trial)])
        self.snap = dict(np.load(snap, allow_pickle=False))
        self.measured = measured is not None
        if self.measured:
            self.snap = measured_entry(source/'entry.npz',measured)
            self.pins['entry.npz'] = measured
        self.short = np.load(profile, allow_pickle=False)['params']
        self.home = self.snap['arm']
        self.segment = str(self.snap['segment'])
        self.cfg = ab.load_app_config(str(CONFIG), mode='remote')
        self.res = ab.build_scene()
        self.scene, self.robot, self.legs, self.names, self.arms, self.mpc, _ = self.res
        self.c = self.mpc._controller
        self.impl = self.c._solver._solver
        print('PINS', self.pins, flush=True)
        if ((self.impl.samples, self.impl.iterations, self.impl.dt, self.impl.horizon) != (4096, 4, .02, 12)
                or not getattr(self.impl, '_batch_score', None)
                or self.c._solver.backend != 'jax_mppi'):
            raise RuntimeError('MPPI comparison requires original 4096x4 CUDA scoring')
        self.audit = trial.Audit(self.robot, self.legs, self.c)
        # Audit completion separately. A receive attempt can raise before
        # last_cost, the RNG and the existing warm start are committed.
        dispatch = self.impl.dispatch_control

        def counted(*args, **kw):
            finish, wait = dispatch(*args, **kw)

            def complete():
                try:
                    response = finish()
                except pympc_jax.NoFiniteTrajectory:
                    self.no_finite += 1
                    raise
                self.accepts += 1
                return response
            return complete, wait

        self.no_finite = self.accepts = 0
        self.impl.dispatch_control = counted
        args = (self.robot, ab.trial_floor, self.mpc._leg_dof_idxs)
        self.watch = controller.HomeGait(*args)
        self.old = controller.HomeGait(*args)
        start = perf_counter()
        self.fixed = repair.automatic_pivot(*args, source=source)
        self.preparation_ms = 1000*(perf_counter()-start)

    def reset(self, seed, path, friction):
        ab, c, mpc, robot, s = self.ab, self.c, self.mpc, self.robot, self.snap
        self.impl.seed = seed
        mpc._home_gait = None
        for gait in (self.old, self.fixed, self.watch):
            gait.clear()
        self.gait = self.fixed if path in ('repair', 'reject', 'handoff') else self.old
        ab.reset_case(*self.res, self.home)
        self.mu = self.set_friction(robot, c._config.physical_friction, friction)
        m = self.mover = self.runtime.SimMover(
            robot, self.cfg.sim_param, self.cfg.joint_limit, 10, 5,
            linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge',
            bend_joint_names=['j_wedge_node0'] + [f'j_node{i}_node{i+1}' for i in range(9)],
            control_mode='ideal', mapping_cfg=self.cfg.mapping_config)
        m.set_4dof_instant(*self.home)
        for _ in range(180):
            m.control_4dof(*self.home)
            mpc.set_planar_velocity(0., 0., 0.)
            mpc.step()
            self.scene.step()
            mpc.capture_physics_contacts()
        if mpc.locomotion_stage != 'stand' or mpc.fault_reason:
            raise RuntimeError('preparatory stand unavailable')
        # Genesis compiles the contact query on first use. Pay and measure that
        # once while a real stand is available. Clear every cached observation.
        start = perf_counter()
        self.gait.capture_loads()
        self.gait.solved_loads = None
        self.warm_contact_ms = 1000*(perf_counter()-start)
        q = ab.array(robot.get_qpos()).copy()
        if self.measured:
            if not np.array_equal(s['indices'],c._leg_dof_idxs) or s['qpos'].shape!=q.shape:
                raise ValueError('The captured and simulated robots differ')
            q,dq = s['qpos'].copy(),s['dq_full'].copy()
        else:
            q[:3], q[3:7] = s['pos'], s['quat_wxyz']
            q[np.array(self.legs)+1] = s['q']
            actuated = [i for name, i in zip(self.names, self.arms) if not name.startswith('j_gripper_')]
            if len(actuated) != 12:
                raise RuntimeError('unexpected arm order')
            q[np.array(actuated)+1] = s['arm12_assumed']
            dq = np.zeros_like(ab.array(robot.get_dofs_velocity()))
            dq[:3], dq[3:6] = s['world_velocity'], s['omega_world']
        self.scene.reset()
        robot.set_qpos(q)
        robot.set_dofs_velocity(dq)
        c._apply_physics_params()
        self.mu = self.set_friction(robot, c._config.physical_friction, friction)
        if not np.allclose(self.mu, .8*friction):
            raise RuntimeError('foot contact property did not transfer')
        c._set_stand_actuation()
        c._standing_q = (s['leg_target'].copy() if self.measured else
                         preload(s,float(c._config.stand_kp),self.forward))
        c._stance_hold = c._stance_hold_sample = None
        c._stance_hold_enabled = True
        if self.measured:
            self.impl._key = self.impl._jax.device_put(s['rng'],self.impl.device)
            self.impl._mean = (self.impl._jax.device_put(s['warm_start'].astype(np.float32),self.impl.device)
                               if s['warm_start'].size else None)
        else:
            m.set_4dof_instant(*self.home)
        robot.control_dofs_position(c._standing_q, dofs_idx_local=c._leg_dof_idxs)
        mpc._home_gait = self.gait if path in ('gated', 'repair', 'reject', 'handoff') else None
        mpc._gait_arm_home = True
        # Replay initial conditions once, never teleport or inject loads after k=0.
        self.watch.solved_loads = s['loads'][None].copy() if self.measured else np.zeros((1, 4))
        self.audit.reset()
        self.no_finite = self.accepts = 0
        self.saved = c._standing_q.copy()
        np.testing.assert_allclose(self.watch.sample().q[0], s['q'], atol=2.e-6)
        if self.measured:
            np.testing.assert_allclose(self.watch.sample().dq[0],s['dq'],atol=2.e-6)
        if self.gait.solved_loads is not None:
            raise RuntimeError('stale contact feedback')
        self.gait.reject_for_test = path == 'reject'

    def command(self, yaw):
        """Equivalent to the b34 run39 setter/step for non-manual commands.

        The isolated fixture has neither a posture transition nor CTS fallback.
        The installed controller handles sensor reads, MPC and motor actuation.
        """
        mpc, c, gait = self.mpc, self.c, self.mpc._home_gait
        if mpc._mirror or mpc._posture_hold or mpc._posture_transition is not None:
            raise RuntimeError('unsupported fixture mode')
        moving = abs(yaw) > 1.e-6
        admitted = gait and (gait.phase in ('entry', 'travel', 'brake', 'landing') or (
            gait.phase == 'idle' and gait.request in self.controller.DIRECTION
            and mpc._gait_arm_home and c.locomotion_stage == 'stand'))
        mpc._gait_moving = moving
        c.set_command(self.controller.Go2Command(yaw_rate=0. if admitted else yaw))
        if hasattr(c, 'set_arm_q'):
            c.set_arm_q(mpc._arm_q)
        if not (gait and gait.drive(c, mpc._gait_arm_home, moving)):
            c.step()

    def capture(self):
        gait = self.mpc._home_gait
        if gait and (gait.phase == 'entry' or gait.active):
            gait.capture_loads()
        self.c.capture_physics_contacts()

    def run(self, path, seed, dest, args):
        self.reset(seed, path, args.mu)
        c, g, a = self.c, self.gait, self.audit
        data = {}

        def log(**values):
            for name, value in values.items():
                data.setdefault(name, []).append(np.array(value, copy=True))

        first = begin = release = blocked = tail = -1
        handoff = path == 'handoff'
        limit = 1350+args.motion+220 if path == 'repair' else 3100 if handoff else 250
        delay = {'delayed': 2, 'hold': limit}.get(path, 0)
        abort = ''
        film = args.film
        links = [l.name for l in self.robot.links]
        rng = np.asarray(self.impl._key).copy()
        mean = np.array([]) if self.impl._mean is None else np.asarray(self.impl._mean).copy()
        launch = perf_counter()
        for k in range(limit+1):
            tick_start = perf_counter()
            self.mover.control_4dof(*self.home)
            arm_time = perf_counter()-tick_start
            st = self.watch.sample()
            log(pos=st.pos[0], rpy=np.rad2deg(st.rpy[0]), q=st.q[0], dq=st.dq[0], tick=k,
                vel=st.world_velocity[0], omega=st.omega[0], feet=st.feet[0], loads=st.loads[0],
                stand=self.watch.in_stand(st), planted=st.planted())
            if film and k % 4 == 0:
                log(frame_tick=k, link_pos=self.ab.array(self.robot.get_links_pos()).reshape(-1, 3),
                    link_quat=self.ab.array(self.robot.get_links_quat()).reshape(-1, 4))
            if self.mpc.fault_reason:
                abort = str(self.mpc.fault_reason)
                break
            if st.pos[0, 2] < .20 or abs(st.rpy[0, :2]).max() > .55:
                abort = 'body_envelope'
                break
            if k >= limit or (tail >= 0 and k >= tail+220) or (blocked >= 0 and k >= blocked+250):
                break
            if path == 'repair' and begin >= 0 and k >= begin+args.motion and release < 0:
                release = tail = k
            w = 0. if k < delay or release >= 0 else -.15
            req = 'cw' if w else 'brake'
            if handoff and tail < 0:
                w, req = parking_yaw(st.rpy[0, 2])
                if req=='brake' and release<0:
                    release = k
                if not w:
                    tail = k
            if self.mpc._home_gait is not None:
                g.receive(req, k, self.segment if req!='brake' else 'park-brake')
            a.begin(k)
            before, calls = g.phase, a.controller_calls
            if getattr(args,'original_route',False) and g.entry_steps is not None:
                # Consume the single retry budget without changing any placement.
                g.entry_steps.replanned = True
            start = perf_counter()
            self.command(w)
            elapsed = perf_counter()-start
            goal = c._command_shaper.target.yaw_rate
            if goal and first < 0:
                first = k
            if a.writes != 1:
                raise RuntimeError(f'expected one leg motor output at {k}, got {a.writes}')
            source = 'MPC' if a.controller_calls > calls else 'Home'
            if source == 'Home' and g.tick and begin < 0:
                begin = k
            if getattr(g, 'blocked', None) and blocked < 0:
                blocked = k
            force = np.array(c._forces, copy=True).reshape(4, 3)
            gait = c._contact_gait
            scale = c._torque_scale() if c._pose_stage == 'walk' else 0.
            entry = getattr(g, 'entry_log', None)
            step = getattr(entry, 'leg', None)
            log(phase0=before, phase=g.phase, reason=g.reason, home_outputs=g.tick,
                writer=source, pose=c._pose_stage, kind=a.kind, out=a.output, requested=w,
                yaw_target=goal, shaped=c._cmd.yaw_rate, confirmed=gait.confirmed, shares=gait.load,
                solver_z=force[:, 2], target_z=force[:, 2]*gait.load*scale, observed=gait.observed_normal,
                recovery=c._walking_recovery, submits=a.counts['submit'], receives=a.counts['receive'],
                solve_ms=1000*a.solve_time, ctrl_ms=1000*elapsed,
                accepted_count=self.accepts, no_finite=self.no_finite, home_request=req,
                cost=getattr(self.impl, 'last_cost', np.nan) if self.accepts else np.nan,
                entry_leg=step if step is not None else -1, entry_steps=getattr(entry, 'steps', 0),
                entry_age=getattr(entry, 'ticks', 0), entry_margin=getattr(entry, 'margin', np.nan),
                search_ms=getattr(entry, 'search_ms', 0.) if g.entry_steps is not None else 0.,
                writes=a.writes, owner_calls=a.controller_calls, source_tick=a.source,
                last_submit=a.submitted, accepted=a.accepted)
            start = perf_counter()
            self.scene.step()
            physics_ms = 1000*(perf_counter()-start)
            start = perf_counter()
            self.capture()
            log(contact_ms=1000*(perf_counter()-start), physics_ms=physics_ms, arm_ms=1000*arm_time)
            self.watch.capture_loads()
            log(bench_ms=1000*(perf_counter()-tick_start))
        wall_ms = 1000*(perf_counter()-launch)
        print('PIVOT_RESULT', dest.stem, 'ticks', k, 'first', first, 'begin', begin, 'release', release,
              'blocked', blocked, 'reason', g.reason, 'fault', abort, flush=True)
        with dest.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, **data, path=path, seed=seed, first=first, begin=begin,
                                release=release, blocked=blocked, fault=abort, delay=delay,
                                tail=tail, rng=rng, warm_start=mean, prep_ms=self.preparation_ms,
                                warm_contact_ms=self.warm_contact_ms, wall_ms=wall_ms,
                                preload=self.saved, mu=self.mu, pins=json.dumps(self.pins),
                                motion=args.motion, links=links, exact_dynamic_state=False,
                                original_route=getattr(args,'original_route',False))
        dest.with_suffix('.partial').replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('/out'))
    ap.add_argument('--source', type=Path, default=Path('/trial/d100'))
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--paths', default=','.join(PATHS))
    ap.add_argument('--motion', type=int, default=817)
    ap.add_argument('--mu', type=float, default=1.)
    ap.add_argument('--tag', default='dev')
    ap.add_argument('--film', action='store_true')
    ap.add_argument('--entry-digest')
    ap.add_argument('--original-route', action='store_true')
    ap.add_argument('--paired-entry',action='store_true')
    args = ap.parse_args()
    paths = args.paths.split(',')
    if (not set(paths).issubset(PATHS) or not args.tag.replace('_', '').isalnum()
            or args.motion < 10 or not .9 <= args.mu <= 1.1):
        ap.error('invalid path, tag, duration or friction')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.entry_digest and paths!=['repair']:
        ap.error('measured entry is limited to isolated pivot and brake')
    bench = PivotBench(args.source,args.entry_digest)
    if args.paired_entry:
        if (not args.entry_digest or args.original_route or args.seeds!=str(int(bench.snap['seed']))):
            ap.error('paired entry requires one recorded seed')
        study = json.loads((args.source.parent/'plans/pairedEntry.json').read_text())
        if len(study)!=6 or len({c['name'] for c in study})!=6:
            raise ValueError('Invalid capture pairs')
        for i,item in enumerate(study):
            args.mu, args.original_route = item['mu'],item['original_route']
            if (not .90<=args.mu<=1.10 or not item['name'].replace('-','').isalnum()
                    or not isinstance(args.original_route,bool)
                    or (i%2 and (study[i-1]['mu']!=args.mu or study[i-1]['original_route']==args.original_route))):
                raise ValueError('Invalid matched friction or controller')
            dest=args.out/(item['name']+'.npz')
            if dest.exists():
                raise FileExistsError(dest)
            bench.run('repair',int(args.seeds),dest,args)
        return
    for seed in map(int, args.seeds.split(',')):
        for path in paths:
            dest = args.out/f'pivot-{args.tag}-{seed}-{path}.npz'
            if dest.exists():
                with np.load(dest, allow_pickle=False) as z:
                    if (json.loads(str(z['pins'])) != bench.pins or int(z['motion']) != args.motion
                            or bool(z.get('original_route',False))!=args.original_route
                            or not np.allclose(z['mu'], .8*args.mu)):
                        raise RuntimeError('existing case has different inputs, use a new tag')
                continue
            bench.run(path, seed, dest, args)


if __name__ == '__main__':
    main()
