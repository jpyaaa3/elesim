"""Offline 100 Hz Go2 comparison. Run from a run-specific staged Sim source tree."""
import argparse
from hashlib import sha256
import inspect
import json
import os
import re
from pathlib import Path
from time import perf_counter as clock
import numpy as np

ORDER = 'WQ SE WE SQ AQ AE DQ DE'.split()


def supported_training(case):
    """Only the registered gen2 arm paths may train with the common brake."""
    dynamic = bool(case.get("dynamic"))
    if dynamic:
        supported = (case.get("gen2_dynamic_support") in ("gravity", "inverse", "friction",
                                                          "viscous", "carriage", "proximal")
                     and "gen2_walk_support" not in case and case.get("gen2_first") is True)
    else:
        supported = (case.get("gen2_walk_support") == "gravity"
                     and "gen2_dynamic_support" not in case and case.get("gen2_ideal") is True)
    return (supported and case.get("arm_diagnostics") is True
            and case.get("gen2_terminal") == "angular135" and case.get("split") == "train"
            and case.get("robust", {}).get("mode") == "gen2"
            and case.get("ablate") is None)


def resume_before_placement(mode, release, entry, tick, command):
    return (mode=="resume" and release is not None and 0<tick-release<24
            and entry is None and tick%2==0 and bool(np.any(command)))


def instrumented_domain(case):
    return (case.get('suite') in ('E2','E4') or
            (case.get('suite') == 'E1' and case.get('group') in ('H','P','X')))


def registration(spec, worker_hash, legacy_freeze):
    """Separate trial provenance from the controller's accessible specification."""
    case = spec.copy()
    meta = case.pop('evidence', None)
    if meta is None:
        return case, dict(plan_hash=worker_hash, freeze=legacy_freeze)
    if (legacy_freeze or 'train_block' in case or set(meta) != {
            'case_id', 'role', 'freeze', 'plan_hash', 'policy_sha256'}):
        raise ValueError('Invalid registered identification')
    for key in ('case_id', 'role'):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', meta[key]):
            raise ValueError('Invalid trial identity')
    for key in ('freeze','plan_hash','policy_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', meta[key]):
            raise ValueError('Missing precommitted digest')
    if case['name'] != meta['case_id']+'--'+meta['role']:
        raise ValueError('Trial name does not match its registration')
    if case.get('command_history'):
        role = meta['role']
        mask = role if role in ('off', 'off_walk', 'off_prebrake', 'off_decel', 'off_land') else None
        if (case.get('robust', {}).get('mode') != 'context' or not case.get('boot')
                or not case.get('guarded_landing') or case.get('ablate') != mask):
            raise ValueError('Missing deterministic actor or wrong intervention on common support')
    if 'robust' in case:
        actor = case['robust']
        if (set(actor) != {'mode', 'path', 'sha256'} or actor['mode'] not in ('actor', 'binary', 'context')
                or actor['sha256'] != meta['policy_sha256']):
            raise ValueError('Expected exact deterministic policy')
    return case, dict(meta, worker_plan_sha256=worker_hash)


def command(key):
    return np.array([.8*(('W' in key)-('S' in key)), .35*(('A' in key)-('D' in key)),
                     .8*(('Q' in key)-('E' in key))])


def cases(paths):
    return [dict(key=k, path=p, name=f'ref-{p}-{k}') for p in paths for k in ORDER]


class Audit:
    def __init__(self, robot, legs, controller):
        self.legs = legs
        self.controller=controller
        self.reset()
        for kind in ('position', 'force'):
            name = 'control_dofs_' + kind
            setattr(robot, name, self.writer(getattr(robot, name), kind))
        if controller:
            solver = controller._solver
            for name in ('solve','dispatch_measured','prepare_prediction'):
                setattr(solver, name, self.wrap(getattr(solver, name), name))
            impl = solver._solver
            impl.dispatch_control = self.wrap(impl.dispatch_control, 'submit')
            controller.step=self.wrap(controller.step,'mpc')

    def reset(self):
        self.counts = dict(solve=0, dispatch_measured=0, prepare_prediction=0, submit=0, receive=0)
        self.writes = 0
        self.output = np.zeros(12)
        self.kind = ''
        self.tick=self.submitted=self.accepted=self.source=-1
        self.owner=0
        self.controller_calls=0
        self.write_time=0.
        self.solve_time=0.

    def begin(self,k):
        self.tick=k
        self.writes=self.owner=0
        self.write_time=self.solve_time=0.

    def record(self):
        # Source tick is the last force committed, including lookahead received
        # now and work supplied on an earlier contact tick.
        return [self.owner,self.controller_calls,self.submitted,self.accepted,
                self.source if self.owner==1 and self.kind=='force' else -1,
                int(getattr(self.controller,'_prediction',None) is not None),
                int(getattr(self.controller,'_faulted',False))]

    def writer(self, method, kind):
        def capture(target, *args, **kw):
            start=clock()
            idx = kw.get('dofs_idx_local')
            if idx is not None and len(idx)==12:
                self.kind = kind
                self.writes += 1
                self.output = ab.array(target).reshape(12).copy() if hasattr(target,'detach') else np.array(target).reshape(12).copy()
            result=method(target,*args,**kw)
            if idx is not None and len(idx)==12:
                self.write_time+=clock()-start
            return result
        return capture

    def wrap(self, method, name, ticket=None):
        def counted(*args,**kw):
            if name=='mpc':
                self.controller_calls+=1
                self.owner=1
                return method(*args,**kw)
            self.counts[name] += 1
            begin=clock()
            result = method(*args,**kw)
            if name in ('solve','dispatch_measured','prepare_prediction','receive'):
                self.solve_time+=clock()-begin
            if name=='submit':
                self.submitted=self.tick
            elif name=='receive':
                self.accepted,self.source=ticket
            elif name=='solve':
                self.accepted,self.source=self.counts['submit'],self.tick
            receipt=(self.counts['submit'],self.tick)
            if name == 'dispatch_measured':
                return self.wrap(result,'receive',receipt)
            if name == 'prepare_prediction':
                return self.wrap(result[0],'receive',receipt),result[1]
            return result
        return counted


def run(resources, gait, audit, case, out):
    launch=clock()
    case, evidence = registration(case, plan_hash, freeze)
    # Strip the disturbance schedule before creating any actor or controller.
    impacts = case.get("gen2_impacts")
    if "gen2_impacts" in case and not isinstance(impacts, dict):
        raise ValueError("invalid impact plan")
    case.pop("gen2_impacts", None)
    scene, robot, legs, names, arms, mpc, initial = resources
    c = mpc._controller
    path = case['path']
    n = case.get('n',350)
    tail = case.get('tail',220)
    stop_tick = case.get('training_limit', n+tail)
    if 'training_limit' in case and (case.get('split')!='train' or 'train_block' not in case
                                     or not 0 < stop_tick <= n+tail):
        raise ValueError('Only a registered training batch can truncate a rollout')
    home = ab.POSES[case.get('pose','home')]
    held_trace = None
    if "gen2_carry" in case:
        from go2_gen2_carry import HeldTrace, validate
        home = validate(case)
        held_trace = HeldTrace(ab, robot, arms, case)
    solver_meta={}
    if path=='A':
        impl=c._solver._solver
        impl.seed = case.get('seed',1215000)
        solver_meta=dict(samples=impl.samples,iterations=impl.iterations,seed=impl.seed,
                         dt=impl.dt,horizon=impl.horizon,
                         scorer='cuda_sm86' if getattr(impl,'_batch_score',None) else 'xla',
                         backend=c._solver.backend,friction=c._solver.friction,
                         fz=c._solver.max_normal_force_n,lookahead=bool(c._lookahead))
        if (impl.samples,impl.iterations,impl.dt,impl.horizon)!=(4096,4,.02,12):
            raise RuntimeError('MPPI settings changed')
    gait.clear()
    policy=None
    robust=None
    if 'robust' in case:
        from go2_robust_control import Intervention, RobustControl
        if (path!='D2' or case.get('suite')=='R' or case.get('correction')
                or case.get('stand_only') or not case.get('event_stop')):
            raise ValueError('Joint control requires the D2 walking and landing path')
        switch=Intervention(case['ablate'],n) if 'ablate' in case else None
        robust=RobustControl(case['robust'],gait.ref['feet'],intervention=switch)
    if path=='D1':
        from go2_compound_residual import ResidualPPO
        policy=ResidualPPO.load(Path(case['checkpoint']),resume=False)
        policy.reset(gait=gait)
    ab.reset_case(*resources,home)
    reg=None
    if case.get('suite')=='R':
        if case.get('repair_home'):
            from go2_repair_home import RepairRegression as Regression
            if case.get('r_precision'):
                from go2_home_precision import PrecisionRegression as Regression
            if case.get('r_phase'):
                if case.get('r_precision'):
                    raise ValueError('Run the W/S rotation and foot contact comparisons separately')
                from go2_home_phase import PhaseRegression as Regression
            if case.get('r_airtime'):
                from go2_airtime import AirtimeRegression as Regression
            if 'r_robust_straight' in case:
                if any(case.get(k) for k in ('r_precision', 'r_phase', 'r_airtime')):
                    raise ValueError('Combine only separately verified braking interventions')
                from go2_robust_straight import RobustStraight as Regression
            if 'r_robust_landing' in case:
                if any(k in case for k in ('r_robust_straight','r_precision','r_phase','r_airtime')):
                    raise ValueError('Landing must be compared against the frozen straight reference')
                from go2_robust_straight_landing import LandingRegression as Regression
            if 'r_robust_tangent' in case:
                if 'r_robust_landing' in case or 'r_robust_straight' in case:
                    raise ValueError('Run tangent and placement controls separately')
                from go2_robust_straight_tangent import TangentRegression as Regression
            if 'r_robust_predictive' in case:
                if any(k in case for k in ('r_robust_straight','r_robust_landing','r_robust_tangent')):
                    raise ValueError('Do not stack straight intervention arms')
                from go2_robust_straight_predictive import PredictiveRegression as Regression
        else:
            from go2_compound_regression import Regression
        reg=Regression(case,gait)
        reg.cache_start(resources)
    if instrumented_domain(case):
        from go2_robust_domain import RobustDomain
        domain=RobustDomain(case,resources,ab)
        mu=domain.mu.copy()
    else:
        mu = set_foot_friction(robot,c._config.physical_friction,case.get('mu',1.))
        domain = Domain(case,resources,ab) if 'domain' in case else None
    physics_probe = None
    if impacts is not None:
        from go2_gen2_impact_trace import ImpactTrace
        physics_probe = ImpactTrace(impacts, case, stop_tick, scene, robot, ab)
    if 'gen2_probe' in case:
        from go2_gen2_physics import Probe
        if domain is None or not case.get('dynamic') or case.get('push') or not case.get('release_arm_servo'):
            raise ValueError("invalid motion probe")
        if impacts is None:
            physics_probe = Probe(case, scene, robot, ab)
        domain.probe_path = physics_probe.q
    mover = SimMover(robot,cfg.sim_param,cfg.joint_limit,10,5,linear_joint_name='j_plate_housing',
                     roll_joint_name='j_housing_wedge',bend_joint_names=['j_wedge_node0']+
                     [f'j_node{i}_node{i+1}' for i in range(9)],control_mode='ideal',mapping_cfg=cfg.mapping_config)
    research_arm = case.get('r_research_arm',False)
    if research_arm and (reg is None or domain is not None):
        raise ValueError('Original static position servo requires a regression case')
    if not research_arm:
        mover.set_4dof_instant(*home)
    ideal = case.get("gen2_ideal", False)
    warm_ideal = ideal or case.get('gen2_first',False)
    if ideal:
        if research_arm or reg or domain or case.get("dynamic") or case.get("release_arm_servo"):
            raise ValueError("expected static ideal Home")
    if warm_ideal:
        # reset_case left the research position targets live. Real ideal mode
        # starts in force mode, then prescribes held joints after restoration.
        robot.control_dofs_force(np.zeros(len(arms)), dofs_idx_local=arms)
    walk_support=None
    motion_support=None
    if "gen2_dynamic_support" in case:
        if not (args.boot and path=="D2" and "gen2_probe" in case and warm_ideal
                and case.get("arm_diagnostics") and "gen2_walk_support" not in case):
            raise ValueError("moving support needs the independent prescribed D2 replay")
        from go2_gen2_walk_support import MovingSupport
        motion_support=MovingSupport(ab,robot,arms,names,case["gen2_dynamic_support"],physics_probe.q,home)
        walk_support=motion_support
    if "gen2_walk_support" in case:
        if not (args.boot and ideal and path=="D2" and case.get("arm_diagnostics")
                and case.get("pose","home")=="home" and not case.get("dynamic")):
            raise ValueError("expected static Home D2 with arm diagnostics")
        from go2_gen2_walk_support import WalkSupport
        walk_support=WalkSupport(ab,robot,arms,names,case["gen2_walk_support"])
    settle=case.get('settle',180)
    if held_trace is not None:
        held_trace.capture(-settle)
    loaded_gait = case.get("gen2_stage_two") is True
    if (loaded_gait or "gen2_diagonal_catch" in case or "gen2_bound308" in case
            or "gen2_brake_clock" in case):
        from go2_gen2_loaded_gait import transfer_class
        loaded_transfer = transfer_class(case)
    if loaded_gait:
        from go2_gen2_loaded_gait import TurnTracker, SettlingTrim, rear_supported
        from go2_gen2_stand_trim import StandTrim, inputs
        if not (args.boot and path == "D2" and settle == 180 and case.get("event_stop")):
            raise ValueError("loaded gait requires a registered independent D2 start")
        neutral = mpc.target.copy()
        trim = StandTrim(gait.ref)
        warm = []
        tracker = TurnTracker()
    for k in range(settle):
        if walk_support is not None:
            walk_support.apply(mover,home)
        elif not research_arm:
            mover.control_4dof(*home)
        mpc.set_planar_velocity(0.,0.,0.)
        if loaded_gait and k >= 60:
            sample = gait.sample()
            mpc.target = neutral + trim.apply(sample)
            try:
                mpc.step()
            finally:
                mpc.target = neutral
            warm.append(np.r_[inputs(sample), audit.output])
        else:
            mpc.step()
        scene.step()
        if held_trace is not None:
            held_trace.capture(k+1-settle)
        mpc.capture_physics_contacts()
        if warm_ideal:
            gait.capture_loads()
            mover.reapply_last_kinematic_pose()
        if reg and k>=settle-25:
            gait.capture_loads()
            reg.warm(gait.sample())
    assert mpc.locomotion_stage=='stand' and audit.kind=='position', (mpc.locomotion_stage,audit.kind)
    stand = neutral.copy() if loaded_gait else audit.output.copy()
    if loaded_gait:
        trim = SettlingTrim(gait.ref)
        evidence["trim_warm"] = np.asarray(warm)
        rear_ready = rear_supported(evidence["trim_warm"])
    arm0 = ab.array(robot.get_dofs_position(dofs_idx_local=arms)).copy()
    routes = None
    if case.get('command_history'):
        from go2_robust_routes import CommandHistory
        from go2_lead_admission import admission
        if (path != 'D2' or reg or case.get('observation_lead') or case.get('floor_return')
                or case.get('timed_settle') or case.get('arm_settle')):
            raise ValueError('Expected a common control path without development switches')
        routes = CommandHistory(admission(arm0)[0])
    landing_loads = None
    if case.get('guarded_landing'):
        if routes is None or not case.get('event_stop'):
            raise ValueError('Landing history requires the common event brake')
        from go2_robust_routes import LandingLoads
        landing_loads = LandingLoads(impact_decay=case.get('impact_decay', False))
    lead = None
    measured_gate = {}
    profile = case.get('observation_lead')
    if profile == 'admit':
        from go2_lead_admission import admission
        expected = ['j_plate_housing', 'j_housing_wedge', 'j_wedge_node0']
        expected.extend(f'j_node{i}_node{i+1}' for i in range(9))
        if names[:12] != expected or not all('claw' in name for name in names[12:]):
            raise ValueError('Unknown arm encoder order')
        gate = admission(arm0)
        measured_gate['admission'] = gate
        profile = 'both' if gate[0] else None
    if profile:
        from go2_observation_lead import StampedSensor, ObservationLead, placement_classes
        if (domain is None or path!='D2' or case.get('correction') or case.get('switch')
                or not case.get('event_stop') or case.get('arm_settle') or case.get('lateral_support')):
            raise ValueError('Need an isolated constant-command H4, H3 or X trial')
        domain.sensor = StampedSensor(domain.sensor)
        lead = ObservationLead(profile)
    prep = list(audit.counts.values())
    boundary=[int(getattr(c,'_prediction',None) is not None),
              np.linalg.norm(getattr(c,'_forces',0)),np.linalg.norm(getattr(c,'_tau_hold',0))]
    audit.reset()
    if not warm_ideal:
        gait.capture_loads()
    if reg:
        reg.prepare()
        from go2_compound_boot import read_foot_friction
        mu = read_foot_friction(robot,mu)
    history0=np.r_[gait.frames.ravel(),gait.action.ravel()]
    surface_trace = None
    if "gen2_surface" in case:
        from go2_gen2_surface import SurfaceTrace
        surface_trace = SurfaceTrace(case, robot, ab.trial_floor, mu)
    cmd = np.array(case.get('cmd',command(case['key'])),dtype=float)
    rows, states, writes, costs, links, quats = [], [], [], [], [], []
    fault = ''
    entry = None
    last = np.zeros(3)
    trace = []
    stride = None
    stride_trace = []
    response = None
    reflected=case.get('reflect',False)
    if case.get('reflect_current'):
        from go2_repair_routes import reflect_command
    if 'joint_response' in case:
        from go2_repair_response import JointResponse
        if case['joint_response'].get('trim_yaw'):
            from go2_longitudinal_response import LongitudinalResponse as JointResponse
        if case['joint_response'].get('reverse_pivot'):
            if case['joint_response'].get('trim_yaw'):
                raise ValueError('Separate pivot and longitudinal studies')
            from go2_reverse_pivot import ReversePivotResponse as JointResponse
        response = JointResponse(case['joint_response'],case.get('reflect',False))
    if 'stride_mm' in case:
        from go2_repair_stride import StrideRepair
        stride = StrideRepair(case['stride_mm'])
    finish = None
    settle_control = None
    timed_trace = None
    floor_return = None
    if case.get('floor_return'):
        if not case.get('timed_settle') or case.get('delay') != 2:
            raise ValueError('Floor return requires delayed timed settling')
        from go2_floor_return import FloorReturn
        floor_return = FloorReturn()
        floor_trace = np.zeros((n+tail+1,3))
        floor_trace[:,0] = np.arange(n+tail+1)
        floor_trace[:,2] = 1.
    if case.get('timed_settle'):
        if (case.get('observation_lead') != 'admit' or case.get('arm_settle')
                or path != 'D2' or case.get('switch') or case.get('correction')):
            raise ValueError('Timed settling requires the admitted forecast study')
        from go2_timed_settle import TimedSettle
        settle_control = TimedSettle()
        timed_trace = np.zeros((n+tail+1, 13))
        timed_trace[:,0] = np.arange(n+tail+1)
    elif case.get('arm_settle'):
        from go2_arm_settle import ArmSettle
        settle_control=ArmSettle(case['arm_settle'])
    arm_log = []
    correction = None
    arm_dq0 = []
    terminal=None
    full_restart = case.get("gen2_restart")=="stand"
    if full_restart:
        from go2_gen2_restart_clock import restart_clock, next_stop
        restart_clock(case)
    if case.get("gen2_terminal"):
        if (path!="D2" or not args.boot or not case.get("event_stop")
                or ("train_block" in case and not supported_training(case)) or case.get("arm_settle")
                or (not full_restart and any(not np.any(v) for _,v in case.get("switch",[])))):
            raise ValueError("Expected a single-release D2 comparison or supported gen2 training")
        from go2_gen2_terminal import Terminal
        terminal=Terminal(case["gen2_terminal"])
    actor = robust.actor if robust else None
    if actor is not None:
        arm_columns = [i for i,name in enumerate(names) if 'claw' not in name]
        if len(arm_columns)!=12 or names[:2]!=['j_plate_housing','j_housing_wedge']:
            raise ValueError('Unrecognized arm order')
        if case.get('dynamic') and not case.get('arm_diagnostics'):
            raise ValueError('Missing moving-arm sample stream')
        arm_ids = [arms[i] for i in arm_columns]
        arm_dq0 = ab.array(robot.get_dofs_velocity(dofs_idx_local=arm_ids)).copy()
        arm_history = [(arm0[arm_columns], arm_dq0)]
    if case.get('correction'):
        from go2_repair_learning import OnlineCorrection
        if response is None or not case.get('finish') or path in ('A','B','D1') or reg:
            raise ValueError('The correction policy needs the fixed response and brake path')
        correction = OnlineCorrection(case)
        arm_ids = [i for name,i in zip(names,arms) if 'claw' not in name]
        if len(arm_ids)!=12 or names[:2]!=['j_plate_housing','j_housing_wedge']:
            raise ValueError('arm joint order changed')
        if case.get('dynamic'):
            if not case.get('arm_diagnostics'):
                raise ValueError('Moving arm observations require the physics-boundary trace')
            arm_columns = [i for i,name in enumerate(names) if 'claw' not in name]
            arm_dq0 = ab.array(robot.get_dofs_velocity(dofs_idx_local=arm_ids)).copy()
            correction.observe_sample(arm0[arm_columns],arm_dq0)
    if case.get('finish'):
        if case.get('brake'):
            from go2_repair_finish import RepairFinish
            finish = RepairFinish(gait.ref,stand,case['brake'])
        else:
            from go2_compound_finish import LoadedFinish
            finish = LoadedFinish(gait.ref,stand)
    release = None
    event_stop = case.get('event_stop',False)
    if event_stop:
        if not finish or reg or policy or path in ('A','B'):
            raise ValueError('Event braking needs the compound fixed servo')
        from go2_compound_finish import LoadedFinish
        from go2_repair_finish import RepairFinish
        if loaded_gait:
            from go2_gen2_loaded_gait import LastStep as LoadedFinish
            RepairFinish = loaded_transfer
        if case['event_stop'].get('front_pair'):
            from go2_longitudinal_response import LongitudinalFinish as RepairFinish
        if case['event_stop'].get('transition_finish'):
            if (case['event_stop'].get('front_pair') or case['event_stop'].get('three_axis')
                    or case.get('arm_settle')):
                raise ValueError('The two-observation transition study needs its own brake')
            from go2_transition_finish import TransitionFinish as RepairFinish
        if lead:
            LoadedFinish, RepairFinish = placement_classes(LoadedFinish, RepairFinish)
        forward_stop = RepairFinish(gait.ref,stand,case['event_stop'])
        finish = forward_stop
    restart_mode=case.get("gen2_restart")
    if "gen2_glide" in case and (case["gen2_glide"] is not True or not case.get("gen2_landing")):
        raise ValueError("horizontal damping requires the lateral landing study")
    if "gen2_landing" in case and (case["gen2_landing"] is not True or restart_mode!="resume"
                                 or case.get("lateral_support") or lead):
        raise ValueError("landing probe requires the fixed D2 restart path")
    dispatch=[]
    if full_restart and (routes is not None or not event_stop or not args.boot or correction):
        raise ValueError("restart requires isolated terminal control")
    if not full_restart and restart_mode is not None and (restart_mode not in ("repeat","resume") or
            path!="D2" or not case.get("gen2_route") or not event_stop or not args.boot
            or routes is not None or robust is not None or correction or terminal is not None):
        raise ValueError("restart probe requires the public fixed D2 translation replay")
    gain = np.array(case.get('scales',[1.,1.,1.]))
    kp, kd = gait.ref['kp'][LEG_ORDER], gait.ref['kd'][LEG_ORDER]
    servo_gain=np.empty((0,12))
    if path!='A':
        factor=domain.gain if domain else 1.
        servo_factor=np.broadcast_to(factor,(12,))[LEG_ORDER] if np.ndim(factor) else factor
        robot.set_dofs_kp(kp*servo_factor,dofs_idx_local=gait.indices)
        robot.set_dofs_kv(kd*servo_factor,dofs_idx_local=gait.indices)
        if np.any(servo_factor!=1.):
            servo_gain=np.vstack([kp,kd,ab.array(robot.get_dofs_kp(dofs_idx_local=gait.indices)),
                                  ab.array(robot.get_dofs_kv(dofs_idx_local=gait.indices))])
            np.testing.assert_allclose(servo_gain[2:],servo_factor*servo_gain[:2],rtol=1.e-6)
    source, timing, knees, elapsed, motor = [], [], [], [], []
    knee_ids=[next(l.idx_local for l in robot.links if l.name==leg+'_calf') for leg in ('FL','FR','RL','RR')]
    airborne=0
    t0=clock()
    if case.get('release_arm_servo') and not warm_ideal:
        # reset_case enables position targets at Home. When a separate ideal
        # mover prescribes the joints those stale targets oppose the sweep.
        robot.control_dofs_force(np.zeros(len(arms)),dofs_idx_local=arms)
    replay = None
    if case.get("gen2_replay"):
        from go2_gen2_replay import ReplayAudit
        replay = ReplayAudit(scene)
    cycle_ms=[]
    if terrain:
        terrain.reset(gait.ref)
    for k in range(n+tail+1):
        cycle_start=clock()
        if motion_support is not None:
            motion_support.step(mover,k,domain.arm(k),domain.arm_velocity(k))
        elif walk_support is not None:
            walk_support.apply(mover,home)
        elif domain:
            mover.control_4dof(*domain.arm(k),timed_velocity=domain.arm_velocity(k))
        elif not research_arm:
            mover.control_4dof(*home)
        u = cmd if k<n else np.zeros(3)
        for tick,vector in case.get('switch', []):
            if tick<=k<n:
                u = np.asarray(vector)
        if case.get('film',True) and k%4==0:
            links.append(ab.array(robot.get_links_pos()).reshape(-1,3).copy())
            quats.append(ab.array(robot.get_links_quat()).reshape(-1,4).copy())
        if not reg:
            p=links[-1][knee_ids] if case.get('film',True) and k%4==0 else ab.array(robot.get_links_pos(links_idx_local=knee_ids))
            knees.append(p.reshape(4,3)[:,2].copy())
        start = clock()
        s = gait.sample()
        if terrain:
            sensed=terrain.observation(s)
            s=terrain.audit(k,s)
        else:
            sensed=domain.observe(k,s) if domain else s
        if routes is not None:
            if instrumented_domain(case):
                capture_tick = domain.sensor.capture_tick
            else:
                capture_tick = max(0,k-domain.sensor.delay) if domain else k
            gain = routes.update(k, u, capture_tick)
        projected = lead.estimate(k,domain.sensor.capture_tick,sensed,n) if lead else sensed
        if correction and k<n and not case.get('dynamic'):
            correction.observe(robot,arm_ids,ab.array)
        obs = clock()
        stage = mpc.locomotion_stage if path=='A' else ('cts' if k<n else 'zero')
        ready=domain.stand(s,gait) if domain else gait.in_stand(s)
        if reg:
            reg.measure(s)
        recovery=int(c._walking_recovery)
        brake=int(c._brake_step is not None)
        def record_state():
            rows.append(np.r_[k,s.pos[0],np.rad2deg(s.rpy[0]),recovery,
                              brake,ready,s.loads[0],s.world_velocity[0],
                              s.omega[0],s.q[0],s.dq[0],s.feet.reshape(-1),u])
        states.append(stage)
        airborne=airborne+1 if np.sum(s.loads)<1 else 0
        if airborne>=10 and path!='A':
            fault='lost_support'
        if fault or mpc.fault_reason or s.pos[0,2]<.20 or np.abs(s.rpy[0,:2]).max()>.55:
            fault = str(fault or mpc.fault_reason or 'body_envelope')
            record_state()
            break
        if k==stop_tick:
            record_state()
            break
        audit.begin(k)
        before = clock()
        if actor is not None:
            if not k:
                robust.reference = gait.ref['feet'].copy()
            if instrumented_domain(case):
                actor.observe(k, domain.sensor.capture_tick, *domain.arm_feedback,
                              stamps=domain.sensor.indices[k])
            else:
                tick = max(0,k-domain.sensor.delay) if domain else k
                if k:
                    if case.get('dynamic'):
                        arm_history.append((domain.measured[-1],arm_log[-1][0,arm_columns]))
                    else:
                        arm_history.append((ab.array(robot.get_dofs_position(dofs_idx_local=arm_ids)).copy(),
                                            ab.array(robot.get_dofs_velocity(dofs_idx_local=arm_ids)).copy()))
                actor.observe(k,tick,*arm_history[tick])
        inference=0.
        audit.owner=1 if path=='A' else 3 if reg and reg.home else 2
        if case.get('stand_only'):
            robot.control_dofs_position(stand,dofs_idx_local=gait.indices)
            states[-1]='stand'
        elif path=='A':
            mpc.set_planar_velocity(*u)
            mpc.step()
        elif reg and reg.home:
            try:
                reg.step(k,s)
                states[-1]=gait.phase
            except ValueError as exc:
                fault='home: '+str(exc)
                record_state()
                break
        else:
            infer_start=clock()
            if event_stop:
                if not np.any(u) and release is None:
                    release=k
                    if routes is not None:
                        settle_control = floor_return = None
                        if routes.delayed_stop:
                            from go2_timed_settle import TimedSettle
                            from go2_floor_return import FloorReturn
                            settle_control, floor_return = TimedSettle(), FloorReturn()
                            if timed_trace is None:
                                timed_trace = np.zeros((n+tail+1, 13))
                                timed_trace[:,0] = np.arange(n+tail+1)
                                floor_trace = np.zeros((n+tail+1, 3))
                                floor_trace[:,0] = np.arange(n+tail+1)
                                floor_trace[:,2] = 1.
                    # Select using the last delivered request. A reversal may
                    # have changed the braking direction since initialization.
                    if last[0]>0:
                        finish=forward_stop
                        if routes is not None:
                            law = routes.forward(case['event_stop'])
                            if law.get('transition_finish'):
                                from go2_transition_finish import TransitionFinish
                                finish = TransitionFinish(gait.ref,stand,law)
                            elif law.get('three_axis'):
                                from go2_tripod_receive import TripodReceive
                                finish = TripodReceive(gait.ref,stand,law)
                        elif last[1] and last[2] and case['event_stop'].get('three_axis'):
                            if case['event_stop']['three_axis'] == 'receive':
                                from go2_tripod_receive import TripodReceive
                                finish=TripodReceive(gait.ref,stand,case['event_stop'])
                            elif case['event_stop']['three_axis'] == 'capture':
                                from go2_tripod_capture import TripodCapture
                                finish=TripodCapture(gait.ref,stand,case['event_stop'])
                            else:
                                from go2_three_axis_finish import ThreeAxisFinish
                                finish=ThreeAxisFinish(gait.ref,stand,case['event_stop'])
                        if last[2] and 'turn_swing_speed' in case:
                            finish.swing_speed = case['turn_swing_speed']
                        if "gen2_brake_clock" in case:
                            from go2_gen2_loaded_gait import prepare_forward_release
                            prepare_forward_release(finish, sensed, k)
                        else:
                            finish.prepare_release(sensed)
                    elif (case.get('reverse_stop') and last[0]<0
                          and (not last[2] or case.get('reverse_turn'))):
                        finish=RepairFinish(gait.ref,stand,case['reverse_stop'])
                    elif (case.get('lateral_stop') and last[1] and not last[0]
                          and abs(last[1]) < case.get('lateral_limit',1.)):
                        finish=RepairFinish(gait.ref,stand,case['lateral_stop'])
                    elif (case.get('lateral_support') and not last[0]
                          and abs(last[1])>=case.get('lateral_limit',1.)):
                        support=case['lateral_support']
                        if support.get('damp'):
                            from go2_lateral_damping import LateralDamping
                            finish=LateralDamping(gait.ref,stand,support)
                        else:
                            from go2_lateral_support import LateralSupport
                            finish=LateralSupport(gait.ref,stand,support)
                    elif case.get("gen2_loaded_side") and not last[0] and last[1]:
                        from go2_gen2_loaded_side import LoadedSide
                        finish=LoadedSide(gait.ref,stand)
                    elif case.get("gen2_landing") and not last[0] and last[1]:
                        from go2_gen2_landing import BrakedLanding, Landing
                        finish=(BrakedLanding if case.get("gen2_glide") else Landing)(gait.ref,stand)
                    else:
                        finish=LoadedFinish(gait.ref,stand)
                # During the 24-tick deceleration the same CTS still owns
                # the motors. Preserve its history on a fresh request. Once
                # placement has started, retain the full Stand requirement.
                if resume_before_placement(restart_mode,release,entry,k,u):
                    release=None
                    forward_stop=RepairFinish(gait.ref,stand,case['event_stop'])
                    finish=forward_stop
                if (release is not None and np.any(u) and k%2==0 and finish.hold and ready
                        and (not full_restart or (k-release>=5 and all(row[9] for row in rows[-4:])))):
                    entry=release=None
                    if full_restart:
                        if loaded_gait:
                            trim = StandTrim(gait.ref)
                        terminal=next_stop(terminal,case["gen2_terminal"])
                    gait.frames.fill(0.)
                    gait.action.fill(0.)
                    forward_stop=RepairFinish(gait.ref,stand,case['event_stop'])
                    finish=forward_stop
                    if stride is not None:
                        stride.reset()
                    if response is not None:
                        response=JointResponse(case['joint_response'],case.get('reflect',False))
                    if correction:
                        correction.cmd=None
                        correction.prev.fill(0.)
            elif k>=n:
                release=n
            if policy and k<n:
                if not k%2:
                    last=policy.predict(gait,sensed,u[None],explore=False).command[0]
            elif release is None:
                last = (tracker.command(u, sensed) if loaded_gait else u)*gain
                if case.get('probe') and 150<=k<198:
                    last = last+np.array(case['probe'])
            age=-1 if release is None else k-release
            actual=last if age<0 else last*max(0.,1.-age/24) if path!='B' else u
            if age>=0 and hasattr(finish,'ramp_factor'):
                if getattr(finish,'departing',None) is not None:
                    finish.observe_release(age,sensed)
                actual=last*finish.ramp_factor(age)
            if restart_mode:
                dispatch.append(np.r_[k,age,int(not k%2 and entry is None),actual])
            if not k%2 and entry is None and not (policy and k<n):
                if case.get('reflect_current') and release is None and np.any(u):
                    # CTS stores the five frames in physical coordinates. Mirror
                    # the complete window on read, including at a direction change.
                    reflected=reflect_command(u)
                    if loaded_gait and rear_ready and u[0] > 0 and not u[1] and u[2]:
                        reflected = bool(u[2] < 0.)
                    if case.get('mirror_slow') and -.52<u[0]<0. and not u[1] and u[2]:
                        reflected=bool(u[2]<0.)
                    response.reflected=reflected
                    if correction:
                        correction.reflect=reflected
                predict(gait,projected if lead and lead.actor else sensed,actual[None],reflected)
                if correction and release is None:
                    correction.step(k,sensed,gait,u,response,finish)
                if stride is not None:
                    delta = stride.step(sensed,gait.cts[0],u)
                    if response is not None:
                        delta = response.step(sensed,gait,u,delta)
                    gait.cts[0] += delta
                    stride_trace.append(np.r_[k,delta,stride.offset,stride.swing])
            if not k%2 and entry is None:
                inference=clock()-infer_start
            if reg:
                reg.target(gait.cts)
            dq = s.dq[0]
            demand = 20*(gait.cts[0]-s.q[0])-.5*dq
            if domain:
                demand *= domain.gain
            tau = np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
            if not finish and path!='B' and k>=n+24 and entry is None and (s.loads.min()>5 and
                    np.linalg.norm(s.world_velocity)<.02 and np.linalg.norm(s.omega)<.08):
                entry = k
                start_goal = s.q[0,LEG_ORDER]+(tau[LEG_ORDER]+kd*dq[LEG_ORDER])/kp
            # The motor PD and independent fault monitor remain local. The
            # policy and its foot placement both use the same delivered sample.
            if lead and lead.geometry and age>=24:
                finish.projection = projected
            if floor_return is not None and age>=24:
                finish.floor_return = floor_return
            if landing_loads is not None and age>=24:
                load_tick = domain.sensor.indices[k, 1] if instrumented_domain(case) else capture_tick
                landing_loads.observe(k, load_tick, sensed.loads[0])
                finish.landing_loads = landing_loads
            landing = finish.command(sensed,tau) if finish and age>=24 else None
            if floor_return is not None:
                floor_trace[k,1:] = floor_return.losses, floor_return.scale
            if landing is not None:
                if lead and lead.brace:
                    landing=lead.restore(finish,landing)
                if settle_control is not None:
                    if timed_trace is not None:
                        original = landing.copy()
                    landing=settle_control.apply(finish,sensed,landing)
                    if timed_trace is not None:
                        timed_trace[k,1:] = landing-original
                        if abs(timed_trace[k,1:]).max() > .015000001:
                            raise ValueError('Excess final joint correction')
                if entry is None:
                    entry=k
                states[-1]=finish.phase
                fault=finish.fault
                if loaded_gait and finish.phase in ("settle", "hold") and not fault:
                    landing = landing + trim.apply(sensed)
                if terminal is not None and not fault:
                    landing=terminal.apply(k,finish.phase,sensed,finish.kp,landing)
                if robust is not None:
                    landing=robust.target(k,sensed,u,landing,True,finish.phase)
                robot.control_dofs_position(landing,dofs_idx_local=gait.indices)
            elif entry is None:
                if robust is not None:
                    goal=robust.target(k,sensed,u,gait.cts[0],False,
                                       'walk' if age<0 else 'decel')
                    if np.any(robust.delta):
                        # The unmodified torque feeds the fixed landing planner.
                        # Apply the intervention only to the final servo output.
                        demand=(20*(goal-s.q[0])-.5*dq)*factor
                        tau=np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),
                                    np.clip(23.5*(1-dq/30),0,23.5))
                robot.control_dofs_force(tau[LEG_ORDER],dofs_idx_local=gait.indices)
            else:
                z = min(1., (k-entry)/20)
                goal = start_goal+(stand-start_goal)*z*z*(3-2*z)
                states[-1]='hold' if z>=1 else 'blend'
                if robust is not None:
                    goal=robust.target(k,sensed,u,goal,True,states[-1])
                robot.control_dofs_position(goal,dofs_idx_local=gait.indices)
                if s.loads.min()<=5:
                    fault='unloaded_stand'
        after = clock()
        elapsed.append((after-start)*1000)
        record_state()
        if case.get('stand_only'):
            trace.append(np.zeros(39))
        elif path=='A':
            motor.append(np.r_[c._tau_raw,c._tau_limited,c._tau_lim])
        elif not (reg and reg.home):
            trace.append(np.r_[actual,demand,tau,gait.action[0]])
        source.append(audit.record())
        timing.append((inference,audit.solve_time,audit.write_time,after-before))
        writes.append(np.r_[audit.writes,audit.kind=='position',list(audit.counts.values()),audit.output])
        if domain:
            domain.before_step(k,s)
        if surface_trace is not None:
            surface_trace.before(k, s)
        if physics_probe:
            physics_probe.before(k,getattr(mover,'_ideal_step_start',None) is not None)
        try:
            if replay:
                replay.before(k, getattr(mover, "_ideal_step_start", None) is not None)
            stepping=clock()
            if case.get('dynamic') and getattr(mover,'_ideal_step_start',None) is not None:
                mover.step_moving_ideal_arm(scene,{})
            else:
                scene.step()
            step_ms=(clock()-stepping)*1000
        finally:
            if physics_probe:
                physics_probe.after(k)
        if surface_trace is not None:
            surface_trace.after(k)
        if held_trace is not None:
            held_trace.capture(k+1)
        if replay:
            replay.after()
        if domain:
            domain.after_step(k)
        phys = clock()
        if case.get('arm_diagnostics'):
            arm_log.append(np.stack([ab.array(method(dofs_idx_local=arms)).copy() for method in
                   (robot.get_dofs_velocity,robot.get_dofs_control_force,robot.get_dofs_force)]))
            # The prescribed arm restores q and clears dq after this step.
            # The next leg sample belongs to the same completed physics step.
            if correction and case.get('dynamic') and k+1<n:
                correction.observe_sample(domain.measured[-1],arm_log[-1][0,arm_columns])
        if path=='A':
            mpc.capture_physics_contacts()
        captured = clock()
        gait.capture_loads()
        if reg is not None and 'r_robust_predictive' in case:
            reg.capture_contacts(k)
        done = clock()
        if ideal or case.get('dynamic'):
            mover.reapply_last_kinematic_pose()
        costs.append(np.array([(obs-start)*1000,(after-before)*1000,step_ms,(captured-phys)*1000,(done-captured)*1000]))
        cycle_ms.append((clock()-cycle_start)*1000)
    name=case['name']
    if surface_trace is not None:
        evidence.update(surface_trace.export())
    if replay:
        evidence.update(replay.finish())
    if walk_support is not None:
        evidence.update(walk_support.export())
    if held_trace is not None:
        evidence.update(held_trace.export(walk_support.info))
    if physics_probe:
        evidence.update(physics_probe.export())
    if impacts is not None:
        case = dict(case, gen2_impacts=impacts)
    if terminal is not None:
        evidence["terminal_trace"]=terminal.export()
    if actor is not None and not instrumented_domain(case) and not case.get('dynamic'):
        evidence['rl_arm_source'] = np.asarray(arm_history[:len(writes)]).reshape(-1, 24)
    with (out/(name+'.partial')).open('wb') as file:
        np.savez_compressed(file,rows=rows,stages=states,write=writes,ms=costs,pos=links,quat=quats,
                            links=[l.name for l in robot.links],stand=stand,arm0=arm0,prep=prep,
                            case=json.dumps(case),mu=mu,trace=trace,entry=-1 if entry is None else entry,
                            boot=args.boot,attempts=getattr(c,'attempts',[]),fault=fault,wall=clock()-t0,
                            setup_seconds=t0-launch,source=source,boundary=boundary,knee_z=knees,
                            elapsed_ms=elapsed,cycle_ms=cycle_ms,motor=motor,stride_trace=stride_trace,arm_log=arm_log,
                            arm_joint_names=names,arm_dq0=arm_dq0,
                            release_offset=getattr(finish,'release_offset',0),
                            held_transfers=getattr(finish,'held_transfers',0),
                            reordered=getattr(finish,'reordered',0),
                            response_log=getattr(response,'log',[]),
                            **({"gen2_dispatch":np.asarray(dispatch)} if restart_mode else {}),
                            **(correction.export() if correction else {}),
                            **(robust.export() if robust is not None else {}),
                            **({'route_log':routes.log} if routes is not None else {}),
                            **({'landing_log':np.asarray(landing_loads.log).reshape(-1,11)}
                               if landing_loads is not None else {}),
                            **(terrain.export() if terrain else {}),
                            **(lead.export() if lead else {}),
                            **measured_gate,
                            **({'settle_trace':timed_trace[:len(rows)]} if timed_trace is not None else {}),
                            **({'floor_trace':floor_trace[:len(rows)]} if floor_return is not None else {}),
                            solver_meta=json.dumps(solver_meta),servo_gain=servo_gain,
                            **evidence,history0=history0,
                            timing=np.asarray(timing)*1000,**(reg.export() if reg else {}),**(domain.export() if domain else {}))
    (out/(name+'.partial')).replace(out/(name+'.npz'))
    a=np.array(rows)
    print('RESULT',name,k,round(clock()-t0,2),fault,'tilt',np.max(abs(a[:,4:6]),axis=0).round(2),
          'stand',a[-50:,9].sum(),'solve',audit.counts,'writes',np.unique(np.array(writes)[:,0]),flush=True)


if __name__=='__main__':
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR','/tmp/torch_go2')
    parser=argparse.ArgumentParser()
    parser.add_argument('--paths',default='B')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--out',type=Path,default=Path('/out'))
    parser.add_argument('--boot',action='store_true')
    parser.add_argument('--probe-friction',action='store_true')
    parser.add_argument('--update-from',type=Path,
                        help='Training-only auxiliary targets, read after all rollouts')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.update_from and (not args.boot or not args.plan):
        parser.error('Training requires a separate stand-only boot and a physical case plan')
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(Path(__file__).parent))
    import go2_flat_ab as ab
    from elesim_sim.runtime import SimMover
    from elesim_sim.robot.go2.home_gait.controller import HomeGait
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
    config_path=Path(os.environ.get('GO2_TRIAL_SIM_CONFIG','/opt/elesim/config/config.yaml'))
    cfg=ab.load_app_config(config_path,mode='remote')
    print('CONFIG_SHA256',sha256(config_path.read_bytes()).hexdigest(),flush=True)
    from go2_compound_boot import set_foot_friction,build_independent,friction_probe
    if args.probe_friction:
        friction_probe(ab,cfg,args.out)
        raise SystemExit
    from go2_compound_domains import Domain,prepare_model
    plan=json.loads(args.plan.read_text()) if args.plan else cases(args.paths)
    plan_hash=sha256(args.plan.read_bytes()).hexdigest() if args.plan else ''
    registry=args.plan.parent/'freeze.json' if args.plan else None
    freeze=''
    if registry and registry.is_file():
        manifest=json.loads(registry.read_text())
        if manifest['files']['sealed/'+args.plan.name]!=plan_hash:
            raise RuntimeError('Mismatched trial registry')
        freeze=manifest['id']
        print('SEALED',freeze,plan_hash,flush=True)
    if any(instrumented_domain(c) for c in plan):
        from go2_robust_domain import prepare_models
        prepare_models(ab,plan,args.out)
    else:
        prepare_model(ab,plan[0],args.out)
    terrain=None
    if any(c.get('suite')=='E3' for c in plan):
        from go2_robust_terrain import terrain_setup
        terrain=terrain_setup(ab,plan,args.boot)
    scene,robot,legs,names,arms,mpc,initial=resources=build_independent(ab,cfg) if args.boot else ab.build_scene()
    mpc._home_gait=None
    gait=HomeGait(robot,ab.trial_floor,np.asarray(legs)[LEG_ORDER].tolist())
    assert list(mpc._leg_dof_idxs)==gait.indices
    audit=Audit(robot,legs,None if args.boot else mpc._controller)
    print('SETUP',inspect.getfile(type(mpc._controller)),mpc._controller._config,legs,flush=True)
    def execute(case):
        audit.reset()
        print('TRIAL',case,flush=True)
        run(resources,gait,audit,case,args.out)

    if any('train_block' in c for c in plan):
        if not args.boot or args.update_from or freeze:
            raise ValueError('Isolate policy gradient runs from assessment')
        from go2_robust_train import train
        train(plan,args.out,execute,plan_hash)
    else:
        for case in plan:
            case['boot']=args.boot
            if not (args.out/(case['name']+'.npz')).exists():
                execute(case)
    if args.update_from:
        from go2_repair_train import update
        update(plan,args.out,args.update_from,plan_hash)
