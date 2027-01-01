"""Isolated MPPI-to-servo feasibility experiment for public Gen2 trajectories.

P is the untouched controller. T projects the new solve into six wrench axes.
R uses the recorded requests and never asks the optimizer. All three use the
actual Genesis episode, original guard and native stop procedure to the end.
This is a first-stage intervention diagnostic, never an accepted teacher.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation


def require(good, message):
    if not good:
        raise ValueError(message)


class PoseRows(dict):
    """Only initial, previous and current frames exist on the live path."""
    def __getitem__(self, item):
        if isinstance(item,tuple):
            return super().__getitem__(item[0])[item[1:]]
        return super().__getitem__(item)


def solve_child(pipe, solver_source):
    """A separate process: the independent CTS plant keeps its solver tripwire."""
    try:
        sys.path.insert(0, str(solver_source))
        from . import go2_teacher96_solver as s
        require(s._digest(s.pympc_jax.__file__) ==
                "c39eded4e969fe9394e7ce701b095fdcd3e4f487f733b0963882c93817c84508"
                and s._digest(s.pympc_solver.__file__) ==
                "850d9f985ac3022a5773c0950216a7e15776f8c167ff3f828cd766b472253f84",
                "solver must match the captured force packets")

        class Model(s.Tape):
            def __init__(self, inertials):
                self.mass,self.centers,self.tensors,xml,links = inertials
                self.joints = s._joint_data(xml,links)
                self.start = 0
                self.height = None

            def refresh(self, k, prev, now, initial, obs, phase, support, ramp):
                self.samples = PoseRows({0:initial,k-1:prev,k:now})
                if self.height is None:
                    self.height = self.pose(0)[2][2]
                self.rows = {k:np.r_[k,now[14:17],np.rad2deg(obs[3:6]),0.,0.,0.,
                                     obs[12:16],obs[6:12],obs[16:],obs[:3]]}
                self.fb,self.phase = {k:obs}, {k:phase}
                self.active,self.ramp = PoseRows({k:support}), {k:ramp}

        engines,env = s.make_queries("gpu")
        pipe.send(dict(ready=True,env=env,backend=s._digest(s.pympc_solver.__file__),
                       solver=s._digest(s.__file__)))
        model = None
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            if msg[0]=="model":
                model = Model(msg[1])
                pipe.send(True)
                continue
            index,k = msg[:2]
            model.refresh(k,*msg[2:9])
            sample,over = model.sample(k)
            if len(msg) == 10:
                sample = msg[9].apply(sample)
            loads = s.support_load_horizon(sample.contacts,sample.support_loads,s.DT)
            if over or sample.contacts[:,0].sum() < 2:
                pipe.send(dict(status="speed_or_support"))
                continue
            q = engines[index]
            status,first = q.run(sample,42)
            if first is not None and not s.audit(sample,q.engine.sequence,loads)[0]:
                status = "bound_violation"
            if status=="finite":
                pipe.send(dict(status=status,forces=q.engine.sequence,loads=loads,
                               mass=float(sample.mass_kg), yaw_inertia=float(sample.inertia_body[2, 2]),
                               cost=float(q.engine.feedback[12]),
                               fraction=q.engine._jnp.values.copy()))
            else:
                pipe.send(dict(status=status))
    except BaseException:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


class Oracle:
    def __init__(self, solver_source):
        ctx = multiprocessing.get_context("spawn")
        self.pipe,child = ctx.Pipe()
        # The bench calls runpy with run_name='__main__'. Its entry point
        # remains the worker, so the spawned target needs its package name.
        from .go2_teacher96_live import solve_child as target
        self.proc = ctx.Process(target=target,args=(child,solver_source))
        self.proc.start()
        child.close()
        self.proof = self.receive()

    def receive(self):
        if not self.pipe.poll(240):
            raise TimeoutError("teacher timeout")
        data = self.pipe.recv()
        if isinstance(data,dict) and "error" in data:
            raise RuntimeError(data["error"])
        return data

    def call(self, msg):
        self.pipe.send(msg)
        return self.receive()

    def close(self):
        if self.proc.is_alive():
            self.pipe.send(None)
            self.proc.join(15)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.pipe.close()


class Controller:
    """One in-process adapter per episode. Clock and masks use delivered data."""
    def __init__(self, row, branch, oracle, replay=None):
        self.b,self.e = int(row["local_begin"]),int(row["local_end_exclusive"])
        self.branch,self.oracle,self.replay = branch,oracle,replay
        self.trace = None
        self.obs = None
        self.yaw = 0.
        self.age = np.zeros(4,dtype=int)
        self.prior_force = np.zeros((4,3))
        self.due,self.planned = self.b,None
        self.mode = None
        self.issued,self.log = [],[]
        self.observer = self.finish = self.restart = None
        self.limited = False
        self.after_cycle = None

    def use_handoff(self, loaded_restart=False, one_cycle=False):
        from .go2_teacher96_handoff import ContactObserver, RestartTransfer
        self.observer = ContactObserver()
        self.restart = RestartTransfer(one_cycle=one_cycle) if loaded_restart else None

    def decide(self,k,sample,obs,phase,target,prior):
        from . import go2_teacher96_action as a
        if self.observer is not None:
            from .go2_teacher96_handoff import Landing
            landing = Landing.read(self.finish) if self.finish is not None else None
            self.observer.observe(k,obs,phase,landing)
            self.finish = None
        support = a.confirmed_support(obs,self.obs,phase)
        handed_over = self.restart is None or self.restart.update(obs, phase, support)
        if self.after_cycle is not None:
            self.after_cycle.update(obs, phase, support)
        self.age = np.where(support,self.age+1,0)
        ramp = np.minimum(1.,self.age/6.)
        dyaw = self.yaw-obs[5]
        old = Rotation.from_euler("z",dyaw).apply(self.prior_force)
        old[self.age<=1] = 0.
        signature = (phase,*support,*(obs[12:16]>5),*obs[:3])
        if signature!=self.mode:
            self.planned = None
            self.due = k
        self.mode = signature
        self.yaw = obs[5]
        args = (obs,self.obs,phase,target)
        self.obs = obs
        options = dict(base_position=sample.pos[0],previous_delta=prior,previous_forces=old,
                       allowed=support,loads=ramp)
        self.prior_force = old
        action = np.zeros(9)
        raw = target[2:14].copy()
        nominal = target[14:26]
        decision = None
        reason = "outside"
        if self.b<=k<self.e and k%2==0:
            if self.replay is not None:
                if k<len(self.replay):
                    action = self.replay[k].copy()
                reason = "replay"
            elif support.sum()>=2:
                if k>=self.due:
                    trace = self.trace
                    require(trace.ticks[-1]==k,"stale physical sample")
                    msg = (int(self.branch=="high"),k,trace.samples[-2],
                           trace.samples[-1],trace.samples[-k-1],obs,phase,support,ramp)
                    if self.observer is not None:
                        preview = self.observer.forecast(support, self.age)
                        packet = self.oracle.call((*msg, preview))
                        packet["preview"] = preview.record()
                    else:
                        packet = self.oracle.call(msg)
                    # Keep the very same packet so later stage diagnostics survive export.
                    packet["k"] = k
                    self.issued.append(packet)
                    self.due = k+8
                    self.planned = (k,packet) if packet["status"]=="finite" else None
                if self.planned is not None:
                    first,plan = self.planned
                    j = (k-first)//2
                    # A forecast may switch legs *before* a real touchdown.
                    # Suppress the stale remainder even on an unchanged sensor
                    # signature. Keep the original 80 ms regular query clock.
                    if ("preview" in plan and not np.array_equal(
                            plan["preview"]["contacts"][j],support)):
                        self.planned = None
                if self.planned is not None and handed_over:
                    world = plan["forces"][j] * plan["loads"][j,:,None]
                    heading = Rotation.from_euler("z",-obs[5]).apply(world)
                    nominal_force = a.project_action(action,*args,**options)
                    if nominal_force.active[0]:
                        change = (heading-nominal_force.nominal)*support[:,None]
                        action[:6] = a.wrench_from_forces(nominal_force.arms,change)
                        if self.observer is not None:
                            action[:6] = self.observer.request(action[:6], bool(target[1]))
                        action = a.clip_action(action)
                        if self.limited and phase == "walk" and obs[:3].any() and not target[1]:
                            from .go2_teacher96_handoff import limited_mppi
                            candidate = limited_mppi(action, args, options, plan, j, plan["mass"])
                            # Let the nominal transfer establish a stride. Change
                            # allocation only on front support after that stride.
                            use = self.after_cycle is None or (
                                self.after_cycle.finished and support[:2].all() and not support[2:].any())
                            plan["limited"][-1]["applied"] = bool(use)
                            if use:
                                action = candidate
                reason = "no_plan" if self.planned is None else "zero"
            else:
                reason = "support"
            require(handed_over or not action.any(), "action before measured transfer")
            if action.any():
                decision = a.project_action(action,*args,**options)
                reason = decision.reason
            self.prior_force = decision.forces if decision else np.zeros((4,3))
        output = target[38:].copy()
        delta = nominal
        if decision is not None:
            output,delta = decision.output,decision.delta
        active = not np.array_equal(delta,nominal)
        if active:
            # Use exactly this feasible request at the final common limiter.
            # Components already clipped by v10 keep their original request.
            changed = delta!=nominal
            raw[changed] = delta[changed]
            require(np.array_equal(a.bounded(raw,prior),delta),"limiter mismatch")
        self.log.append((raw,active,action,support,reason))
        return output,delta

    def export(self):
        return {name:np.asarray(col) for name,col in zip(
            ("teacher_request","teacher_active","teacher_action","teacher_support","teacher_reason"),
            zip(*self.log),strict=True)}


class TransitionController(Controller):
    """Post-hoc diagnostic. Trigger on a delivered command, never on a known failure."""
    def __init__(self,row,branch,oracle,replay=None):
        super().__init__(dict(row,local_begin=0,local_end_exclusive=0),branch,oracle,replay)
        self.trigger = None
        self.end = None

    def decide(self,k,sample,obs,phase,target,prior):
        cmd=obs[:3]
        if self.obs is not None and self.end is None:
            prev=self.obs[:3]
            if self.trigger is None:
                restart=not prev.any() and cmd.any()
                reversal=prev[0]*cmd[0]<0 and prev[2]*cmd[2]<0
                if restart or reversal:
                    self.trigger=k
                    self.b=k
            elif not np.array_equal(cmd,prev):
                self.end=k
        # Never specify the duration or the next release to the controller.
        if self.trigger is not None and self.end is None:
            self.e=k+1
        return super().decide(k,sample,obs,phase,target,prior)


@contextmanager
def hook(phase_module, control, actor):
    BaseTrace,BaseControl = phase_module.HeldTrace,control.RobustControl
    preview = getattr(actor, "observer", None) is not None
    if preview:
        from go2_compound_finish import LoadedFinish
        original = LoadedFinish.command

        def remember(finish, *args, **kwargs):
            result = original(finish, *args, **kwargs)
            actor.finish = finish
            return result

    class Trace(BaseTrace):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            actor.trace = self

    class Probe(BaseControl):
        def target(self,k,sample,command,base,position,phase):
            prior = self.delta.copy()
            orig = super().target(k,sample,command,base,position,phase)
            row = self.outputs[-1]
            if hasattr(actor, "observe_arm"):
                actor.observe_arm(k, self.actor.sensors[-1])
            new,delta = actor.decide(k,sample,self.feedback[-1],phase,row,prior)
            if not np.array_equal(delta,self.delta):
                self.delta = delta.copy()
                row[14:26] = delta
                row[38:] = new
                return new
            return orig

        def export(self):
            return dict(super().export(),**actor.export())

    phase_module.HeldTrace,control.RobustControl = Trace,Probe
    try:
        if preview:
            LoadedFinish.command = remember
        yield
    finally:
        if preview:
            LoadedFinish.command = original
        phase_module.HeldTrace,control.RobustControl = BaseTrace,BaseControl


def setup(a, plan, ab):
    """Mirror the original independent stand preparation, including all panels."""
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(a.source))
    import go2_compound_trial as trial
    from elesim_sim.runtime import SimMover
    from elesim_sim.robot.go2.home_gait.controller import HomeGait
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
    from go2_compound_boot import set_foot_friction,build_independent
    from go2_compound_domains import Domain, prepare_model
    require(not (a.plan.parent/"freeze.json").exists(),"sealed plan forbidden")
    require(not any("gen2_terrain" in c or c.get("suite")=="E3" for c in plan),"flat panel only")
    cfg=ab.load_app_config(a.config,mode="remote")
    if any(trial.instrumented_domain(c) for c in plan):
        from go2_robust_domain import prepare_models
        prepare_models(ab,plan,a.output)
    else:
        prepare_model(ab,plan[0],a.output)
    trial.args=argparse.Namespace(boot=True,plan=a.plan,out=a.output,update_from=None,
                                  deadline_collect=False,probe_friction=False)
    trial.freeze,trial.plan_hash="",sha256(a.plan.read_bytes()).hexdigest()
    trial.terrain,trial.cfg,trial.ab,trial.plan=None,cfg,ab,plan
    trial.predict,trial.set_foot_friction,trial.Domain=predict,set_foot_friction,Domain
    trial.LEG_ORDER,trial.SimMover,trial.HomeGait=LEG_ORDER,SimMover,HomeGait
    res = build_independent(ab,cfg)
    scene,robot,legs,names,arms,mpc,initial = res
    mpc._home_gait=None
    gait=HomeGait(robot,ab.trial_floor,np.asarray(legs)[LEG_ORDER].tolist())
    require(list(mpc._leg_dof_idxs)==gait.indices,"leg order")
    return trial,res,gait,trial.Audit(robot,legs,None)


def capture(bundle,case,path,probe=None):
    trial,res,gait,audit = bundle
    import go2_robust_control as control
    import go2_gen2_phase_worker as phase
    from contextlib import nullcontext
    audit.reset()
    with (hook(phase,control,probe) if probe else nullcontext()):
        trial.run(res,gait,audit,dict(case,boot=True),path.parent)
    (path.parent/(case["name"]+".npz")).rename(path)


def match(left, right, end=None):
    """Keep separate initial-state and closed-loop evidence."""
    keys = ("rows","write","robust_feedback","robust_targets","robust_phase","arm_log",
            "held_samples","g2_support","gen2_reaction","source","rl_sensors","gen2_material")
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        mismatch = {}
        for name in keys:
            x,y = a[name],b[name]
            if end is not None:
                n = end + (1 if name=="rows" else 0)
                if name in ("held_samples","g2_support"):
                    n = np.count_nonzero(a["held_ticks"]<=end)
                x,y = x[:n], y[:n]
            if x.shape!=y.shape:
                mismatch[name] = "shape"
            elif not np.array_equal(x,y,equal_nan=x.dtype.kind=="f"):
                mask = x!=y
                if x.dtype.kind=="f":
                    mask &= ~(np.isnan(x)&np.isnan(y))
                mismatch[name] = int(np.nonzero(mask)[0][0])
        return mismatch


def experiment(a,rows,plan,ab,oracle):
    results = {}
    bundle = setup(a,plan,ab)
    for r in rows:
        rank = r["rank"]
        folder = a.output/f"{int(rank):03d}"
        folder.mkdir()
        old = a.base/r["relative_to_bound320"]
        require(sha256(old.read_bytes()).hexdigest()==r["sha256"],"public source checksum")
        case, = [c for c in plan if c["name"]==r["source"] and c["robust"]["sha256"]==r["actor_sha256"]]
        require(case["split"]==r["split"],"split mismatch")
        start = int(r["local_begin"])
        p = folder/"P.npz"
        print("P",rank,flush=True)
        capture(bundle,case,p)
        record = {"P":match(p,old)}
        if record["P"]:
            print("P drift",rank,record,flush=True)
        # Never claim an archive replay if a changed prefix only matches a local parent.
        # A matched in-session P/T/R is still a useful diagnostic on the new installation.
        with np.load(p,allow_pickle=False) as data:
            require(oracle.call(("model",(data["g2_mass"].astype(float),data["held_centers"],data["held_tensors"],
                       case["gen2_carry"]["robot_xml"],data["links"].tolist()))) is True,"model")
        probe=TransitionController if a.transition else Controller
        for branch in ("high","low"):
            actor = probe(r,branch,oracle)
            if a.handoff:
                actor.use_handoff(a.loaded_restart, a.one_cycle)
                actor.limited = a.limited
                if a.front_transfer:
                    from .go2_teacher96_handoff import RestartTransfer
                    actor.after_cycle = RestartTransfer(one_cycle=True)
            t = folder/(branch+".npz")
            print(branch,rank,flush=True)
            capture(bundle,case,t,actor)
            (folder/(branch+".json")).write_text(json.dumps(actor.issued,default=lambda x:x.tolist(),
                                                        allow_nan=False))
            with np.load(t,allow_pickle=False) as data:
                actions = data["teacher_action"]
                changes = int(data["teacher_active"].sum())
            replay = folder/(branch+"-replay.npz")
            reader=probe(r,branch,None,actions)
            if a.handoff:
                reader.use_handoff(a.loaded_restart, a.one_cycle)
            capture(bundle,case,replay,reader)
            if a.transition:
                require(actor.trigger is not None and (actor.trigger,actor.end)==(reader.trigger,reader.end),
                        "missing or different transition")
                start=actor.trigger
                record[branch+"_interval"]=[actor.trigger,actor.end]
            record[branch] = dict(queries=len(actor.issued),changes=changes,
                                  pre=match(p,t,start),replay=match(t,replay))
            print("MEASURED",rank,branch,record[branch],flush=True)
        results[rank] = record
        (folder/"proof.json").write_text(json.dumps(record,sort_keys=True))
    return results


def main(argv=None):
    from .go2_teacher96_solver import inventory
    parser=argparse.ArgumentParser()
    for name in ("source","model","config","plan","output","engine","inventory","base","solver-source"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--ranks",required=True)
    parser.add_argument("--zero",action="store_true")
    parser.add_argument("--transition",action="store_true")
    parser.add_argument("--front-transfer",action="store_true")
    parser.add_argument("--limited",action="store_true")
    parser.add_argument("--handoff",action="store_true")
    parser.add_argument("--loaded-restart",action="store_true")
    parser.add_argument("--one-cycle",action="store_true")
    parser.add_argument("--scale",type=Path)
    a=parser.parse_args(argv)
    plan=json.loads(a.plan.read_text())
    rows=inventory(a.inventory,a.ranks)
    require(not a.transition or (not a.zero and {int(r["rank"]) for r in rows}<={2,3,24,36}),
            "only the four public parent failures can enter this diagnostic")
    require(len(plan)==16 and all("train_block" not in c for c in plan),"public inference only")
    os.environ["GO2_TRIAL_MODEL_DIR"]=str(a.model)
    os.environ["GO2_TRIAL_SIM_CONFIG"]=str(a.config)
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR","/tmp/torch_go2")
    require(not a.scale or not (a.zero or a.transition),"separate scale study")
    require(not a.handoff or not (a.zero or a.scale),"handoff requires live solver")
    require(not a.loaded_restart or a.handoff,"restart transfer requires handoff")
    require(not a.front_transfer or (a.limited and a.loaded_restart), "front transfer requires loaded restart")
    require(not a.limited or a.handoff, "limited MPPI requires preview")
    require(not a.one_cycle or a.loaded_restart,"cycle requires restart transfer")
    oracle = None if a.zero or a.scale else Oracle(a.solver_source)
    try:
        sys.path.insert(0,str(a.source))
        from go2_gen2_engine import activate
        owner=activate(a.engine,a.output)
        try:
            import go2_flat_ab as ab
            import go2_gen2_phase_worker as phase
            if hasattr(phase,"check_panel"):
                phase.check_panel(plan)
            with phase.assembly(ab,plan,a.output):
                if a.scale:
                    from .go2_teacher96_scale import run
                    row,=rows
                    stats=run(a,plan,row,ab)
                elif a.zero:
                    from .go2_teacher96_zero import verify
                    row,=rows
                    stats=verify(a,plan,row,ab)
                else:
                    stats = experiment(a,rows,plan,ab,oracle)
        finally:
            owner.cleanup()
    finally:
        if oracle is not None:
            oracle.close()
    with (a.output/"receipt.json").open("x") as f:
        if a.scale:
            json.dump(dict(accepted=True,scope="frozen local action response",training=False,
                           promote=False,scale=stats),f,sort_keys=True)
            return
        if a.zero:
            json.dump(dict(accepted=True,scope="zero controller collection",training=False,
                           promote=False,zero=stats),f,sort_keys=True)
            return
        json.dump(dict(accepted=True,front_transfer=a.front_transfer,limited=a.limited,handoff=a.handoff,loaded_restart=a.loaded_restart,one_cycle=a.one_cycle,
                       scope="transition diagnosis" if a.transition else
                       "diagnostic collection only",oracle=oracle.proof,
                       training=False,promote=False,records=stats),f,sort_keys=True)


if __name__=="__main__":
    main()
