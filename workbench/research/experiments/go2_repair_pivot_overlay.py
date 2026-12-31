"""Prepare a read-only Sim overlay and trace D100 motion in an isolated run.

Run the builder on a copy of the installed, attested Sim source. Mount the
result at the original module path only in the test container. The control
and trace helpers must be on that container's Python path. No imports from
Pilot, edits to an installation, endpoint selection or network actions.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter


RUNTIME_SHA = {
    '790f4867bba4d7e9f93a9cc12746b338ab26264ae41c6931608ec258f36083ab': 'b34',
    '8f604e68c80f358d1d9eb600ed5f24a0ad274c7de74e2c07e8213bd4948ee833': 'workspace',
    '442271ab04e4460aec744c985ee5a138f5a50afd234dc8ebe6b3ff7aa7a471d8': 'flow09',
    '92357487c3c028b6408d8cbf422f8efcc2be367fae6806376da26aa6024f3540': 'installed',
}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def transform(content):
    """Replace the factory import and add a monitor after the existing gates."""
    tree = ast.parse(content)
    checks = [s for s in ast.walk(tree) if isinstance(s, ast.If)
              and isinstance(s.test, ast.Attribute) and s.test.attr=='home_gait_enabled']
    if len(checks)!=1:
        raise ValueError('expected one optional Home gate')
    gate, = checks
    modules = [s for s in ast.walk(gate) if isinstance(s, ast.ImportFrom)
               and s.module=='elesim_sim.robot.go2.home_gait.controller']
    if len(modules)!=1 or ast.unparse(modules[0])!='from elesim_sim.robot.go2.home_gait.controller import HomeGait':
        raise ValueError('unsupported Home factory')
    body = ast.get_source_segment(content, gate)
    for field in ('floor_ent is not None','a.params.dt','a.params.substeps','gravity',
                  'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157',
                  'HomeGait(go2_entity, floor_ent, go2._leg_dof_idxs)'):
        if field not in body:
            raise ValueError('unsupported scene gate '+field)
    stmt = modules[0]
    lines = content.splitlines(keepends=True)
    context = ''.join(lines[gate.end_lineno:gate.end_lineno+3])
    if 'if go2_mirror:' not in context:
        raise ValueError('unsupported scene initialization order')
    indent = ' '*gate.col_offset
    lines.insert(gate.end_lineno,
                 indent+'if not go2_mirror:\n'+
                 indent+'    from go2_repair_pivot_overlay import observe_d100\n'+
                 indent+'    observe_d100(a.sim_scene.go2, a.go2_locomotion_config.home_gait_enabled)\n')
    lines[stmt.lineno-1:stmt.end_lineno] = [
        ' '*stmt.col_offset+'from go2_repair_pivot_control import automatic_pivot as HomeGait\n']
    prepared = ''.join(lines)
    compile(prepared, '<research-overlay>', 'exec')
    return prepared


def build(source, output):
    original = sha(source)
    if original not in RUNTIME_SHA:
        raise ValueError('unsupported Sim fingerprint '+original)
    if source.resolve()==output.resolve() or output.exists():
        raise ValueError('choose a fresh diagnostic output, never replace Sim')
    result = transform(source.read_text())
    with output.open('x') as stream:
        stream.write(result)
    return dict(source=original, kind=RUNTIME_SHA[original], prepared=sha(output), helper=sha(Path(__file__)))


def vector(value):
    if value is None:
        return None
    import numpy as np
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value).tolist()


def frozen(value):
    """Own a small control buffer without synchronizing CUDA on every tick."""
    if value is None:
        return None
    if hasattr(value, 'detach'):
        return value.detach().clone()
    import numpy as np
    return np.array(value, copy=True)


class Trace:
    """Read existing observations and record the actual solver and motor owner.

    Full snapshots are only taken on a change of segment, avoiding per-tick
    GPU readbacks to reproduce the original post-scan command and preload.
    """

    def __init__(self, go2, enabled):
        from elesim_sim import runtime
        from elesim_sim.robot.go2 import pympc_controller, pympc_jax
        from elesim_sim.robot.go2.home_gait import controller, entry_steps
        import go2_repair_pivot_control as control

        self.go2 = go2
        self.home = getattr(go2,'_home_gait',None)
        self.c = go2._controller
        self.engine = self.c._solver._solver
        self.no_trajectory = pympc_jax.NoFiniteTrajectory
        if bool(enabled) != (self.home is not None):
            raise RuntimeError('D100 Home eligibility mismatch')
        shape = (self.engine.samples, self.engine.iterations, self.engine.dt, self.engine.horizon)
        if (shape != (4096, 4, .02, 12) or not getattr(self.engine, '_batch_score', None)
                or self.c._solver.backend != 'jax_mppi'):
            raise RuntimeError('D100 needs original MPPI parameters and backend')
        self.tick = -1
        self.cmd = (0.,0.,0.)
        self.signature = None
        self.source = -1
        self.submits = self.success = self.no_finite = self.mpc_calls = self.writes = 0
        self.kind = self.previous = None
        self.robot = None
        self.contact_history = deque(maxlen=3)
        self.files = Path('/tmp/d100-walk')
        self.files.mkdir(exist_ok=True)
        self.stream = (self.files/f'trace-{id(self)}.jsonl').open('x',buffering=1)
        paths = [Path(inspect.getfile(m)) for m in (
            control, controller, entry_steps, pympc_controller, pympc_jax, runtime)]
        paths.extend([Path(__file__),Path('/opt/elesim/config/config.yaml')])
        info = dict(enabled=bool(enabled), shape=shape, started=perf_counter(),
                    sha={p.name:sha(p) for p in paths})
        print('[d100-walk]',json.dumps(info), flush=True)
        self.emit(dict(setup=info))
        self.bind_robot()
        self.command = go2.set_planar_velocity
        self.step = go2.step
        self.mpc = self.c.step
        self.dispatch = self.engine.dispatch_control
        go2.set_planar_velocity = self.command_hook
        go2.step = self.action
        self.c.step = self.controller
        self.engine.dispatch_control = self.solver

    def emit(self, row):
        self.stream.write(json.dumps(row, separators=(',',':'), default=vector)+'\n')

    def bind_robot(self):
        # Scene rebuilds can replace the Genesis entity while retaining Go2.
        robot = self.go2._entity
        if robot is self.robot:
            return
        self.robot = robot
        self.previous = self.kind = None
        self.signature = None
        self.contact_history.clear()
        for mode in ('position','force'):
            key = 'control_dofs_'+mode
            setattr(robot, key, self.writer(getattr(robot, key), mode))

    def writer(self, method, mode):
        def write(target, *args, **kwargs):
            idx = kwargs.get('dofs_idx_local')
            if idx is not None and tuple(idx)==tuple(self.go2._leg_dof_idxs):
                self.writes += 1
                self.kind = mode
                self.previous = frozen(target)
            return method(target, *args, **kwargs)
        return write

    def command_hook(self, vx, vy, wz):
        self.cmd = (float(vx), float(vy), float(wz))
        return self.command(vx, vy, wz)

    def controller(self, *args, **kwargs):
        self.mpc_calls += 1
        return self.mpc(*args, **kwargs)

    def solver(self, *args, **kwargs):
        source = self.tick
        self.submits += 1
        receive, wait = self.dispatch(*args, **kwargs)

        def finish():
            try:
                result = receive()
            except self.no_trajectory:
                self.no_finite += 1
                raise
            self.success += 1
            self.source = source
            return result
        return finish, wait

    def remember_contacts(self):
        """At control k preserve the latest completed solve, including gaps."""
        reader = getattr(self.c, '_state_reader', None)
        force = getattr(reader, '_physics_contact_force', None)
        if force is None:
            self.contact_history.clear()
        else:
            self.contact_history.append((self.tick, frozen(force)))

    def snapshot(self):
        c, r = self.c, self.robot
        force = self.contact_history[-1][1] if self.contact_history else None
        ids = list(c._foot_link_indices)
        history = []
        for t, v in self.contact_history:
            rows = vector(v)
            history.append(dict(tick=t, forces=[rows[i] for i in ids]))
        m = self.engine
        # Serialize immediately before the next command. Genesis returns views.
        return dict(qpos=vector(r.get_qpos()), dq=vector(r.get_dofs_velocity()),
                    legs=list(self.go2._leg_dof_idxs), standing=vector(c._standing_q),
                    last=vector(self.previous), last_mode=self.kind,
                    held=vector(getattr(c._stance_hold, 'command', None)),
                    foot_ids=ids, foot_pos=vector(r.get_links_pos(links_idx_local=ids)),
                    foot_quat=vector(r.get_links_quat(links_idx_local=ids)),
                    contact_history=history, sim_time=getattr(c,'_sim_time',None),
                    last_solve=getattr(c._solver,'_last_simulation_time',None),
                    contact=vector(force), observed=vector(c._contact_gait.observed_normal),
                    stance=vector(c._contact_gait.confirmed),
                    shares=vector(c._contact_gait.load), seed=int(m.seed), rng=vector(m._key),
                    mean=vector(m._mean), pending=bool(c._prediction is not None),
                    gait_age=c._contact_gait.time)

    def action(self, *args, **kwargs):
        self.tick += 1
        self.bind_robot()
        self.remember_contacts()
        g = self.home
        before = getattr(g,'phase',None)
        request = getattr(g,'request',None)
        segment = getattr(g,'segment',None)
        moving = any(abs(x)>1e-6 for x in self.cmd)
        signature = ((request,segment,moving) if request is not None
                     else tuple((x>0)-(x<0) for x in self.cmd))
        snapshot = None
        if signature != self.signature:
            initialized = self.signature is not None
            self.signature = signature
            if initialized or moving or request is not None:
                snapshot = self.snapshot()
        writer = self.mpc_calls
        self.writes = 0
        start = perf_counter()
        result = self.step(*args, **kwargs)
        ms = 1000*(perf_counter()-start)
        c = self.c
        row = dict(tick=self.tick, time=start, ms=ms, cmd=self.cmd, request=request, segment=segment,
                   arm=self.go2._arm_q, arm_home=getattr(self.go2,'_gait_arm_home',False),
                   stage=c.locomotion_stage, before=before, phase=getattr(g,'phase',None),
                   output=getattr(g,'tick',0), reason=getattr(g,'reason',''),
                   fault=c.fault_reason, recovery=getattr(c,'_walking_recovery',False),
                   mode=self.kind, writes=self.writes,
                   calls=self.mpc_calls-writer, pending=c._prediction is not None, source=self.source,
                   submits=self.submits, accepted=self.success, rejected=self.no_finite,
                   target=c._command_shaper.target.yaw_rate)
        if snapshot:
            row['snapshot'] = snapshot
        if g and (before=='entry' or g.active or before in ('travel','brake')):
            step = getattr(g,'entry_steps',None)
            row.update(loads=vector(g.solved_loads), leg=getattr(step,'leg',None),
                       progress=getattr(step,'steps',None), age=getattr(step,'ticks',None),
                       search_ms=getattr(step,'search_ms',None))
        elif c.locomotion_stage != 'stand':
            row.update(observed=c._contact_gait.observed_normal, forces=c._forces)
        self.emit(row)
        return result


def observe_d100(go2, enabled):
    go2._d100_trace = Trace(go2, enabled)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.runtime,args.output)))
