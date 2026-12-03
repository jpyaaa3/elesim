"""Single-shot installed D100 fault fixture. Use a fresh, private shared /trial.

Start one Sim and one Pilot with TRIAL_ROLE and their normal installed arguments.
Both containers must share the same Linux monotonic clock and bind mount. The
body pulse repeats the recorded +X disturbance. Only a real newly entered
coast brake admits the rail pulse. Missing evidence is an inconclusive trial.
"""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from queue import Full, Queue
import socket
import struct
import sys
import threading
import time

ROOT = Path('/trial')
PACKET = struct.Struct('!Qc')
MAX_AGE_NS = 500_000_000


class Trace:
    """Single writer; the control threads never serialize, flush or wait for disk."""
    def __init__(self, role):
        self.file = (ROOT / (role + '.jsonl')).open('x')
        self.queue = Queue(maxsize=4096)
        self.lost = False
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def record(self, name, **values):
        try:
            self.queue.put_nowait(dict(ns=time.monotonic_ns(), event=name, lost=self.lost, **values))
        except Full:
            self.lost = True

    def write(self):
        with self.file:
            while (row := self.queue.get()) is not None:
                print(json.dumps(row, allow_nan=False), file=self.file, flush=True)
            print(json.dumps(dict(event='closed', lost=self.lost)), file=self.file, flush=True)

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.thread.join()


@contextmanager
def installed_hook(cls, name, replacement):
    original = getattr(cls, name)
    setattr(cls, name, replacement)
    try:
        yield
    finally:
        setattr(cls, name, original)


class Receiver:
    """IPC is handled by a listener; Sim reads an immutable (time, command) pair."""
    def __init__(self):
        self.latest = (0, b'-')
        self.closed = threading.Event()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(ROOT / 'force.sock'))
        self.sock.settimeout(.2)
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.thread.start()

    def receive(self):
        while not self.closed.is_set():
            try:
                data = self.sock.recv(PACKET.size + 1)
            except socket.timeout:
                continue
            if len(data) == PACKET.size:
                stamp, command = PACKET.unpack(data)
                if stamp > self.latest[0] and command in (b'B', b'R', b'S'):
                    self.latest = (stamp, command)

    def close(self):
        self.closed.set()
        self.thread.join()
        self.sock.close()


def sim(trace):
    import torch
    from elesim_sim.main import main
    from elesim_sim.runtime import RuntimePrep, SimScene

    init, step = RuntimePrep.init_genesis, SimScene.step
    receiver = Receiver()
    prepared = {}
    remaining = {b'B': 6, b'R': 16}
    stopped = False
    bound_entity = None
    dt = None

    def prepare(runtime, *args, **kwargs):
        nonlocal bound_entity, dt
        result = init(runtime, *args, **kwargs)
        owner = runtime.app.sim_scene
        entity = owner.go2_entity
        device = entity.get_pos().device
        solver = owner.scene.sim.rigid_solver
        zero = torch.zeros((1, 3), device=device, dtype=torch.float32)
        start = time.monotonic_ns()
        for command, link, magnitude, local in (
            (b'B', entity.links[0], 180., False),
            (b'R', owner.mover.entity.get_link('housing'), 28., True),
        ):
            indices = torch.tensor([int(link.idx)], device=device, dtype=torch.int32)
            force = torch.tensor([[magnitude, 0., 0.]], device=device, dtype=torch.float32)
            solver.apply_links_external_wrench(force=zero, links_idx=indices, local=local)
            prepared[command] = (solver.apply_links_external_wrench, force, indices, local)
        if zero.is_cuda:
            torch.cuda.synchronize(device)
        bound_entity = entity
        dt = runtime.app.params.dt
        trace.record('prepared', duration_ns=time.monotonic_ns()-start)
        return result

    def advance(scene):
        nonlocal stopped
        stamp, cmd = receiver.latest
        if cmd == b'S' and not stopped:
            stopped = True
            trace.record('force_stopped', request_ns=stamp, step=scene.sim_step_count)
        if cmd not in remaining or not remaining[cmd]:
            return step(scene)
        start = time.monotonic_ns()
        if start-stamp > MAX_AGE_NS or scene.go2_entity is not bound_entity:
            remaining[cmd] = 0
            trace.record('pulse_rejected', command=cmd.decode())
            return step(scene)
        apply, force, indices, local = prepared[cmd]
        apply(force=force, links_idx=indices, local=local)
        issued = time.monotonic_ns()
        remaining[cmd] -= 1
        result = step(scene)
        trace.record('forced_step', command=cmd.decode(), request_ns=stamp,
                     begin_ns=start, issued_ns=issued, step=scene.sim_step_count, sim_time=scene.sim_time_s(dt))
        return result

    try:
        with installed_hook(RuntimePrep, 'init_genesis', prepare), installed_hook(SimScene, 'step', advance):
            return main()
    finally:
        receiver.close()


def pilot(trace):
    from contextlib import ExitStack
    from contextvars import ContextVar
    from elesim_pilot.mobile_manipulation.coordinator import Coordinator
    from elesim_pilot.main import main
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.runtime import SimPorts, LocalMap, ScanCollision

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setblocking(False)
    step, poll = BaseExecutor.step, SimPorts.poll
    recover, send, stop = SimPorts._recover_transport_arm, SimPorts._send, SimPorts.stop
    tick = 0
    active_executor = None
    pending = None
    observed = ContextVar('transport_recovery_ports', default=None)
    begin = Coordinator._begin
    footprint_free = LocalMap.footprint_free
    certify_segment = ScanCollision.certify_segment
    sent = set()
    finished = False

    def signal(command):
        if command in sent:
            return
        sent.add(command)
        stamp = time.monotonic_ns()
        try:
            sock.sendto(PACKET.pack(stamp, command), str(ROOT / 'force.sock'))
        except OSError as exc:
            trace.record('signal_failed', command=command.decode(), error=str(exc))
        else:
            trace.record('signal', tick=tick, command=command.decode(), request_ns=stamp)

    def executor_step(ex, pose, linear_speed, *args, **kwargs):
        nonlocal pending
        before = ex.stage
        result = step(ex, pose, linear_speed, *args, **kwargs)
        if ex is active_executor and not finished and b'S' not in sent:
            if (before != 'braking' and ex.stage == 'braking' and ex.brake_event
                    and ex.brake_event['reason'] == 'coast_blocked'):
                pending = b'R'
                trace.record('coast_brake', tick=tick, **ex.brake_event)
            elif (b'R' not in sent and b'B' not in sent and ex.index == len(ex.goal.path)-1
                  and ex.stage in ('approach', 'turn_and_approach') and linear_speed > .015
                  and .055 < math.dist(pose[:2], ex.goal.pose[:2]) < .121):
                pending = b'B'
        return result

    def check(ports, op):
        nonlocal tick, active_executor, pending
        tick += 1
        pending = None
        active_executor = op.get('executor') if op['phase'] == 'move_grasp' else None
        try:
            result = poll(ports, op)
            if pending and result is None:
                signal(pending)
            return result
        finally:
            active_executor = None

    def recovery(ports, op, snap, home):
        joint, body = snap['joint'], snap['base']
        trace.record('recovery_sample', tick=tick,
                     arm_received=joint['received'], base_received=body['received'],
                     settle_s=ports.s.settle_s, speed=math.hypot(*body['velocity']),
                     angular_speed=math.hypot(*body['angular']),
                     tilt=max(abs(x) for x in body['rpy'][:2]),
                     tilt_limit=ports.s.standing_tilt_tolerance_rad, q=joint['q'].tolist(), home=home.tolist(),
                     sim_time=joint['sim_time'], base_stamp=body['stamp'],
                     joint_stamp=joint['stamp'], stage=body['locomotion_stage'],
                     phase=op.get('transport_recovery', {}).get('phase', 'entry'))
        token = observed.set(ports)
        try:
            result = recover(ports, op, snap, home)
            trace.record('recovery_result', tick=tick, phase=op['transport_recovery']['phase'],
                         replan=bool(result and result.get('replan_transport')))
            return result
        finally:
            observed.reset(token)

    def motion(ports, *args, **kwargs):
        result = send(ports, *args, **kwargs)
        if observed.get() is ports:
            signal(b'S')
            trace.record('motion_sent', tick=tick, **kwargs)
        return result

    def phase(coordinator, name, *args, **kwargs):
        result = begin(coordinator, name, *args, **kwargs)
        trace.record('phase', plan=coordinator.plan_id, phase=name)
        return result

    def footprint(grid, *args, **kwargs):
        result = footprint_free(grid, *args, **kwargs)
        ports = observed.get()
        if ports is not None and ports.grid is grid:
            trace.record('footprint', tick=tick, accepted=bool(result))
        return result

    def segment(collision, *args, **kwargs):
        result = certify_segment(collision, *args, **kwargs)
        ports = observed.get()
        if ports is not None and ports.collision is collision:
            trace.record('segment', tick=tick, accepted=bool(result['accepted']))
        return result

    def end(ports, reason):
        nonlocal finished
        # Preparation may call stop before the trial. Only retire an armed fixture.
        try:
            return stop(ports, reason)
        finally:
            if sent:
                finished = True
                signal(b'S')
                trace.record('transport_stop', reason=reason)

    try:
        with ExitStack() as hooks:
            for cls, name, fn in ((Coordinator, '_begin', phase), (LocalMap, 'footprint_free', footprint),
                                  (ScanCollision, 'certify_segment', segment), (BaseExecutor, 'step', executor_step), (SimPorts, 'poll', check),
                                  (SimPorts, '_recover_transport_arm', recovery),
                                  (SimPorts, '_send', motion), (SimPorts, 'stop', end)):
                hooks.enter_context(installed_hook(cls, name, fn))
            return main()
    finally:
        sock.close()


if __name__ == '__main__':
    role = os.environ['TRIAL_ROLE']
    run = {'pilot': pilot, 'sim': sim}[role]
    trace = Trace(role)
    try:
        sys.exit(run(trace))
    finally:
        trace.close()
