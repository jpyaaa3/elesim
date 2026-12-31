"""Read-only Go2 solver and snapshot overlays on the isolated physical bench.

No common Sim module is replaced. The checkout state reader is bound only to
the staged walking controller. A third development arm can submit a measured
solve on one dedicated worker while the controller computes the swing effort.
Its thread never advances the plant, commits a force or writes to the robot.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover import TrialBench, bind, development, unpack
else:
    from go2_robust_handover import TrialBench, bind, development, unpack


ROOT = Path(__file__).resolve().parent
PINS = {
    'pympc_jax.py': 'c39eded4e969fe9394e7ce701b095fdcd3e4f487f733b0963882c93817c84508',
    'control_state.py': '6b1023aaa6ff9d8936ae11c725ea58a85a29fb2602a7b10ee289b9275799ad4e',
}
SPANS = ('dispatch_queue', 'dispatch_work', 'dispatch_join', 'host_window', 'host_overlap',
         'receipt', 'optimizer', 'pack_compact', 'solver_impl', 'foot_projection', 'constraints',
         'bridge', 'payload_apply', 'stance_damping', 'gait_update')


def study(prior, label):
    """Same disclosed physical clocks for the serial and threaded controls."""
    if label not in ('Solver', 'Reader', 'Fanout'):
        raise ValueError('Unknown overlay study')
    cases = []
    for c in development(prior):
        if c['path'] == 'bearing' and label != 'Fanout':
            continue
        mode = 'fanout' if label == 'Fanout' and c['path'] == 'overlap' else 'overlap'
        cases.append(dict(c, go2_overlay='solver' if label == 'Solver' else 'reader', path=mode,
                          name=f"study-{label}-four-{c['key']}-{c['seed']}-{mode}"))
    return cases


def schedule(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError('Empty overlay schedule')
    profile = plan[0]['go2_overlay']
    if profile not in ('solver', 'reader') or any(c['go2_overlay'] != profile for c in plan):
        raise ValueError('One isolated process for each overlay')
    if any(c['path'] not in ('overlap', 'fanout') for c in plan):
        raise ValueError('Overlay experiment requires an actual hybrid transition')
    # Validate candidate roles and signed identities with the same registry.
    valid = unpack([dict(c, path='overlap') for c in plan])
    return profile, [(dict(c, path=src['path']), tags) for src, (c, tags) in zip(plan, valid)]


def check_files(directory, profile):
    if profile not in ('solver', 'reader'):
        raise ValueError('Unregistered checkout')
    for name, expected in PINS.items():
        path = directory/name
        if name == 'control_state.py' and profile == 'solver':
            if path.exists():
                raise ValueError('Solver-only study must omit the extra control reader')
            continue
        if (path.is_symlink() or not path.is_file() or
                sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError('Missing or changed checkout source '+name)


def activate(stack, profile):
    """Select immutable staged Go2 inputs in a fresh worker process."""
    check_files(ROOT, profile)
    import elesim_sim.robot.go2 as go
    if any(go.__name__+'.'+key in sys.modules for key in ('pympc_controller', 'pympc_jax')):
        raise RuntimeError('Must install the study bindings before constructing Go2')
    go.__path__.insert(0, str(ROOT))
    from elesim_sim.robot.go2 import pympc_controller, pympc_jax
    for name, module in (('pympc_controller', pympc_controller), ('pympc_jax', pympc_jax)):
        if Path(module.__file__).resolve() != ROOT/(name+'.py'):
            raise RuntimeError('Wrong staged '+name)
    original = pympc_controller.EntityControlStateReader
    if profile == 'reader':
        # "control_state" is the isolated file at /trial/src/control_state.py.
        # Never alias or replace elesim_sim.simulation.genesis.control_state.
        import control_state
        if Path(control_state.__file__).resolve() != ROOT/'control_state.py':
            raise RuntimeError('Wrong staged state reader')
        bind(stack, pympc_controller, 'EntityControlStateReader',
             lambda _: control_state.EntityControlStateReader)
    return original, pympc_controller.EntityControlStateReader


class MeasuredDispatch:
    """A single outstanding measured request and a blocking same-tick receipt.

    This wrapper is *inside* the SameTick guards and *outside* the native audit
    wrapper. It moves submission, including ticket creation, as one operation.
    The original receipt still performs all validation on the owner thread.
    """
    def __init__(self, executor, tick):
        self.executor = executor
        self.tick = tick
        self.transfer = None
        self.pending = None
        self.spans = {}
        self.sent = []
        self.received = []

    def active(self, k):
        return bool(self.transfer and self.transfer.taken and self.transfer.taken[-1] == k)

    def measure(self, label):
        def wrap(method):
            def timed(*args, **kwargs):
                k = self.tick()
                if not self.active(k):
                    return method(*args, **kwargs)
                t = perf_counter()
                try:
                    return method(*args, **kwargs)
                finally:
                    ms = (perf_counter()-t)*1000.
                    row = self.spans.setdefault(k, {})
                    row[label] = row.get(label, 0.)+ms
            return timed
        return wrap

    def dispatch(self, method):
        def issue(*args, **kwargs):
            if self.pending is not None:
                raise RuntimeError('Overlapping measured submissions')
            k = self.tick()
            if not self.active(k):
                return method(*args, **kwargs)
            row = self.spans.setdefault(k, {})

            def send():
                start = perf_counter()
                if self.tick() != k:
                    raise RuntimeError('Measured dispatch crossed the owner clock')
                receive = method(*args, **kwargs)
                return receive, start, perf_counter()

            requested = perf_counter()
            if self.executor is None:
                immediate = send()
            else:
                future = self.executor.submit(send)
            self.pending = k
            self.sent.append(k)
            released = perf_counter()

            def commit():
                if self.pending != k:
                    raise RuntimeError('Duplicate measured receipt')
                join = perf_counter()
                try:
                    receive, start, stop = immediate if self.executor is None else future.result()
                    ready = perf_counter()
                    if self.tick() != k:
                        raise RuntimeError('Measured result crossed the owner clock')
                    row.update(dispatch_queue=1000.*(start-requested),
                               dispatch_work=1000.*(stop-start),
                               dispatch_join=1000.*(ready-join),
                               host_window=1000.*(join-released),
                               host_overlap=1000.*max(0., min(join, stop)-max(released, start)))
                    t = perf_counter()
                    result = receive()
                    row['receipt'] = 1000.*(perf_counter()-t)
                    self.received.append(k)
                    return result
                finally:
                    self.pending = None
            return commit
        return issue


class OverlayBench(TrialBench):
    def __init__(self, executor, readers, setup_ms):
        super().__init__()
        self.executor = executor
        self.setup_ms = setup_ms
        prior, current = readers
        if type(self.c._state_reader) is not current:
            raise RuntimeError('Staged state reader did not reach the active Go2')
        for obj in (OverlayBench, prior, current, type(self.c._bridge),
                    type(self.c._payload), type(self.impl), type(self.c._solver)):
            file = Path(inspect.getfile(obj)).resolve()
            self.pins[str(file)] = sha256(file.read_bytes()).hexdigest()
        if Path(inspect.getfile(type(self.impl))).resolve() != ROOT/'pympc_jax.py':
            raise RuntimeError('Different solver implementation entered the trial')

    def reset(self, case):
        parallel = case['path'] == 'fanout'
        stage = self.stage = MeasuredDispatch(self.executor if parallel else None,
                                               lambda: self.audit.tick)
        if parallel and self.executor is None:
            raise RuntimeError('Uninitialized submission worker')
        bind(self.scope, self.c._solver, 'dispatch_measured', stage.dispatch)
        super().reset(dict(case, path='overlap'))
        stage.transfer = self.transfer
        module = inspect.getmodule(type(self.c))
        for obj, attr, label in (
                (self.impl, '_optimize', 'optimizer'),
                (self.impl._input_layout, 'pack_compact', 'pack_compact'),
                (self.impl, 'dispatch_control', 'solver_impl'),
                (module, 'stance_end_foothold', 'foot_projection'),
                (module, 'support_actuator_constraints', 'constraints'),
                (self.c._bridge, 'read_pin_q_dq', 'bridge'),
                (self.c._payload, 'apply', 'payload_apply'),
                (self.c, '_stance_damping_reference', 'stance_damping'),
                (module.ContactGatedGait, 'update', 'gait_update')):
            bind(self.scope, obj, attr, stage.measure(label))

    def extra(self, case, source):
        out = super().extra(dict(case, path='overlap'), source)
        stage = self.stage
        if (stage.pending is not None or not np.array_equal(stage.received, out['handover_received'])):
            raise RuntimeError('Mismatch between submission and receipt audit')
        times = np.zeros((len(source), len(SPANS)))
        for k, row in stage.spans.items():
            times[k] = [row.get(name, 0.) for name in SPANS]
        reader = self.c._state_reader
        pinned = getattr(reader, '_host_packet', None)
        out.update(overlay_ms=times, overlay_fields=SPANS, worker_setup_ms=self.setup_ms,
                   overlay_sent=np.asarray(stage.sent, dtype=int),
                   overlay_received=np.asarray(stage.received, dtype=int),
                   overlay_pinned=bool(pinned is not None and pinned.is_pinned()),
                   overlay_graph=getattr(reader, '_read_graph', None) is not None,
                   overlay_prescribed=getattr(self.robot._solver, '_prescribed_packet', None) is not None)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    profile, jobs = schedule(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        readers = activate(scope, profile)
        start = perf_counter()
        pool = None
        if any(case['path'] == 'fanout' for case, _ in jobs):
            pool = scope.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='measured'))
            pool.submit(perf_counter).result()
        bench = OverlayBench(pool, readers, 1000.*(perf_counter()-start))
        for case, tags in jobs:
            bench.run(case, args.out/(case['name']+'.npz'), tags, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
