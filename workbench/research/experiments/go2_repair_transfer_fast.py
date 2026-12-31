"""Paired, output-preserving MPPI reset and payload preparation experiment.

Run inside the same staged Sim image as go2_repair_transfer. No engine,
contact, actuation or sampling parameters change. Every actual MPPI entry
still resets its solver and dispatches a fresh measured-state optimization.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_repair_transfer import Bench, PROFILES, cases
else:
    from go2_repair_transfer import Bench, PROFILES, cases


class Preparation:
    """Caches live for one static-model trial, ending before the next reset."""

    def __init__(self, controller, impl, tick):
        self.controller = controller
        self.impl = impl
        self.tick = tick
        self.entering = False
        self.initial = None
        self.pending = None
        self.solver_resets = []
        self.static_reuse = []
        self.sample_reuse = []

    def transfer(self, original):
        def take(*args, **kw):
            self.entering = True
            try:
                return original(*args, **kw)
            finally:
                self.entering = False
        return take

    def reset_solver(self, original):
        def reset():
            impl = self.impl
            parameters = (impl.seed, impl.horizon, impl.device)
            if self.entering and self.initial is not None and self.initial[0] == parameters:
                # JAX device arrays are immutable and the optimizer does not
                # donate these inputs. Neither the outgoing key nor its force
                # mean is a valid initial state for the returning owner.
                impl._mean = None
                impl._key, impl._zero_mean = self.initial[1:]
                self.solver_resets.append(self.tick())
                return
            original()
            self.initial = (parameters, impl._key, impl._zero_mean)
        return reset

    def reset_payload(self, original):
        def reset():
            payload = self.controller._payload
            static = payload._properties
            self.pending = None
            # A live owner change clears the finite-difference history. Only
            # authored link masses, offsets and inertia survive the change.
            keep = self.entering and payload._properties_ready and static is not None
            original()
            if keep:
                payload._properties = static
                payload._properties_ready = True
                self.static_reuse.append(self.tick())
        return reset

    def measure(self, original):
        def sample(*, dt=None, snapshot=None, include_inertia=True):
            payload = self.controller._payload
            tick = self.tick()
            pending, self.pending = self.pending, None
            if (snapshot is None or snapshot.entity is not payload._arm
                    or not self.solver_resets or self.solver_resets[-1] != tick):
                return original(dt=dt, snapshot=snapshot, include_inertia=include_inertia)
            if dt is None and not include_inertia:
                # The capture check and CCRBA patch request the same live
                # payload twice. Evaluate all inertial terms on the first
                # call, without committing the velocity history yet.
                full = original(snapshot=snapshot, include_inertia=True)
                if full is None:
                    return None
                self.pending = tick, snapshot, full
                return type(full)(full.mass_kg, full.com_world, full.vel_world, None)
            if (pending is not None and tick == pending[0] and snapshot is pending[1]
                    and dt == self.controller._dt and include_inertia
                    and np.linalg.norm(pending[2].vel_world) >= .02):
                # A near-zero readback still takes the original pose-delta
                # fallback. Normal measurements commit the original history.
                full = pending[2]
                payload._previous_com_world = full.com_world.copy()
                payload._previous_snapshot = None
                self.sample_reuse.append(tick)
                return full
            return original(dt=dt, snapshot=snapshot, include_inertia=include_inertia)
        return sample


def bind(stack, obj, name, wrap):
    """Instance-only measurement scope. Preserve any existing audit wrapper."""
    if name in vars(obj):
        stack.callback(setattr, obj, name, getattr(obj, name))
    else:
        stack.callback(delattr, obj, name)
    setattr(obj, name, wrap(getattr(obj, name)))


class Timers:
    def __init__(self, audit):
        self.audit = audit
        self.spans = {}

    def watch(self, name):
        def instrument(method):
            def timed(*args, **kw):
                t = perf_counter()
                try:
                    return method(*args, **kw)
                finally:
                    ms = (perf_counter()-t)*1.e3
                    row = self.spans.setdefault(self.audit.tick, {})
                    row[name] = row.get(name, 0.)+ms
            return timed
        return instrument


class Paired(Bench):
    def __init__(self):
        super().__init__()
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(dict(case, path='catch'))
        self.timers = timer = Timers(self.audit)
        self.preparation = prep = Preparation(self.c, self.impl, lambda: self.audit.tick)
        if case['path'] == 'prepared':
            bind(self.scope, self.c, 'take_running_gait', prep.transfer)
            bind(self.scope, self.impl, 'reset', prep.reset_solver)
            if self.c._payload is not None:
                bind(self.scope, self.c._payload, 'reset', prep.reset_payload)
                bind(self.scope, self.c._payload, 'measure', prep.measure)
        for name in ('read_walk_snapshot', 'take_running_gait', '_sample', '_transfer_com',
                     '_predict_touchdowns', '_airborne_torques', '_torques', '_set_swing_damping'):
            bind(self.scope, self.c, name, timer.watch(name))
        bind(self.scope, self.impl, 'reset', timer.watch('solver_reset'))
        if self.c._payload is not None:
            bind(self.scope, self.c._payload, 'measure', timer.watch('payload'))

    def run(self, case, dest):
        with ExitStack() as self.scope:
            super().run(case, dest)
        with np.load(dest, allow_pickle=False) as trial:
            owners = trial['source'][:case['n'], 0]
        first = np.flatnonzero((owners[1:] == 1) & (owners[:-1] == 2))+1
        prep = self.preparation
        print('TRANSFER_PROFILE', json.dumps(dict(name=case['name'],
            solver_resets=prep.solver_resets, static_reuse=prep.static_reuse, sample_reuse=prep.sample_reuse,
            first={str(k): self.timers.spans[k] for k in first})), flush=True)


def validate_pair(before, after):
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        for name in ('rows', 'arm0', 'stand', 'mu', 'write', 'source', 'infer', 'phase', 'stage',
                     'finish', 'history', 'fault', 'packet_error', 'pins'):
            if not np.array_equal(a[name], b[name]):
                return name
    return ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keys', choices=['WQ', 'SE'], nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--profiles', choices=PROFILES, nargs='+', default=['four'])
    parser.set_defaults(paths=['catch', 'prepared'], forward_power=4.5, brake='transfer', film=False,
                        stress=None, novel=None)
    args = parser.parse_args()
    plans = list(cases(args))
    args.out.mkdir(parents=True, exist_ok=True)
    bench = Paired()
    mismatches = []
    for i, case in enumerate(plans):
        dest = args.out/(case['name']+'.npz')
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                if json.loads(str(old['case'])) != case or json.loads(str(old['pins'])) != bench.pins:
                    raise ValueError(f'Existing incompatible output {dest}')
        else:
            bench.run(case, dest)
        if i % 2:
            first = args.out/(plans[i-1]['name']+'.npz')
            error = validate_pair(first, dest)
            print('TRANSFER_PARITY', first.stem, dest.stem, error or 'exact', flush=True)
            if error:
                mismatches.append((first.stem, dest.stem, error))
    if mismatches:
        raise RuntimeError(f'Output mismatch {mismatches}')


if __name__ == '__main__':
    main()
