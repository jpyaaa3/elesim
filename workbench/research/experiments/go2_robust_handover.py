"""Measured, same-tick MPPI reentry study for the isolated G execution.

Both implementations retain the current physical snapshot, stochastic solver
size, force validation, actuator ownership and all original outer clocks.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

if __package__:
    from .go2_repair_transfer import Bench
    from .go2_repair_transfer_bearing import BearingBench
    from .go2_repair_transfer_fast import Preparation, Timers, bind
    from .go2_repair_transfer_packet import Preview, SnapshotAudit
else:
    from go2_repair_transfer import Bench
    from go2_repair_transfer_bearing import BearingBench
    from go2_repair_transfer_fast import Preparation, Timers, bind
    from go2_repair_transfer_packet import Preview, SnapshotAudit


def development(prior):
    """Two disclosed four-edge commands. Counterbalance the order per direction."""
    from .go2_robust_integration import cases, trial_input
    inputs = []
    for item in cases(prior):
        c = item['condition']
        if (item['group'] != 'transfer' or c['profile'] != 'four'
                or c['seed'] != 1214001):
            continue
        variants = ('bearing', 'overlap')
        for mode in (variants if c['key'] == 'WQ' else variants[::-1]):
            row = trial_input(item, 'hybrid', hybrid=mode)
            row['name'] = f"study-{c['profile']}-{c['key']}-{c['seed']}-{mode}"
            inputs.append(row)
    if len(inputs) != 4 or {c['key'] for c in inputs} != {'WQ', 'SE'}:
        raise ValueError('Expected WQ and SE public development pairs')
    return inputs


ROLES = {'mpc': 'MPPI', 'mixed': 'mixed', 'bearing': 'hybrid',
         'prepared': 'hybrid', 'overlap': 'hybrid'}
CLOCKS = ('read_walk_snapshot', 'take_running_gait', '_sample', '_transfer_com',
          '_predict_touchdowns', '_airborne_torques', '_torques', '_set_swing_damping',
          'solver_reset', 'payload', 'dispatch', 'pending_host', 'receive', 'early_damping')
FIRST = ('tick', 'read', 'sampled', 'payload', 'solver_reset', 'static_reuse',
         'sample_reuse', 'preview_hit', 'early_damping', 'rollback', 'accepted')


def unpack(plan):
    """Separate immutable evidence tags from the runner's physical case."""
    if not isinstance(plan, list) or not plan:
        raise ValueError('A nonempty staged plan is required')
    jobs, names = [], set()
    for entry in plan:
        case = dict(entry)
        tag = case.pop('evidence', None)
        name = case['name']
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)
                or name in names or case['path'] not in ROLES):
            raise ValueError('Unknown controller or unsafe/duplicate output name')
        names.add(name)
        if tag is not None:
            if (set(tag) != {'case_id', 'role', 'freeze', 'plan_hash', 'policy_sha256'}
                    or tag['role'] != ROLES[case['path']]
                    or name != tag['case_id']+'--'+tag['role']
                    or any(not re.fullmatch(r'[0-9a-f]{64}', tag[k])
                           for k in ('freeze', 'plan_hash', 'policy_sha256'))):
                raise ValueError('Invalid G evidence tags')
        elif not name.startswith('study-'):
            raise ValueError('Only public study cases can run without evidence tags')
        jobs.append((case, tag or {}))
    return jobs


class SameTick:
    """Overlap only the passive coefficient change with a fresh dispatch.

    A confirmed transfer has already left the actuators in pure force mode.
    The swing mask is computed by the original airborne-torque calculation,
    independently of the optimal ground forces. No simulation step or external
    torque command can occur until the measured receipt is validated. On an
    invalid solve, restore the previous passive mask before fault handling.
    """

    def __init__(self, controller, timers, enable):
        self.c = controller
        self.timers = timers
        self.enable = enable
        self.taken = []
        self.early = []
        self.rollback = []
        self.accepted = []
        self.pending = None
        self.previous = None

    @property
    def tick(self):
        return self.timers.audit.tick

    def take(self, method):
        def run(*args, **kwargs):
            result = method(*args, **kwargs)
            if result:
                self.taken.append(self.tick)
            return result
        return run

    def dispatch(self, method):
        submit = self.timers.watch('dispatch')(method)

        def start(*args, **kwargs):
            if self.pending is not None:
                raise RuntimeError('Previous measured receipt still outstanding')
            k = self.tick
            if not self.taken or self.taken[-1] != k:
                return method(*args, **kwargs)
            receive = submit(*args, **kwargs)
            self.pending = k
            launch = perf_counter()
            finish = self.timers.watch('receive')(receive)

            def commit():
                if self.pending != k:
                    raise RuntimeError('Measured receipt is no longer outstanding')
                self.timers.spans[k]['pending_host'] = (perf_counter()-launch)*1000
                try:
                    if self.tick != k:
                        raise RuntimeError('Measured receipt crossed a physics tick')
                    result = finish()
                    self.accepted.append(k)
                    return result
                except BaseException:
                    if self.previous is not None:
                        self.c._set_swing_damping(self.previous)
                        self.rollback.append(k)
                    raise
                finally:
                    self.previous = None
                    self.pending = None
            return commit
        return start

    def airborne(self, method):
        def run(*args, **kwargs):
            tau, free = method(*args, **kwargs)
            c = self.c
            if (self.enable and self.pending == self.tick and self.previous is None
                    and c._entry_effort is not None and c._step_i == 0 and c._torque_mode_active
                    and not c._walking_recovery and not c._settling):
                mask = getattr(c, '_swing_damping_mask', None)
                if np.shape(mask) == (4,) and not np.array_equal(free, mask):
                    self.previous = mask.copy()
                    self.timers.watch('early_damping')(c._set_swing_damping)(free)
                    self.early.append(self.tick)
            return tau, free
        return run


def first_returns(source, stop):
    owner = np.asarray(source)[:stop, 0]
    return np.flatnonzero((owner[1:] == 1) & (owner[:-1] == 2))+1


class TrialBench(BearingBench):
    def __init__(self):
        super().__init__()
        from elesim_sim.robot.go2.locomotion import command
        for module in (TrialBench, Preparation, Preview, command):
            path = Path(inspect.getfile(module)).resolve()
            self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        mode = case['path']
        if ROLES[mode] == 'hybrid':
            BearingBench.reset(self, case)
        else:
            Bench.reset(self, case)
        self.timers = timings = Timers(self.audit)
        c, scope = self.c, self.scope
        tick = lambda: self.audit.tick
        self.transfer = transfer = SameTick(c, timings, mode == 'overlap')
        self.preparation = prep = Preparation(c, self.impl, tick)
        self.preview = None
        self.monitor = audit = SnapshotAudit(tick)
        start = perf_counter()
        if mode in ('overlap', 'prepared'):
            bind(scope, c, 'take_running_gait', prep.transfer)
            bind(scope, self.impl, 'reset', prep.reset_solver)
            bind(scope, c._payload, 'reset', prep.reset_payload)
            bind(scope, c._payload, 'measure', prep.measure)
            self.preview = Preview(c, tick)
            bind(scope, c, '_predict_touchdowns', self.preview.predict)
        self.precompute_ms = 1000*(perf_counter()-start)
        if ROLES[mode] == 'hybrid':
            bind(scope, c._state_reader, 'read', audit.read)
            bind(scope, c, '_sample', audit.watch(audit.sampled))
            bind(scope, c._payload, 'measure', audit.watch(audit.payload))
            bind(scope, c, 'take_running_gait', transfer.take)
            bind(scope, c._solver, 'dispatch_measured', transfer.dispatch)
            for name in CLOCKS[:8]:
                bind(scope, c, name, timings.watch(name))
            bind(scope, c, '_airborne_torques', transfer.airborne)
            bind(scope, self.impl, 'reset', timings.watch('solver_reset'))
            bind(scope, c._payload, 'measure', timings.watch('payload'))

    def extra(self, case, source):
        x, p = self.transfer, self.preparation
        if x.pending is not None:
            raise RuntimeError('Measured receipt crossed the trial boundary')
        actual = first_returns(source, case['n'])
        reads = {}
        if ROLES[case['path']] == 'hybrid':
            reads = self.monitor.check(actual)
        hit = self.preview.hit if self.preview else ()
        first = []
        for k in sorted(set(map(int, actual)).union(x.taken)):
            first.append([k, *reads.get(k, (0, 0, 0)), k in p.solver_resets, k in p.static_reuse,
                          k in p.sample_reuse, k in hit, k in x.early, k in x.rollback, k in x.accepted])
        times = np.zeros((len(source), len(CLOCKS)))
        for k, spans in self.timers.spans.items():
            if 0 <= k < len(times):
                times[k] = [spans.get(name, 0.) for name in CLOCKS]
        i = self.impl
        return dict(solver_spec=np.array([i.samples, i.iterations, i.dt, i.horizon]),
                    handover_ms=times, handover_fields=CLOCKS, handover_precompute_ms=self.precompute_ms,
                    handover_first=np.asarray(first, dtype=int).reshape(-1, len(FIRST)), first_fields=FIRST,
                    handover_taken=np.asarray(x.taken, dtype=int),
                    handover_early=np.asarray(x.early, dtype=int),
                    handover_rollback=np.asarray(x.rollback, dtype=int),
                    handover_received=np.asarray(x.accepted, dtype=int))

    def run(self, case, dest, tags, study_hash):
        if dest.exists():
            raise FileExistsError(dest)
        with TemporaryDirectory(dir=dest.parent) as scratch:
            raw = Path(scratch)/dest.name
            with ExitStack() as self.scope:
                Bench.run(self, case, raw)
            with np.load(raw, allow_pickle=False) as result:
                extra = self.extra(case, result['source'])
                data = {key: result[key] for key in result.files}
            out = raw.with_suffix('.ready')
            with out.open('xb') as f:
                np.savez_compressed(f, **data, **extra, **tags, study_plan_sha256=study_hash)
            os.link(out, dest)
        print('HANDOVER_TIMES', case['name'], extra['handover_first'].tolist(),
              'precompute', self.precompute_ms, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    jobs = unpack(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    bench = TrialBench()
    for case, tags in jobs:
        bench.run(case, args.out/(case['name']+'.npz'), tags, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
