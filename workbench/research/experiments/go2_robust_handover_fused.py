"""Paired first-step host preparation study. Run on the isolated Go2 bench."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from . import go2_robust_handover_entry as entry
    from .go2_robust_handover_geometry import GeometryBench, activate, bind, schedule, study as prior_study
else:
    import go2_robust_handover_entry as entry
    from go2_robust_handover_geometry import GeometryBench, activate, bind, schedule, study as prior_study


def study(prior, *, static=True):
    rows = []
    for c in prior_study(prior):
        path = 'project' if c['path'] == 'overlap' else 'fused'
        paths = (path, 'static') if static and path == 'fused' else (path,)
        for variant in (paths if c['key'] == 'WQ' else paths[::-1]):
            name = f"study-Fused-{c['profile']}-{c['key']}-{c['seed']}-{variant}"
            rows.append(dict(c, path=variant, name=name))
    return rows


def paired(plan):
    if not isinstance(plan, list) or len(plan) not in (4, 6):
        raise ValueError('expected two public directions and two or three comparison paths')
    n = len(plan)//2
    paths = ['project', 'fused', 'static'][:n]
    expected = [('WQ', p) for p in paths] + [('SE', p) for p in reversed(paths)]
    for c, (key, path) in zip(plan, expected):
        if (c['key'] != key or c['path'] != path or c['profile'] != 'four'
                or c['seed'] != 1214001 or c['edges'] != [210, 260, 310, 360]
                or c['n'] != 410 or c['tail'] != 220 or c['go2_overlay'] != 'reader'
                or 'evidence' in c):
            raise ValueError('only public WQ and SE pairs are allowed')
    for group in (plan[:n], plan[n:]):
        if any(dict(group[0], path=b['path'], name=b['name']) != b for b in group[1:]):
            raise ValueError('different physical inputs in an entry pair')
    return schedule([dict(c, path='overlap') for c in plan])


class FusedBench(GeometryBench):
    def __init__(self, readers):
        from elesim_sim.robot.go2.pympc_jax import _MppiInputLayout
        self.upload = upload = entry.Upload()
        with ExitStack() as warm:
            bind(warm, _MppiInputLayout, 'pack_compact', upload.observe)
            super().__init__(readers)
        start = perf_counter()
        self.parity = {name: upload.check(self.impl, packet=packet)
                       for name, packet in upload.probes(self.impl)}
        self.upload_test_ms = 1.e3*(perf_counter()-start)
        self.expanded = None
        self.static_ms = 0.
        import numba
        self.compiler = numba.__version__
        for module in (entry, FusedBench):
            p = Path(inspect.getfile(module)).resolve()
            self.pins[str(p)] = sha256(p.read_bytes()).hexdigest()
        module = inspect.getmodule(type(self.c))
        start = perf_counter()
        self.landing = entry.Landing(self.workspace)
        self.packet = entry.EntryPacket(self.impl._input_layout)
        self.support = entry.EntrySupport(module, self.c)
        self.motion = entry.EntryMotion(module)
        self.compile_ms = 1.e3*(perf_counter()-start)
        print('ENTRY_COMPILE', self.compiler, self.compile_ms,
              'UPLOAD_PARITY_MS', self.upload_test_ms, flush=True)

    def check_static(self):
        fingerprints = {}
        start = perf_counter()
        try:
            optimizer = entry.StaticRounds.build(self.c._solver)
            for name, packet in self.upload.probes(self.impl):
                fingerprints[name] = self.upload.check(self.impl, optimizer, packet)
            if fingerprints != self.parity:
                raise RuntimeError('different optimizer probes across startup calls')
        except Exception as exc:
            self.expanded = None
            return dict(result='FAIL', reason=f'{type(exc).__name__}: {exc}',
                        matched=fingerprints)
        finally:
            self.static_ms = 1.e3*(perf_counter()-start)
        self.expanded = optimizer
        return dict(result='PASS', reason='', matched=fingerprints)

    def reset(self, case):
        kernels = (self.landing, self.packet, self.support, self.motion)
        for k in kernels:
            k.hits = k.fallbacks = 0
        start = perf_counter()
        self.static_calls = 0
        if case['path'] in ('fused', 'static'):
            def active():
                return self.stage.active(self.audit.tick)

            def entering():
                return hasattr(self, 'preparation') and self.preparation.entering

            m = self.support.module
            # The original timers remain outside the new functions.
            bind(self.scope, m, 'stance_end_foothold', lambda fn: self.landing.wrap(fn, active))
            bind(self.scope, m.ContactGatedGait, '_pair_carrying', self.support.pair(entering))
            bind(self.scope, m.ContactGatedGait, 'update', self.support.update(active))
            bind(self.scope, self.c._solver, '_prepare', self.packet.prepare(self.c._solver, active))
            bind(self.scope, self.c, '_stance_damping_reference', self.motion.stance(self.c, active))
            if case['path'] == 'static':
                if self.expanded is None:
                    raise RuntimeError('a rejected static optimizer cannot be timed')

                def select(original):
                    def optimize(packet, mean, key):
                        if active() and isinstance(packet, np.ndarray):
                            self.static_calls += 1
                            return self.expanded(packet, mean, key)
                        return original(packet, mean, key)
                    return optimize
                bind(self.scope, self.impl, '_optimize', select)
        setup = 1.e3*(perf_counter()-start)
        super().reset(dict(case, path='project'))
        if case['path'] in ('fused', 'static'):
            start = perf_counter()
            for template in self.preview.kernels.values():
                bind(self.scope, template, 'apply', self.motion.predict(template, active))
            setup += 1.e3*(perf_counter()-start)
        self.precompute_ms += setup

    def extra(self, case, source):
        data = super().extra(case, source)
        counts = np.array([(k.hits, k.fallbacks)
                           for k in (self.landing, self.packet, self.support, self.motion)])
        if case['path'] in ('fused', 'static'):
            if counts[1].sum() != len(data['handover_received']):
                raise RuntimeError('expected one measured solver input per accepted transfer')
            if case['path'] == 'static' and self.static_calls != len(data['handover_received']):
                raise RuntimeError('cannot attribute a fallback solution to static MPPI')
        elif counts.any():
            raise RuntimeError('changed a baseline path')
        data.update(entry_counts=counts, entry_fields=('landing', 'packet', 'support', 'motion'),
                    entry_compile_ms=self.compile_ms, entry_numba=self.compiler,
                    entry_upload_test_ms=self.upload_test_ms, entry_static_ms=self.static_ms,
                    entry_parity=json.dumps(self.parity, sort_keys=True), entry_static_calls=self.static_calls)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    profile, jobs = paired(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        readers = activate(scope, profile)
        from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver
        # Audit captures dispatch_control when the bench constructs the solver.
        # Install the optional compact argument below that audit, never above.
        bind(scope, JaxMppiSolver, 'dispatch_control', entry.dispatch)
        bench = FusedBench(readers)
        digest = sha256(raw).hexdigest()
        names = [c['name'] for c in plan if c['path'] == 'static']
        if names:
            record = bench.check_static()
            record.update(study_plan_sha256=digest, mode='static', warmup_ms=bench.static_ms,
                          scheduled=names, skipped=names if bench.expanded is None else [],
                          baseline=bench.parity)
            with (args.out/'entry-static-warmup.json').open('x') as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2)
            print('ENTRY_STATIC_WARMUP', json.dumps(record), flush=True)
        for trial, (c, tags) in zip(plan, jobs, strict=True):
            if trial['path'] == 'static' and bench.expanded is None:
                print('ENTRY_STATIC_REJECTED', c['name'], flush=True)
                continue
            bench.run(dict(c, path=trial['path']), args.out/(c['name']+'.npz'),
                      tags, digest)


if __name__ == '__main__':
    main()
