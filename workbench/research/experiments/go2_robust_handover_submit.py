"""GH21 host clocks on GH19's measured returns. Never synchronize the GPU here."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_robust_handover_gains import GainBench, activate, bind, jobs
else:
    from go2_robust_handover_gains import GainBench, activate, bind, jobs


FIELDS = ('tick', 'optimizer_wrapper_ms', 'copy_request_ms', 'feedback_array_ms')


class Feedback:
    """Only the three native feedback operations in the pinned dispatch path."""

    def __init__(self, raw, row, tick):
        self.raw, self.row, self.tick = raw, row, tick

    def __getattr__(self, key):
        if key == 'block_until_ready':
            return getattr(self.raw, key)
        raise AttributeError(key)

    def copy_to_host_async(self):
        if len(self.row) != 2 or self.tick() != self.row[0]:
            raise RuntimeError('unexpected copy clock')
        t = perf_counter()
        result = self.raw.copy_to_host_async()
        self.row.append(1000.*(perf_counter()-t))
        return result

    def __array__(self, dtype=None, copy=None):
        if dtype is not None or copy is not None or len(self.row) != 3 or self.tick() != self.row[0]:
            raise RuntimeError('unexpected feedback conversion')
        t = perf_counter()
        result = np.asarray(self.raw)
        self.row.append(1000.*(perf_counter()-t))
        return result


def observe(stage, rows):
    def wrap(optimize):
        def measured(*args, **kwargs):
            k = stage.tick()
            if not stage.active(k):
                return optimize(*args, **kwargs)
            if rows and rows[-1][0] >= k:
                raise RuntimeError('duplicate measured solve')
            t = perf_counter()
            solution, key, raw = optimize(*args, **kwargs)
            row = [k, 1000.*(perf_counter()-t)]
            if not callable(getattr(raw, 'copy_to_host_async', None)):
                raise RuntimeError('missing asynchronous feedback')
            rows.append(row)
            return solution, key, Feedback(raw, row, stage.tick)
        return measured
    return wrap


class SubmitBench(GainBench):
    def __init__(self, readers):
        super().__init__(readers)
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(case)
        t = perf_counter()
        self.calls = []
        # Keep the existing inner overlay optimizer clock for independent checking.
        bind(self.scope, self.impl, '_optimize', observe(self.stage, self.calls))
        self.precompute_ms += 1000.*(perf_counter()-t)

    def extra(self, case, source):
        data = super().extra(case, source)
        calls = np.asarray(self.calls, dtype=float)
        if calls.shape != (2, len(FIELDS)) or not np.array_equal(calls[:, 0], data['handover_received']):
            raise RuntimeError('expected two measured returns')
        data.update(submit_fields=FIELDS, submit_trace=calls)
        return data


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    profile, cases = jobs(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        bench = SubmitBench(activate(scope, profile))
        for case, tags in cases:
            bench.run(case, args.out/(case['name']+'.npz'), tags, sha256(raw).hexdigest())
