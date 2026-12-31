"""A reverse turn whose outgoing outside stance cannot reach the next landing.

In this case a newly planted inside pair can satisfy the contact confirmation
while thrust is still rising. Finish the normal 60 ms load ramp before asking
it to carry a fresh turn. Use the existing 28-tick total admission window.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_repair_transfer_reach import ReachBench, PROFILES, STRESS, plans, bind, supported
else:
    from go2_repair_transfer_reach import ReachBench, PROFILES, STRESS, plans, bind, supported


def rising_inside(check, history, cmd):
    if cmd.vx >= 0:
        return None
    pair = supported(history)
    outside = 0 if cmd.yaw_rate < 0 else 1
    if pair is None or pair[0] == outside:
        return None
    transfer = check.gait.transfer
    if np.min(transfer.age[pair])*check.controller._dt >= .06-1.e-9:
        return None
    # MovingTransfer.exit already incremented wait for this very tick.
    # Do not carry geometry warnings across cancelled or earlier commands.
    start = check.tick()-transfer.wait+1
    for tick, old, reason in reversed(check.decisions):
        if tick < start:
            break
        if old[0] == outside and reason == 'geometry':
            return pair
    return None


def gate(check):
    def wrap(original):
        def take(history, sample, torque, cmd):
            waiting = rising_inside(check, history, cmd)
            if waiting is not None:
                check.gait.transfer.deferred += 1
                check.decisions.append((check.tick(), waiting, 'loading'))
                return False
            return original(history, sample, torque, cmd)
        return take
    return wrap


class BearingBench(ReachBench):
    def __init__(self):
        super().__init__()
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(dict(case, path='reserve'))
        bind(self.scope, self.c, 'take_running_gait', gate(self.check))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES)
    parser.add_argument('--keys', nargs='+', choices=['WQ', 'SE'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--film', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--novel', type=Path)
    mode.add_argument('--stress', nargs='+', choices=STRESS)
    parser.set_defaults(paths=['bearing'], brake='transfer', forward_power=4.5, backward_power=None)
    args = parser.parse_args()
    scheduled = list(plans(args))
    args.out.mkdir(parents=True, exist_ok=True)
    bench = BearingBench()
    for case in scheduled:
        dest = args.out/(case['name']+'.npz')
        if dest.exists():
            with np.load(dest, allow_pickle=False) as previous:
                if (json.loads(str(previous['pins'])) != bench.pins
                        or json.loads(str(previous['case'])) != case):
                    raise ValueError(f'Incompatible output: {dest}')
            continue
        bench.run(case, dest)


if __name__ == '__main__':
    main()
