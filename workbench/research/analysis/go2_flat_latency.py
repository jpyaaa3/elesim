"""Summarize and validate the two closed-loop latency traces."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path, *, lateral_gait=False):
    groups = defaultdict(lambda: defaultdict(list))
    learned = 'gait' if lateral_gait else 'cts'
    cases = range(2 if lateral_gait else 13)
    expected = {(method, pose, case): 0 for method in (learned, 'mpc')
                for pose in ('home', 'capture') for case in cases}
    commands = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            method, pose = row['method'], row['posture']
            case, tick = int(row['case']), int(row['tick'])
            key = method, pose, case
            assert tick == expected[key]
            expected[key] += 1
            pair = pose, case, tick
            cmd = tuple(float(row[name]) for name in ('vx', 'vy', 'wz'))
            assert commands.setdefault(pair, cmd) == cmd
            ctrl, phys = (int(row[name])*1e-6 for name in ('control_ns', 'physics_ns'))
            assert ctrl > 0 and phys > 0
            phase = 'commanded' if any(cmd) else 'zero'
            labels = ['all', phase, pose+'_'+phase]
            if lateral_gait:
                speed = (.05,-.05)[case] if 100<=tick<400 else 0.
                assert cmd == (0.,speed,0.)
                if any(cmd):
                    labels.append(f'{pose}_lateral_{speed:+.2f}')
                elif 400<=tick<550:
                    labels.append('braking')
            elif any(cmd):
                labels.append('forward_0.5' if case == 4 else
                              'pivot' if case in (9, 10) else
                              'transition' if case == 12 else 'crawl')
            for label in labels:
                groups[label][method].append((ctrl, phys))
    assert set(expected.values()) == {650}
    result = {}
    for label, methods in groups.items():
        stats = {}
        for method, values in methods.items():
            a = np.array(values)
            control = a[:, 0]
            stats[method] = dict(n=len(a), mean_ms=control.mean(),
                                 p50_ms=np.median(control), p95_ms=np.percentile(control, 95),
                                 p99_ms=np.percentile(control, 99),
                                 control_over_20ms=int((control > 20).sum()),
                                 physics_mean_ms=a[:, 1].mean(),
                                 loop_mean_ms=a.sum(axis=1).mean())
        for metric in ('mean_ms', 'loop_mean_ms'):
            stats[metric+'_speedup'] = stats['mpc'][metric]/stats[learned][metric]
        result[label] = stats
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ticks', type=Path)
    parser.add_argument('--lateral-gait',action='store_true',help='Two signed 50 mm/s cases per pose')
    args = parser.parse_args()
    print(json.dumps(summarize(args.ticks,lateral_gait=args.lateral_gait), indent=2))
