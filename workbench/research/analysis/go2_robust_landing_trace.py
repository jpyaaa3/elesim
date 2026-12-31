"""Measure selection, support and first swing clocks in the saved ba01/02 runs.

Read only the original development trajectories. The state at k+1 follows
the zero-weight placement at k and precedes the first nonzero swing write.
Nothing here infers what the robot would do after a different command.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import require
from .go2_robust_motor import validate_output
from .go2_robust_option_trace import trajectory


LEGS = ('FL', 'FR', 'RL', 'RR')


def transfer_opportunities(z, release):
    """Count observable support changes and available recorded feedback bases.

    No call to a policy. Statistics describe the original v2 trajectory only.
    """
    stamps = z['rl_sensors'][:release, 1]
    idx = z['rl_index']
    require(np.all(np.diff(stamps) >= 0), 'non-monotone contact clock')
    fresh = np.flatnonzero(np.r_[True, np.diff(stamps) > 0])
    p = np.maximum(0., z['robust_feedback'][fresh, 12:16])
    stable = []
    for a, b in ((0, 3), (1, 2)):
        active = ((p[:, [a, b]] > 5.).all(1) &
                  (p[:, a]+p[:, b] >= .65*p.sum(1)))
        stable.extend((int(k), a) for k in fresh[1:][active[1:] & active[:-1]])
    transitions = []
    previous = None
    for k, leg in sorted(stable):
        if previous is not None and previous != leg:
            transitions.append(k)
        previous = leg
    result = []
    for i, start in enumerate(transitions):
        end = transitions[i+1] if i+1 < len(transitions) else release
        ticks = np.arange(start+start%2, end, 2)
        row = dict(confirmed=start)
        for ch, name in ((1, 'steer'), (2, 'translate')):
            basis = ticks[idx[ticks//2, ch] >= 0]
            row[name] = int(basis[0]) if basis.size else None
        result.append(row)
    return result


def placements(z, c):
    validate_output(z, c)
    phase, r = z['robust_phase'], z['rows']
    options, index = z['rl_options'], z['rl_index']
    ticks, entry = len(phase), int(z['entry'])
    require(ticks == c['n']+220 and c['n']+24 <= entry < ticks and
            np.array_equal(phase[entry:], z['stages'][entry:ticks]), 'incomplete landing')
    require(c['key'] in ('AQ', 'DE', 'SE', 'SQ') and not c.get('lateral_support')
            and c.get('reverse_turn') and c['lateral_limit'] < .35,
            'expected LoadedFinish or its reverse RepairFinish subclass')
    positions = np.flatnonzero((phase != np.roll(phase, 1)) & np.char.startswith(phase, 'place_'))
    require(len(positions) == 4 and {phase[i][6:] for i in positions} == set(LEGS),
            'expected four separate placements')
    loads = z['robust_feedback'][:, 12:16]
    choice = {}
    for ch, key in ((4, 'place'), (5, 'settle')):
        ids = np.flatnonzero(options[:, 1] == ch)
        require(len(ids) == 1 and np.all(np.isin(index[:, ch], [-1, ids[0]])),
                'expected one v2 choice')
        at = int(options[ids[0], 0])
        choice[key] = dict(tick=at, phase=str(phase[at]), enabled=bool(options[ids[0], 2]))
    moves = []
    for tick in positions:
        k = int(tick)
        toe = LEGS.index(phase[k][6:])
        supports = [i for i in range(4) if i != toe]
        require(phase[k+1] == phase[k] and np.all(z['write'][k:k+2, 1] == 1)
                and loads[k, supports].min() > 5., 'placement clock')
        active = np.flatnonzero((phase[::2] == phase[k]) & (index[:, 4] >= 0))*2
        weak = [LEGS[i] for i in supports if r[k+1, 10+i] <= 5.]
        moves.append(dict(toe=LEGS[toe], selected=k, first_swing=k+1,
                          source_tick=int(z['rl_sensors'][k, 1]),
                          delivered_n=loads[k-1:k+2].tolist(), measured_n=r[k:k+2, 10:14].tolist(),
                          weak_before_swing=weak, eligible_even_ticks=active.tolist(),
                          roll_deg=r[k:k+2, 4].tolist()))
    return dict(condition=c['condition'], release=c['n'], choice=choice, moves=moves,
                transfers=transfer_opportunities(z, c['n']))


def report(root):
    runs = {}
    for job, dr, nominal in (('ba01', 'qb01', 'qb12'), ('ba02', 'qb03', 'qb14')):
        for case in range(6):
            for branch in ('off', dr, nominal):
                name = f'{job}-{case}-{branch}'
                z, c, sha = trajectory(root, name)
                require(c['robust']['mode'] == 'binary' and c.get('ablate') == (
                    'off' if branch == 'off' else None), 'wrong branch')
                runs[name] = dict(sha256=sha, **placements(z, c))
    enabled = [v for name, v in runs.items() if not name.endswith('-off')]
    moves = [m for v in enabled for m in v['moves']]
    handoffs = [m for v in enabled for m in v['moves'][1:]]
    weak = [m for m in handoffs if m['weak_before_swing']]
    transfers = [v['transfers'] for v in enabled]
    opportunity = {}
    for ch in ('steer', 'translate'):
        ticks = [[t[ch] for t in events if t[ch] is not None] for events in transfers]
        first = [group[0] for group in ticks if group]
        windows = {label: sum(any(start <= t < start+48 for t in group)
                           for group, v in zip(ticks, enabled, strict=True)
                           for start in [v['release']-48 if offset is None else offset])
                   for label, offset in (('early', 0), ('mid', 112), ('late', None))}
        opportunity[ch] = dict(total=sum(map(len, ticks)), first_range=[min(first), max(first)],
                               records_with_basis=windows)
    legs = []
    for i in range(4):
        counts = [sum(t >= leg['first_swing'] for t in leg['eligible_even_ticks'])
                  for v in enabled for leg in [v['moves'][i]]]
        legs.append(dict(ordinal=i+1, available_records=sum(x > 0 for x in counts),
                         eligible_ticks=sum(counts), missing=counts.count(0)))
    summary = dict(enabled_records=len(enabled), total_moves=len(moves),
                   odd_tick_starts=sum(m['selected'] % 2 for m in moves),
                   placement_off_at_transfer=sum(v['choice']['place']['phase'] == 'transfer'
                       and not v['choice']['place']['enabled'] for v in enabled),
                   settling_damper_off=sum(not v['choice']['settle']['enabled'] for v in enabled),
                   handoffs=len(handoffs), weak_before_swing=len(weak), actual_swings=legs,
                   transfers=sum(map(len, transfers)), available=opportunity,
                   affected_conditions=sorted({v['condition'] for v in enabled
                       if any(m['weak_before_swing'] for m in v['moves'][1:])}))
    return dict(summary=summary, leg_order=LEGS, runs=runs)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2, allow_nan=False))
