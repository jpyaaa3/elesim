"""Offline generalization of matched return signs, never a physical acceptance test."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_compare import matched_pair
from ..experiments import go2_robust_context as context


def examples(folder, report):
    def verify(path):
        key = str(path.relative_to(folder.parent))
        require(fingerprint(path) == report['files'][key], 'training artifact changed')
        return path

    plan = read(verify(folder/'plans'/(folder.name+'.json')))
    cases = {c['name']: c for c in plan}
    batch = []
    for trial in report['trials']:
        stem = trial['case']
        with np.load(verify(folder/'results'/(stem+'.credit.npz')), allow_pickle=False) as data:
            batch.append((cases[stem], dict(data)))
    rows, reasons = context.matched(batch)
    require(reasons == [t['discard_reason'] for t in report['trials']], 'pair accounting')
    require(2*sum(map(len, rows)) == report['stats']['valid'], 'incomplete fitted pairs')
    stats = report['stats']
    actor = folder/'results'/f"{report['role']}-v{stats['updates']}.npz"
    w, _, _ = context.load(verify(actor), stats['actor'])
    return rows, w


def evaluate(rows, weights):
    """Report regret of each policy against matched choices in the logged state.

    The rollouts after that decision follow the data-collecting policy. Never
    interpret this as the trajectory of a different policy or as a new seed.
    """
    out = []
    for index, group in enumerate(rows):
        family, decision = divmod(index, len(context.DECISIONS))
        samples = [(x, gap) for x, gap, _ in group if gap != 0.]
        if not samples:
            continue
        x = np.stack([s[0] for s in samples])
        gap = np.array([s[1] for s in samples])
        entry = dict(family=context.FAMILIES[family], action=context.DECISIONS[decision],
                     n=len(samples), positive=int((gap > 0).sum()), models={})
        for label, w in weights.items():
            on = (x @ w[index]) > 0.
            correct = on == (gap > 0.)
            entry['models'][label] = dict(enabled=int(on.sum()), correct=int(correct.sum()),
                gain=float(gap[on].sum()), regret=float(abs(gap[~correct]).sum()))
        out.append(entry)
    return out


def report(dr, nominal):
    reports = [read(f/'checks/training.json') for f in (dr, nominal)]
    seed = matched_pair(*reports)
    data = [examples(f, r) for f, r in zip((dr, nominal), reports)]
    weights = dict(off=np.zeros(context.SHAPE), dr=data[0][1], nominal=data[1][1])
    result = dict(seed=seed, sources={})
    for label, (rows, _) in zip(('dr','nominal'), data):
        entries = evaluate(rows, weights)
        result['sources'][label] = entries
        for family in context.FAMILIES:
            group = [e for e in entries if e['family']==family]
            print(label, family, sum(e['n'] for e in group),
                  [(m,sum(e['models'][m]['correct'] for e in group),
                    round(sum(e['models'][m]['gain'] for e in group),2)) for m in weights])
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dr', type=Path)
    parser.add_argument('nominal', type=Path)
    args = parser.parse_args()
    result = report(args.dr, args.nominal)
    (args.dr/'checks/choice_transfer.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
