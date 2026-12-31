"""Check option lifetime on delivered development observations, without inferring physics."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_repeat_prefix import simulate, difference, fingerprint
from .go2_robust_switch_pair import checked_path, read, registration, replay, require, sensors


def segments(raw, held):
    u = raw['robust_feedback'][:, :3]
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(u, axis=0), axis=1))+1, len(u)]
    choices = held['rl_options']
    ids = held['rl_index']
    out = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        first = start + start % 2
        block = ids[first//2:(end+1)//2]
        active = block[block >= 0]
        require(np.all(choices[active, 0] >= start), 'old decision reused after command change')
        selected = np.unique(block[:, 2][block[:, 2] >= 0])
        v = choices[selected]
        require(len(v) <= 2 and np.array_equal(v[:, -1], np.arange(len(v))),
                'translation reselected before next command')
        carry = 0.
        if start % 2:
            policy = held['robust_policy_raw']
            np.testing.assert_array_equal(policy[start], policy[start-1])
            carry = float(np.max(abs(policy[start])))
        if not u[start].any():
            continue
        diff = held['robust_targets'][start:end,38:] - raw['robust_targets'][start:end,38:]
        changed = np.flatnonzero(np.max(abs(diff), axis=1)>1.e-9)
        out.append(dict(start=int(start), length=int(end-start), command=u[start].tolist(),
                        eligible=bool(u[start,2] and np.count_nonzero(u[start,:2])==1),
                        odd_hold_rad=carry, choices=(v[:,0]-start).astype(int).tolist(),
                        first_delta=int(changed[0]) if len(changed) else None))
    return out


def audit(folder, refit=False):
    report = read(folder/'checks/switch.json')
    plan = read(checked_path(folder,'plans/cr02.json',report['plan']))
    require(plan==registration(folder)[1], 'different controls')
    scores = {r['condition']:r['scores'] for r in report['rows']}
    pins = {p:h for h,p in (line.split() for line in (folder/'checks/inputs.sha256').read_text().splitlines())}
    stand = 'src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,stand,pins[stand])) as f:
        feet = f['feet']
    rows = []
    for c in plan:
        label = c['name'].split('--')[-1]
        if label == 'off':
            continue
        sha = scores[c['parent']][label]['sha256']
        source = checked_path(folder,'results/'+c['name']+'.npz',sha)
        actor = checked_path(folder,'plans/'+Path(c['robust']['path']).name,c['robust']['sha256'])
        with np.load(source) as z:
            raw = dict(z)
        sensors(raw,c)
        replay(raw,c,actor,feet)
        held = simulate(raw,c,feet,actor)
        row = dict(name=c['name'], sha=sha, segments=segments(raw,held),
                   passed_before=scores[c['parent']][label]['passed'],
                   duration_first=difference(raw,held))
        if refit:
            job = folder.parent/('ur01' if label=='dr' else 'ur02')
            require(fingerprint(job/'plans/initial.npz')==fingerprint(actor), 'different initial policy')
            reg = read(job/'checks/training.json')
            path = checked_path(job, 'results/'+reg['role']+'-v3.npz', reg['stats']['actor'])
            fitted = simulate(raw,c,feet,path)
            updated = segments(raw,fitted)
            require([x['choices'] for x in updated]==[x['choices'] for x in row['segments']],
                    'decision clock changed on fixed observations')
            row.update(actor=reg['stats']['actor'], refit_first=difference(held,fitted),
                       combined_first=difference(raw,fitted), fitted=updated)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    folder = args.folder
    rows = audit(folder,args.refit)
    name = "repeat-switch-refit" if args.refit else "repeat-switch"
    (folder/'checks'/(name+'.json')).write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    all_segments = [x for r in rows for x in r['segments']]
    print(len(rows),len(all_segments),sum(x['eligible'] for x in all_segments),
          sum(len(x['choices'])==2 for x in all_segments),
          sum(x['first_delta'] is not None for x in all_segments),
          max(x['odd_hold_rad'] for x in all_segments))
