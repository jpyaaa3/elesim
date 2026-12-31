"""Replay original forward T writes, then audit new physical results in isolation."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_transitions import schedule, write_table
from .go2_lateral_support import FEET, physical
from .go2_longitudinal_error import sample
from .go2_repair_audit import match, trial
from .go2_transition_failure import state_trace
from ..experiments.go2_lateral_validation import save_once
from ..experiments.go2_repair_finish import RepairFinish
from ..experiments.go2_transition_finish import TransitionFinish
from ..experiments.go2_transition_trials import registered, variant, verify_design


def design(root):
    verify_design(root)
    base, dev, reserve = registered(root)
    out = root/'transition'
    for file, cases in ((out/'checks/reserved.json', reserve), (out/'plans/transitionDev.json', dev)):
        if json.loads(file.read_text()) != cases:
            raise ValueError('Post-freeze design changed')
    for c in base+reserve:
        schedule(c, c if c['name'].startswith('N-') else None)
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    return base, dev, reserve, ref


def branch(c):
    extra = c if c['name'].startswith('N-') else None
    order = schedule(c, extra)[0]['reverse']
    return ('new' if extra else 'old')+'-'+c['key']+'-r'+order


def replay(file, c, ref):
    """Compare two independent controllers until their first nonidentical decision."""
    if any(k in c for k in ('domain','delay','gyro_sigma','correction','arm_settle')):
        raise ValueError('Raw replay requires undelayed, unperturbed samples')
    n = c['n']
    with np.load(file, allow_pickle=False) as z:
        if json.loads(str(z['case'])) != dict(c, boot=True):
            raise ValueError('Wrong parent case')
        rows, w, tr, stages = (z[k] for k in ('rows','write','trace','stages'))
        stand, offset = z['stand'], int(z['release_offset'])
    out = dict(name=c['name'], branch=branch(c), intervention='ambiguous',
               after_release=None, max_error=0., sha256=fingerprint(file))
    if len(w) != n+c.get('tail',220) or len(rows) != len(w)+1:
        return out
    b = RepairFinish(ref, stand, c['event_stop'])
    a = TransitionFinish(ref, stand, variant(c)['event_stop'])
    observations = state_trace(rows[n:])
    for controller in (b, a):
        if rows[n-1,58]:
            controller.swing_speed = c['turn_swing_speed']
        controller.prepare_release(sample(observations[0]))
    for t in range(len(w)-n):
        s = sample(observations[t])
        for controller in (b, a):
            if controller.departing is not None:
                controller.observe_release(t, s)
        if b.ramp_factor(t) != a.ramp_factor(t):
            return out
        if t < 24:
            continue
        k = n+t
        goal = b.command(s, tr[k,15:27])
        new_goal = a.command(s, tr[k,15:27])
        if (bool(w[k,1]) != (goal is not None) or b.release_offset != offset
                or (goal is not None and b.phase != stages[k]) or b.fault):
            return out
        if goal is not None:
            err = float(abs(goal-w[k,7:]).max())
            if not np.isfinite(err):
                return out
            out['max_error'] = max(out['max_error'], err)
            if err > 1.e-10:
                return out
        if a.changed_order or a.changed_shape:
            out.update(intervention='order' if a.changed_order else 'shape', after_release=t)
            if a.changed_order:
                legs = [b.leg, a.leg]
                out.update(before_leg=FEET[b.leg], after_leg=FEET[a.leg])
                for age, obs in [('previous',sample(observations[t-1])), ('current',s)]:
                    for leg, role in zip(legs,('fore','hind')):
                        travel = b.targets[leg,:2]-obs.feet[0,leg,:2]
                        out[f'{role}_{age}_support_mm'] = 1000.*b._support(obs,leg)
                        out[f'{role}_{age}_travel_mm'] = 1000.*np.linalg.norm(travel)
            return out
        if (a.phase != b.phase or not np.array_equal(goal, new_goal)
                or a.fault != b.fault or a.hold != b.hold or a.done != b.done):
            return out
    out.update(intervention='none')
    return out


def selected(rows):
    """Re-run all changes, any ambiguous cases, and a no-op per stratum."""
    controls = set()
    names = set()
    for row in sorted(rows, key=lambda d: d['name']):
        if row['intervention'] != 'none':
            names.add(row['name'])
        elif row['branch'] not in controls:
            names.add(row['name'])
            controls.add(row['branch'])
    return names


def plans(out, dev):
    by_name = {c['name']: c for c in dev}
    scheduled = {}
    for file in sorted((out/'plans').glob('transitionDev[0-9]*.json')):
        for c in json.loads(file.read_text()):
            name = c['name']
            if c != by_name.get(name) or name in scheduled:
                raise ValueError('Duplicate or unregistered case in '+file.name)
            scheduled[name] = fingerprint(file)
    return scheduled


def screen(root, partial=False, batch=None):
    base, dev, _, ref = design(root)
    out = root/'transition'
    with (root/'audit/trials.csv').open(newline='') as f:
        audit = {r['name']:r for r in csv.DictReader(f)}
    records = []
    for c in base:
        name = c['name']
        file = root/'results'/(name+'.npz')
        if partial and (name not in audit or not file.exists()):
            continue
        r = replay(file, c, ref)
        if r['sha256'] != audit[name]['sha256']:
            raise ValueError('Source audit mismatch '+name)
        records.append(r)
    required = selected(records)
    queued = plans(out, dev)
    for r in records:
        r['requires_physics'] = r['name'] in required or r['name'] in queued
    write_table(out/'checks/replay.csv', records)
    print('Replayed',len(records),Counter(r['intervention'] for r in records),
          'required',len(required|queued.keys()),'already queued',len(queued))
    if batch is not None:
        if batch < 1:
            raise ValueError('Use a positive batch number')
        todo = [c for c in dev if c['name'] in required-queued.keys()
                and not (out/'results'/(c['name']+'.npz')).exists()]
        if todo:
            file = out/'plans'/f'transitionDev{batch}.json'
            save_once(file, todo)
            print(file, len(todo), fingerprint(file))
    return records


def score(file, c, ref, sha, original=None):
    lane = 'newT' if c['name'].startswith('N-') else 'oldT'
    freeze = original or dict(id='', boot=[lane])
    d = trial(file, c, lane, sha, freeze, ref, {c['condition']:c})[0]
    with np.load(file) as z:
        r, stages = z['rows'][c['n']:], z['stages'][c['n']:]
    if len(r):
        failures, metrics = physical(r,ref)
        ready = np.flatnonzero(r[1:,9])+1
        d['order'] = ' '.join(stage[6:] for i, stage in enumerate(stages)
                              if stage.startswith('place_') and stage != stages[i-1])
        if len(ready):
            first = int(ready[0])
            d.update(first_stand=first, omega_after=max(metrics['omega_rad_s'][first:]),
                     speed_after_mm_s=max(metrics['speed_mm_s'][first:]))
        if d['first_violation'] is not None and d['first_violation'] >= c['n']:
            t = d['first_violation']-c['n']
            d.update(first_after=t, breaches=' '.join(k for k,v in failures.items() if v[t]),
                     first_omega=metrics['omega_rad_s'][t],
                     first_speed_mm_s=metrics['speed_mm_s'][t],
                     first_worst_foot=metrics['worst_foot'][t],
                     first_xy_mm=metrics['max_xy_mm'][t])
    return d


def verify_pair(left, right, n, probe):
    """Require identical starts, unchanged walking, and identical writes until intervention."""
    if not match(left, right):
        raise ValueError('Different preparation, arm or schedule '+left.stem)
    noop = probe['intervention'] == 'none'
    t = n+(probe['after_release'] or 24)
    with np.load(left) as a, np.load(right) as b:
        # A changed choice at t uses the same incoming observation. Its write
        # and the following state are free to differ from this point onwards.
        if noop:
            t = len(a['write'])
            if t != len(b['write']):
                raise ValueError('Truncated no-op control')
        for field in ('boot','prep','boundary','stand','history0','mu','arm0','arm_dq0',
                      'links','arm_joint_names','arm_log','release_offset','servo_gain',
                      'stride_trace','response_log'):
            if not np.array_equal(a[field],b[field]):
                raise ValueError(f'Unmatched preparation or earlier output {field} {left.stem}')
        for field, end in [('rows',t+1),('knee_z',t+1),('trace',t),('source',t),
                           ('write',t),('stages',t),('pos',t//4+1),('quat',t//4+1)]:
            x, y = a[field], b[field]
            if min(len(x),len(y)) < end or not np.array_equal(x[:end], y[:end]):
                raise ValueError(f'Different prefix {field} before {t} for {left.stem}')
        first = np.flatnonzero((a['write'][:min(len(a['write']),len(b['write']))] !=
                                b['write'][:min(len(a['write']),len(b['write']))]).any(axis=1))
        if probe['intervention'] in ('shape','order') and not len(first):
            raise ValueError('Treatment not applied '+left.stem)
        return dict(prefix_ticks=t,first_write=int(first[0])-n if len(first) else None)


def history_check(d, audit):
    for field in ('sha256','first_cause','first_violation','task_pass'):
        value = '' if d[field] is None else str(d[field])
        if value != audit[field]:
            raise ValueError('Changed historical '+field+' '+d['name'])


def gate(rows, expected=104):
    done = [r for r in rows if r['evidence'] != 'pending']
    gains = sum(r['gained'] for r in done)
    losses = sum(r['lost'] for r in done)
    return dict(verified=len(done), expected=expected,
                physical=sum(r['evidence']=='physical' for r in done),
                unchanged_replay=sum(r['evidence']=='unchanged_replay' for r in done),
                before=sum(r['before'] for r in done), after=sum(r['after'] for r in done),
                gains=gains, losses=losses, eligible=bool(len(done)==expected
                        and len({r['name'] for r in done}) == expected and not losses and gains))


def evaluate(root, partial=False, validation=False):
    """Do not impute a control until its same-branch no-op has actually reproduced."""
    base, dev, reserve, ref = design(root)
    out = root/'transition'
    folder = out/'results'
    records = {}
    if validation:
        plan = out/'plans/transitionCheck.json'
        if not plan.exists() or json.loads(plan.read_text()) != reserve:
            raise ValueError('No released validation plan')
        if not evaluate(root)['eligible']:
            raise ValueError('Development gate no longer holds')
        pairs = []
        for i in range(0,len(reserve),2):
            c, new = sorted(reserve[i:i+2], key=lambda c:'transition_finish' in c['event_stop'])
            pairs.append((c,new,folder/(c['name']+'.npz'),fingerprint(plan),None,fingerprint(plan)))
    else:
        freeze, queue = verify_registry(root)
        with (root/'audit/trials.csv').open(newline='') as f:
            audit = {d['name']:d for d in csv.DictReader(f)}
        records = {d['name']:d for d in screen(root, partial)}
        queued = plans(out, dev)
        full = fingerprint(out/'plans/transitionDev.json')
        pairs = []
        for c, new in zip(base,dev):
            name = c['name']
            if name not in records:
                continue
            original, lane, sha = queue[name]
            if original != c or lane not in ('oldT','newT'):
                raise ValueError('Different original T plan')
            file = root/'results'/(name+'.npz')
            pairs.append((c,new,file,sha,freeze,queued.get(name,full)))

    observations, results, reproduced = [], [], set()
    for c, new, left, src, freeze, sha in pairs:
        name = c['name']
        right = folder/(new['name']+'.npz')
        if validation and not left.exists() and partial:
            continue
        prior = score(left,c,ref,src,freeze)
        if not validation:
            history_check(prior,audit[name])
        probe = replay(left,c,ref) if validation else records[name]
        row = dict(name=name, after_name=new['name'], branch=probe['branch'],
                   intervention=probe['intervention'], after_release=probe['after_release'],
                   before=bool(prior['task_pass']), before_tick=prior['first_violation'],
                   before_first=prior['first_cause'], evidence='pending')
        if not validation:
            row['historical_D0'] = audit[name]['prior_pass']
        observations.append(dict(prior,side='before'))
        if right.exists():
            after = score(right,new,ref,sha)
            row.update(verify_pair(left,right,c['n'],probe),evidence='physical',
                       after=bool(after['task_pass']), after_tick=after['first_violation'],
                       after_first=after['first_cause'])
            observations.append(dict(after,side='after'))
            if probe['intervention']=='none':
                reproduced.add(probe['branch'])
                if row['before'] != row['after']:
                    raise ValueError('Mismatched physical no-op')
        results.append(row)
    for row in results:
        if (not validation and row['evidence']=='pending' and row['branch'] in reproduced
                and not records[row['name']]['requires_physics']):
            if row['intervention'] != 'none':
                raise ValueError('No replay permitted after a decision changes')
            row.update(evidence='unchanged_replay',after=row['before'],
                       after_tick=row['before_tick'],after_first=row['before_first'])
        if row['evidence'] != 'pending':
            row.update(gained=not row['before'] and row['after'],
                       lost=row['before'] and not row['after'])
    label = 'validation' if validation else 'development'
    status = gate(results,8 if validation else 104)
    if validation:
        # This set measures generalization. It does not choose another variant.
        status.pop('eligible')
    for key, values in (('physical',observations),('pairs',results),('status',[status])):
        write_table(out/'checks'/(label+'-'+key+'.csv'),values)
    print(label,status)
    if not partial and status['verified'] != status['expected']:
        raise ValueError('Incomplete paired T results')
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--batch', type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--screen', action='store_true')
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--validation', action='store_true')
    a = parser.parse_args()
    if a.screen:
        screen(a.root, a.partial, a.batch)
    elif a.batch:
        parser.error('--batch requires --screen')
    else:
        evaluate(a.root, a.partial, a.validation)
