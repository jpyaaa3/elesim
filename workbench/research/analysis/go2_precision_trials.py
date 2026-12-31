"""Score registered W/S precision pairs, keeping prior passes separate from fresh draws."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from ..experiments.go2_precision_trials import (
    PARENT,SENTINELS,TRIALS,check_trace,corrected,digest,register,sources,
)
from .go2_compound_score import history,solver_audit
from .go2_home_precision import pair
from .go2_repair_home import inspect


METRICS = ('name','completed','fault','primary_pass','first_breach','first_breach_tick',
           'relative_to_stop_ms','speed_at_stop_m_s','target_m','stop_distance_m',
           'stop_error_m','distance_pass','slip_mm','cycle_net_deg','cycle_mean_deg',
           'hold_yaw_deg','path_m','stand_ok','stand_s','front_unloaded_ms',
           'front_bearing_before_lift','brake_knee_m','brake_nonfoot_points','walk_mirror_pass')


def outcome(before,after):
    if before:
        return 'retained' if after else 'lost'
    return 'gained' if after else 'both_failed'


def verify_run(path,c,plan_hash,freeze):
    check_trace(path,c,plan_hash,freeze)
    with np.load(path,allow_pickle=False) as z:
        rows,writes = z['rows'],z['write']
        history(z,c,rows,writes,z['ms'],str(z['fault']))
        if not all(solver_audit(z,c,writes)):
            raise ValueError('Invalid motor ownership '+path.name)
        if (z['r_target'].shape!=(len(writes),12) or not np.isfinite(z['r_target']).all()
                or z['r_knee'].shape!=(len(rows),) or z['r_points'].shape!=(len(rows),)):
            raise ValueError('Invalid trajectory data '+path.name)
        info = dict(sha256=digest(path),measured_mu=float(z['mu'].mean()),
                    roll_deg=float(abs(rows[:,4]).max()),pitch_deg=float(abs(rows[:,5]).max()))
    measurements = inspect(path)
    if measurements.get('primary_pass')!=bool(measurements['completed'] and measurements.get('brake_pass')):
        raise ValueError('Wrong primary criterion '+path.name)
    return {**info,**{key:measurements.get(key) for key in METRICS}}


def match(reference,candidate,c):
    """Check through the actual activation, including ineligible support ticks."""
    with np.load(reference,allow_pickle=False) as a,np.load(candidate,allow_pickle=False) as b:
        log = b['r_precision_log']
        if log.ndim!=2 or log.shape[1]!=30 or not np.isfinite(log).all():
            raise ValueError('Invalid intervention log')
        if c['key']=='W':
            start = c['n']+21
        else:
            if (not np.isin(log[:,1],[0.,2.]).all() or
                    np.any((log[:,1]==2.)!=np.any(log[:,18:]!=0.,axis=1))):
                raise ValueError('Unexpected reverse correction marker')
            active = np.flatnonzero(log[:,1])
            start = c['n']+int(active[0]) if len(active) else len(b['write'])
        for key in ('r_ref_body','r_ref_rpy','r_heading','r_base_table','stand','history0','arm0','mu'):
            if not np.array_equal(a[key],b[key]):
                raise ValueError('Changed initial input '+key)
        for key,limit in [('rows',start+1),('write',start),('r_target',start),('r_owned',start)]:
            if not np.array_equal(a[key][:limit],b[key][:limit]):
                raise ValueError('Changed before activation '+key)
        if len(b['write'])<=c['n']:
            # A safety stop before the release is still a measured failure.
            if log.size or not str(b['fault']) or str(b['fault'])!=str(a['fault']):
                raise ValueError('Unexpected pre-release abort')
            return dict(first_write_after_stop=None,intervention_count=0,unchanged_ticks=len(b['write']))
    checked = pair(reference,candidate)
    return dict(first_write_after_stop=checked['first_write_after_stop'],
                intervention_count=len(checked['intervention_ticks']),unchanged_ticks=start,
                peak_added_force_N=checked['peak_added_force_N'],
                peak_added_goal_rad=checked['peak_added_goal_rad'])


def prepare(root,requested,results):
    groups = register(root,'reg' in requested,verify=True)
    old,dev,manifest = sources(root)
    parent = {c['name']:c for c in old+dev}
    for group in requested:
        rows = groups[group]
        own_hash = digest(root/'precision/plans'/(TRIALS[group]+'.json'))
        if group=='test':
            controls = {c['name']:c for c in rows if not c.get('r_precision')}
            place = results
            baseline_hash,baseline_freeze = own_hash,''
        else:
            controls = parent
            place = root/'results'
            lane = 'newR' if group=='dev' else 'oldR'
            baseline_hash,baseline_freeze = manifest['files'][f'sealed/{lane}.json'],PARENT
        for item in rows:
            if not item.get('r_precision'):
                continue
            name = item['name'].removeprefix('precise-')
            c = controls[name]
            if item!=corrected(c):
                raise ValueError('Unpaired precision candidate '+name)
            yield (group,c,item,place/(name+'.npz'),results/(item['name']+'.npz'),
                   baseline_hash,baseline_freeze,own_hash)


def score(group,c,item,reference,candidate,baseline_hash,baseline_freeze,own_hash):
    before = verify_run(reference,c,baseline_hash,baseline_freeze)
    after = verify_run(candidate,item,own_hash,'')
    audit = match(reference,candidate,c)
    if before['walk_mirror_pass']!=after['walk_mirror_pass']:
        raise ValueError('Changed pre-release walking criterion')
    result = dict(cohort=group,key=c['key'],source_group=c['r_group'],mu_factor=c.get('mu',1.),
                  sentinel=c['name'] in SENTINELS,decision=outcome(before['primary_pass'],after['primary_pass']),
                  pre_activation_identical=True,**audit)
    for prefix,metrics in [('base',before),('candidate',after)]:
        result.update({prefix+'_'+k:v for k,v in metrics.items()})
    for field in ('slip_mm','cycle_net_deg','stand_s','hold_yaw_deg','stop_error_m'):
        if before[field] is not None and after[field] is not None:
            result['delta_'+field] = after[field]-before[field]
    return result


def summarize(records):
    # Keep developmental, previously passed and independent physical pairs apart.
    grouped = defaultdict(list)
    for row in records:
        for axis in ('all',row['key']):
            grouped[row['cohort'],axis].append(row)
        if row['cohort']=='reg':
            grouped['reg',row['source_group']].append(row)
            if row['base_primary_pass']:
                grouped['reg','prior_pass'].append(row)
            if row['sentinel']:
                grouped['reg','sentinel'].append(row)
    for (group,scope),rows in grouped.items():
        votes = Counter(r['decision'] for r in rows)
        yield dict(cohort=group,scope=scope,pairs=len(rows),
                   base_pass=votes['retained']+votes['lost'],
                   candidate_pass=votes['retained']+votes['gained'],
                   retained=votes['retained'],lost=votes['lost'],gained=votes['gained'],
                   both_failed=votes['both_failed'],
                   base_aborts=sum(not r['base_completed'] for r in rows),
                   candidate_aborts=sum(not r['candidate_completed'] for r in rows),
                   candidate_stand=sum(bool(r['candidate_stand_ok']) for r in rows),
                   candidate_slip10=sum(r['candidate_slip_mm'] is not None and
                                        r['candidate_slip_mm']<=10. for r in rows),
                   candidate_net025=sum(r['candidate_cycle_net_deg'] is not None and
                                        r['candidate_cycle_net_deg']<=.25 for r in rows))


def save_table(path,rows):
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('Previously recorded scores differ '+path.name)
    else:
        with path.open('xb') as f:
            f.write(data)


def report(root,group='dev',results=None):
    out = root/'precision'
    requested = tuple(TRIALS) if group=='all' else (group,)
    trials = list(prepare(root,requested,results or out/'results'))
    missing = [p.name for trial in trials for p in trial[3:5] if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} of {2*len(trials)} records, first {missing[0]}')
    records = [score(*trial) for trial in trials]
    counts = list(summarize(records))
    for cohort in requested:
        for name,items in [('pairs',records),('summary',counts)]:
            subset = [row for row in items if row['cohort']==cohort]
            if not subset:
                raise ValueError('Missing cohort '+cohort)
            save_table(out/'checks'/(TRIALS[cohort]+'-'+name+'.csv'),subset)
    for row in counts:
        print(row['cohort'],row['scope'],row['pairs'],'base',row['base_pass'],
              'corrected',row['candidate_pass'],'lost',row['lost'],'gained',row['gained'])
    return records,counts


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--group',choices=(*TRIALS,'all'),default='dev')
    parser.add_argument('--results',type=Path)
    report(**vars(parser.parse_args()))
