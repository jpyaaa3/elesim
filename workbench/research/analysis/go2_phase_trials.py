"""Pair RFixed timing trials, audit the actual motor write, and screen retests."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_compound_regression import JOINT
from ..experiments.go2_home_phase import LOG_WIDTH,WINDOW,feet_of,phase_time,turn,wrap
from ..experiments.go2_repair_home_landing import footprint_angle
from ..experiments.go2_phase_trials import PARENT,TRIALS,corrected,digest,immutable,register,sources
from .go2_precision_trials import outcome,save_table,verify_run


def audit_motion(z,c):
    """Check contact admission, geometry, time bound, actuator limits and writes."""
    n = c['n']
    writes = z['write'][n:]
    log = z['r_phase_log']
    start,end = WINDOW[c['key']]
    times = np.arange(start+1,min(len(writes),end+1))
    if (log.shape!=(len(times),LOG_WIDTH) or not np.isfinite(log).all() or
            not np.array_equal(log[:,0],times)):
        raise ValueError('Incomplete timing evidence')
    nominal,delta = log[:,8:20],log[:,20:]
    changed = np.flatnonzero((delta!=0.).any(1))
    ext = np.pad(delta,((1,1),(0,0)))
    slew = np.max(abs(np.diff(ext,axis=0)))
    slew20 = np.max(abs(ext[2:]-ext[:-2]),initial=0.)
    peak = np.max(abs(ext))
    if peak>.005 or slew>.005 or slew20>.01 or np.any(abs(log[:,4])>.01):
        raise ValueError('Unbounded joint or time shift')
    rows = z['rows'][n+times]
    if len(times):
        q,dq = rows[:,20:32],rows[:,32:44]
        # The installed loaded Stand position servo uses kp=90 and kd=6.
        low = np.clip(23.5*(-1.-dq/30.),-23.5,0.)
        high = np.clip(23.5*(1.-dq/30.),0.,23.5)
        tau = 90.*(nominal+delta-q)-6.*dq
        sent = q+(np.clip(tau,low,high)+6.*dq)/90.
        if not (writes[times,1]==1.).all():
            raise ValueError('Retiming outside the position servo')
        np.testing.assert_allclose(writes[times,7:][:,JOINT],sent,atol=3.e-6,rtol=0.)
        if np.any(abs(np.clip(tau,low,high)-tau)[changed]>1.e-6):
            raise ValueError('Added target exceeds the motor envelope')
        errors = wrap(np.deg2rad(rows[:,6])-float(z['r_heading']))
        np.testing.assert_allclose(log[:,1],errors,atol=2.e-6,rtol=0.)
        np.testing.assert_allclose(log[1:,2],100.*wrap(np.diff(errors)),atol=4.e-4,rtol=0.)
    for i in changed:
        load = rows[i,10:14]
        if (not i or times[i]>=end or (load>5.).sum()<2 or min(load)>1. or log[i,7] or
                (load>5.).sum()!=log[i,6]):
            raise ValueError('Retiming without eligible support')
        theta,request = log[i,5],log[i,4]*log[i,3]
        if abs(theta)>abs(request)+1.e-12 or theta*request<=0.:
            raise ValueError('Added rotation beyond the phase shift')
        rotation = Rotation.from_euler('xyz',rows[i,4:7],degrees=True).as_matrix()
        previous = (feet_of(nominal[i-1])@rotation.T)[:,:2]
        current = (feet_of(nominal[i])@rotation.T)[:,:2]
        slope = 100.*footprint_angle(previous,current)
        np.testing.assert_allclose(log[i,3],slope,atol=1.e-5,rtol=0.)
        requested = phase_time(log[i,3],log[i,1],log[i,2],times[i],(start,end))
        np.testing.assert_allclose(log[i,4],requested,atol=1.e-10,rtol=0.)
        goal = turn(feet_of(nominal[i]),rotation,theta)
        np.testing.assert_allclose(goal,nominal[i]+delta[i],atol=1.e-7,rtol=0.)
    return dict(first_tick=int(times[changed[0]]) if len(changed) else None,
                active_ticks=len(changed),peak_added_goal_rad=peak,
                slew10_rad=slew,slew20_rad=slew20,
                peak_shift_ms=1000*np.max(abs(np.divide(log[:,5],log[:,3],
                    out=np.zeros(len(log)),where=log[:,3]!=0.)),initial=0.))


def pair(a,b,c):
    audit = audit_motion(b,c)
    for field in ('r_ref_body','r_ref_rpy','r_ref_feet','r_ref_joints','r_heading','r_base_table',
                  'stand','history0','arm0','mu','r_brake_signature','r_distances'):
        if not np.array_equal(a[field],b[field]):
            raise ValueError('Different trial input '+field)
    if audit['first_tick'] is None:
        if len(a['rows'])!=len(b['rows']) or str(a['fault'])!=str(b['fault']):
            raise ValueError('Unexplained difference without retiming')
        first = len(a['write'])
    else:
        first = c['n']+audit['first_tick']
        if first>=len(a['write']) or np.array_equal(a['write'][first],b['write'][first]):
            raise ValueError('First target change is not a motor difference')
    for field in ('rows','write','r_target','r_owned','source'):
        end = first+int(field=='rows')
        if not np.array_equal(a[field][:end],b[field][:end]):
            raise ValueError('Mismatch before intervention '+field)
    return dict(unchanged_writes=first,**audit)


def prepare(root,stage,results):
    plan = register(root,stage,verify=True)
    old,new,files = sources(root)
    controls = plan if stage=='test' else old+new
    controls = {c['name']:c for c in controls if not c.get('r_phase')}
    for item in plan:
        if not item.get('r_phase'):
            continue
        c = controls[item['name'].removeprefix('phase-')]
        if item!=corrected(c):
            raise ValueError('Unmatched variant')
        own = digest(root/'phase/plans'/(TRIALS[stage]+'.json'))
        folder = results if stage=='test' else root/'results'
        before = folder/(c['name']+'.npz')
        after = results/(item['name']+'.npz')
        src = 'newR' if c in new else 'oldR'
        key,freeze = (own,'') if stage=='test' else (files[f'sealed/{src}.json'],PARENT)
        yield c,item,before,after,key,freeze,own


def criteria(score):
    def passed(key,limit):
        return bool(score['completed'] and score[key] is not None and score[key]<=limit)
    return dict(brake=bool(score['primary_pass']),stand=bool(score['stand_ok']),
                distance=bool(score['distance_pass']),slip10=passed('slip_mm',10.),
                net025=passed('cycle_net_deg',.25),mean05=passed('cycle_mean_deg',.5),
                hold05=passed('hold_yaw_deg',.5))


def compare(stage,c,item,before,after,key,freeze,own):
    base = verify_run(before,c,key,freeze)
    candidate = verify_run(after,item,own,'')
    with np.load(before,allow_pickle=False) as a,np.load(after,allow_pickle=False) as b:
        audit = pair(a,b,c)
    row = dict(cohort=stage,key=c['key'],source_group=c['r_group'],mu_factor=c.get('mu',1.),
               reference=c['name'],pre_activation_identical=True,**audit)
    for prefix,metrics in [('base',base),('candidate',candidate)]:
        row.update({prefix+'_'+k:v for k,v in metrics.items()})
    a,b = criteria(base),criteria(candidate)
    for k in a:
        row[k] = outcome(a[k],b[k])
    for field in ('slip_mm','cycle_net_deg','cycle_mean_deg','stand_s','stop_error_m','hold_yaw_deg'):
        if base[field] is not None and candidate[field] is not None:
            row['delta_'+field] = candidate[field]-base[field]
    return row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for scope in ('all',row['key']):
            groups[scope].append(row)
    for scope,group in groups.items():
        summary = dict(cohort=group[0]['cohort'],scope=scope,pairs=len(group),
                       base_aborts=sum(not r['base_completed'] for r in group),
                       candidate_aborts=sum(not r['candidate_completed'] for r in group),
                       new_aborts=sum(r['base_completed'] and not r['candidate_completed'] for r in group),
                       active_pairs=sum(r['active_ticks']>0 for r in group))
        for name in ('brake','stand','distance','slip10','net025','mean05','hold05'):
            counts = Counter(r[name] for r in group)
            summary['base_'+name] = counts['retained']+counts['lost']
            summary['candidate_'+name] = counts['retained']+counts['gained']
            for key in ('retained','lost','gained'):
                summary[key+'_'+name] = counts[key]
        yield summary


def advance(summary):
    """A direction can earn another trial, never adoption, on this screen."""
    return sorted(r['scope'] for r in summary if r['scope'] in ('W','S') and
                  r['active_pairs'] and not r['lost_brake'] and not r['new_aborts'] and
                  (r['gained_brake'] or r['gained_net025']>r['lost_net025']))


def report(root,stage='dev',results=None):
    checks = root/'phase/checks'
    trials = list(prepare(root,stage,results or root/'phase/results'))
    if not trials:
        print('No eligible pairs',stage)
        return [],[]
    missing = [p.name for trial in trials for p in trial[2:4] if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} of {2*len(trials)} traces, first {missing[0]}')
    records = [compare(stage,*trial) for trial in trials]
    counts = list(summarize(records))
    pairs = checks/(TRIALS[stage]+'-pairs.csv')
    save_table(pairs,records)
    save_table(checks/(TRIALS[stage]+'-summary.csv'),counts)
    for r in counts:
        print(r['cohort'],r['scope'],r['pairs'],'brake',r['base_brake'],r['candidate_brake'],
              'lost',r['lost_brake'],'net',r['base_net025'],r['candidate_net025'],
              'slip',r['base_slip10'],r['candidate_slip10'],'new aborts',r['new_aborts'])
    if stage=='dev':
        decision = dict(advance=advance(counts),pairs=digest(pairs),
                        registration=digest(checks/'registration.json'))
        immutable(checks/'decision.json',decision,create=True)
        print('Eligible directions',decision['advance'])
    return records,counts


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=TRIALS,nargs='?',default='dev')
    parser.add_argument('--results',type=Path)
    args = parser.parse_args()
    report(args.root,args.stage,args.results)
