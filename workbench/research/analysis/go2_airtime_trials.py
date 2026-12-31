"""Audit post-freeze rear-toe corrections without changing the original R criteria."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_transitions import write_table
from .go2_repair_audit import match, trial
from .go2_repair_home import _motion, inspect, replay
from ..experiments.go2_airtime_trials import registered, changed

RESERVED = '2aabac27f1241fb61a36047c9f883a4677cabd9ae38c5120fd47f36f332d807d'


def run_length(mask):
    """Longest consecutive true span in ticks, including a truncated last run."""
    flags = np.diff(np.r_[False,mask,False].astype(int))
    return int(max(np.flatnonzero(flags<0)-np.flatnonzero(flags>0),default=0))


def first(mask):
    at = np.flatnonzero(mask)
    return int(at[0]) if len(at) else None


def log_check(log, ticks):
    """Match every recorded correction to a physical write, including taper."""
    age = np.arange(21,min(73,ticks))
    if (log.shape != (len(age),15) or log.dtype.kind != 'f' or not np.isfinite(log).all()
            or not np.array_equal(log[:,0], age) or not np.isin(log[:,1],[-1,2,3]).all()):
        raise ValueError('Wrong time sequence, foot or log shape')
    delta = log[:,3:]
    active = np.any(delta!=0.,axis=1)
    if not np.array_equal(log[:,2],active):
        raise ValueError('Correction and active flag disagree')
    for foot in (-1,2,3):
        forbidden = np.arange(12)%4 != foot
        if np.any(delta[log[:,1]==foot][:,forbidden]):
            raise ValueError('Correction outside selected rear toe')
    extension = np.zeros((max(0,ticks),12))
    extension[age] = delta
    peak = abs(extension).max(initial=0.)
    slew = abs(np.diff(extension,axis=0)).max(initial=0.)
    if peak > .04+1.e-12 or slew > .005+1.e-12:
        raise ValueError('Excess correction or slew')
    ids = np.flatnonzero(active)
    return dict(active_ticks=len(ids), first_active=int(age[ids[0]]) if len(ids) else None,
                last_active=int(age[ids[-1]]) if len(ids) else None,
                foot=int(log[ids[0],1]) if len(ids) else None,
                peak_rad=float(peak), slew_rad=float(slew))


def support(rows, n):
    loads = rows[n:,10:14]
    no_force = loads.sum(1) < 1.
    no_toe = loads.max(1) < 1.
    ready = rows[n:,9]>0
    return dict(max_air_ms=run_length(no_force)*10, max_all_below_1N_ms=run_length(no_toe)*10,
                first_air=first(no_force), longest_single_ms=10*run_length((loads>1.).sum(1)==1),
                longest_rear_off_ms=10*run_length((loads[:,2:]<=1.).all(1)),
                longest_front_off_ms=10*run_length((loads[:,:2]<=1.).all(1)),
                min_load_n=float(loads.sum(1).min()), first_stand=first(ready),
                revoked=first(np.maximum.accumulate(ready)&~ready),
                stand_tail_ticks=int(np.cumprod(ready[::-1]).sum()))


def measure(file, c, ref, sha, freeze=None):
    d = trial(file,c,'oldR',sha,freeze or dict(id='',boot=['oldR']),ref,{})[0]
    h = inspect(file)
    if not d['independent'] or d['task_pass'] != h['primary_pass']:
        raise ValueError('Unexpected R primary verdict or non-independent control')
    n = c['n']
    with np.load(file) as z:
        rows = z['rows']
        stop = rows[n:]
        if not len(stop):
            raise ValueError('Did not reach the commanded release')
        tick_count = len(stop)-1
        log = (log_check(z['r_airtime_log'],tick_count) if c.get('r_airtime') else {})
        if c.get('r_airtime'):
            tick = z['r_airtime_log'][:,0].astype(int)
            if not np.all(z['write'][n+tick,1]==1):
                raise ValueError('Airtime log outside position control')
            receipt = z['r_landing']
            if (len(tick) and (len(receipt) < len(tick)+1
                    or not np.allclose(receipt[1:len(tick)+1,0],.01*tick,rtol=0.,atol=1.e-10)
                    or not np.array_equal(receipt[1:len(tick)+1,1],z['r_airtime_log'][:,1]))):
                raise ValueError('Logged toe does not match the original receiver')
        xy,yaw = _motion(rows,float(z['r_heading']))
        phase_start = 2*((-c['phase'])%24)
        # Partial runs cannot satisfy any complete-interval test. Keep their
        # observed excursions separate from the official completed metrics.
        net = mean = None
        if tick_count >= phase_start+48:
            net,mean = replay._turns(yaw[n:],c['phase'])
        obs = dict(observed_slip_mm=1000.*replay._slip(stop),
                   observed_max_path_mm=1000.*abs(xy[n:,1]).max(),
                   observed_end_cm=100.*(xy[-1,0]-xy[n,0]),
                   observed_net_deg=net,observed_mean_deg=mean,
                   observed_knee_m=float(z['r_knee'][n:].min()),
                   observed_nonfoot_points=int(z['r_points'][n:].max()),
                   mu_actual=float(z['mu'].mean()),mu_scale=c.get('mu',1.))
    safety = support(rows,n)
    tilt = max(d['roll'],d['pitch'])
    safe = bool(h['completed'] and not d['fault'] and tilt<=10. and
                not d['recovery'] and not d['reposition'] and d['max_air_s'] < .1)
    return dict(h,**log,**obs,**safety,sha256=d['sha256'],safety=safe,
                max_air_full_ms=round(1000*d['max_air_s']), tilt_ok=tilt<=10.,
                generic_stand=d['stand'],generic_home=d['home'],independent=d['independent'],
                roll=d['roll'],pitch=d['pitch'],recovery=d['recovery'],reposition=d['reposition'],
                airtime_study=bool(c.get('r_airtime')))


def differences(a,b,n,age):
    """Before the first changed command the incoming sample is still identical."""
    end = n+age if age is not None else None
    result = {}
    for field in ('arm0','stand','history0','r_heading','r_ref_body','r_ref_feet','r_ref_joints',
                  'r_ref_rpy','r_base_table','r_brake_signature','r_distances','mu','prep','boundary'):
        if not np.array_equal(a[field],b[field]):
            raise ValueError('Different state, policy or preparation '+field)
    for key in ('rows','write'):
        x,y = a[key],b[key]
        m = min(len(x),len(y))
        ticks = m if end is None else end+int(key=='rows')
        if m < ticks or not np.array_equal(x[:ticks],y[:ticks]):
            raise ValueError('Different command prefix '+key)
        idx = first(np.any(x[:m]!=y[:m],axis=1))
        if idx is None and len(x)!=len(y):
            idx = m
        result['different_'+key] = None if idx is None else idx-n
        result['max_change_'+key] = float(abs(x[:m]-y[:m]).max(initial=0.))
    result['identical'] = all(result['different_'+k] is None for k in ('rows','write'))
    result['no_intervention'] = bool(result['identical'] and age is None)
    if age is None and not result['identical']:
        raise ValueError('Physical control changed with no logged intervention')
    return result


def cohorts(root):
    base,groups = registered(root)
    out = root/'airtime'
    reserved = out/'checks/reserved.json'
    if (fingerprint(reserved)!=RESERVED or
            json.loads(reserved.read_text()) != sum(groups.values(),[])):
        raise ValueError('Changed preregistration')
    for label,cases in groups.items():
        plan = out/'plans'/(label+'.json')
        if json.loads(plan.read_text()) != cases:
            raise ValueError('Changed '+label)
        if label=='airtimeDev':
            pairs = zip(base,cases)
        else:
            pairs = ((c, changed(c)) for c in cases if not c.get('r_airtime'))
        for old,new in pairs:
            if new!=changed(old) or new not in cases:
                raise ValueError('Paired plan changed')
            yield label,old,new,fingerprint(plan)


def run(root,partial=False):
    out = root/'airtime'
    freeze,queue = verify_registry(root)
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    with (root/'audit/trials.csv').open(newline='') as f:
        audit = {d['name']:d for d in csv.DictReader(f)}
    reports,pairs,missing = [],[],[]
    for label,old,new,sha in cohorts(root):
        dev = label=='airtimeDev'
        left = (root if dev else out)/'results'/(old['name']+'.npz')
        right = out/'results'/(new['name']+'.npz')
        if dev:
            orig,lane,original_sha = queue[old['name']]
            if orig != old or lane!='oldR':
                raise ValueError('Mismatched original R case')
        paired = {}
        for f,c,side in ((left,old,'before'),(right,new,'after')):
            if not f.is_file():
                missing.append(dict(cohort=label,name=c['name'],side=side))
                continue
            original = side=='before' and dev
            row = measure(f,c,ref,original_sha if original else sha,freeze if original else None)
            if original:
                prev = audit[c['name']]
                if (prev['sha256']!=row['sha256'] or prev['task_pass']!=str(row['primary_pass'])
                        or prev['first_cause']!=row.get('first_breach','')):
                    raise ValueError('Original audit changed')
            paired[side] = row
            reports.append(dict(cohort=label,side=side,**row))
        if len(paired)<2:
            continue
        if not match(left,right):
            raise ValueError('Inconsistent boot, arm or action schedule')
        before,after = paired['before'],paired['after']
        with np.load(left) as a, np.load(right) as b:
            check = differences(a,b,old['n'],after['first_active'])
        pair = dict(cohort=label,name=old['name'],candidate=new['name'],**check)
        for key in ('primary_pass','safety','completed','fault','first_breach','ticks',
                    'nearest','max_air_ms','max_all_below_1N_ms','first_air','longest_rear_off_ms',
                    'observed_net_deg','net_0_deg','observed_slip_mm','observed_end_cm','observed_max_path_mm',
                    'observed_knee_m','roll','pitch','tilt_ok','first_stand','revoked',
                    'stand_tail_ticks','stand_s','stand_ok','walk_pass','cycle_net_deg','slip_mm'):
            pair['before_'+key],pair['after_'+key] = before.get(key),after.get(key)
        for key in ('first_active','last_active','foot','active_ticks','peak_rad','slew_rad','mu_scale'):
            pair[key] = after[key]
        pair['air_rescued'] = before['max_air_ms']>=100 and after['max_air_ms']<100 and after['completed']
        pair['safety_rescued'] = not before['safety'] and after['safety']
        pair['gained'] = not before['primary_pass'] and after['primary_pass']
        pair['lost'] = before['primary_pass'] and not after['primary_pass']
        pairs.append(pair)
    summaries = []
    for label,expected in [('airtimeDev',8),('airtimeTest',4)]:
        subset = [p for p in pairs if p['cohort']==label]
        summary = dict(cohort=label,pairs=len(subset),planned=expected)
        for field in ('identical','no_intervention','air_rescued','safety_rescued','lost','gained',
                      'before_safety','after_safety','before_primary_pass','after_primary_pass',
                      'before_stand_ok','after_stand_ok','before_tilt_ok','after_tilt_ok'):
            summary[field] = sum(bool(p[field]) for p in subset)
        summaries.append(summary)
        print(summary)
    for label,rows in [('runs',reports),('pairs',pairs),('summary',summaries),('missing',missing)]:
        write_table(out/'checks'/(label+'.csv'),rows)
    if not partial and (missing or len(pairs)!=12):
        raise ValueError('Incomplete paired results')
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--partial',action='store_true')
    run(**vars(parser.parse_args()))
