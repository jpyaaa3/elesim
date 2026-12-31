"""Score 100 Hz T and flip trials. Does not infer safety from a mode string.

Intervals use tick k -> k+1. First response is a diagnostic, not a pass gate:
the end of the first 5-interval average displaced by >=10% of the command
change from the preceding 10-interval mean in the requested direction.
Torque fields are written force commands (Nm), never position servo targets.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .go2_compound_score import velocity, final_hold
else:
    from go2_compound_score import velocity, final_hold


FEET = np.array(['FL','FR','RL','RR'])
LEG_ORDER = np.arange(12).reshape(3,4).T.ravel()
TRIAL = re.compile(r'^(?:T(-1|[01][0-9]|2[0-3])r([01])|flip([0-7]))-')


def target(key):
    return np.array([.8*(('W' in key)-('S' in key)),.35*(('A' in key)-('D' in key)),
                     .8*(('Q' in key)-('E' in key))])


def schedule(case, registered=None):
    name=case['name']
    if registered is not None:
        if (not name.startswith('N-') or registered.get('group') not in ('T','flip')
                or any(case.get(k)!=v for k,v in registered.items())
                or registered.get('condition') != name.replace('-'+case['path']+'-', '-', 1)):
            raise ValueError('Held-out schedule differs from registration')
        name=name[2:]
    m = TRIAL.match(name)
    if not m:
        raise ValueError('Not a T or flip trial')
    phase, reverse, flip = m.groups()
    if flip is None:
        p = int(phase)
        key = case['key']
        if not re.fullmatch('[WSAD][QE]',key):
            raise ValueError('Invalid T key')
        k = 217 if p==-1 else 210+2*p
        a,b = (key,key[0]) if int(reverse) else (key[0],key)
        vectors = np.stack([target(a),target(b),target(a)])
        ticks = [0,k,k+180,k+380]
        group = 'T-dev' if p==-1 else 'T'
    else:
        labels = ('WS','SW','AD','DA','QE','EQ','W0W','S0S')[int(flip)]
        if case['key']!=labels[0]:
            raise ValueError('Invalid reversal key')
        ticks = [0,210,410] if len(labels)==2 else [0,210,350,550]
        vectors = np.stack([target(c) for c in labels])
        group = 'flip'
    if registered is not None:
        # The independent sweep changes the release by one physics tick,
        # the reversal sweep by nine. Command vectors and gates stay fixed.
        shift=1 if flip is None else 9
        ticks=[0]+[k+shift for k in ticks[1:]]
    actual = [case.get('cmd',target(case['key']))]+[v for _,v in case['switch']]
    if ([0]+[k for k,_ in case['switch']]+[case['n']]!=ticks or
            not np.allclose(actual,vectors,atol=1e-8,rtol=0)):
        raise ValueError('Unexpected switch schedule')
    base = dict(name=case['name'],path=case['path'],key=case['key'],group=group,
                phase=phase,reverse=reverse,flip=flip)
    return base,ticks,vectors


def contact(load):
    return '+'.join(FEET[load>5]) or 'none'


def contact_sequence(loads,start):
    changes = np.r_[True, np.any((loads[1:]>5)!=(loads[:-1]>5),axis=1)]
    return '|'.join(f'{start+i:+d}:{contact(loads[i])}' for i in np.flatnonzero(changes))


def segment(base, idx, start, end, u, v, rows):
    complete = end<=len(v)
    tail = v[end-50:end] if complete else None
    out = dict(base,segment=idx,start=start,end=end,complete=complete,
               intentional_stop=not u.any())
    ok = complete
    for axis,cmd in enumerate(u):
        label = 'xyw'[axis]
        mean = float(tail[:,axis].mean()) if complete else None
        leakage = float(abs(tail[:,axis]).mean()) if complete and not cmd else None
        ratio = 100*mean/cmd if cmd and complete else None
        out.update({f'cmd_{label}':cmd, f'mean_{label}':mean, f'ratio_{label}_pct':ratio,
                    f'zero_{label}_abs_mean':leakage})
        if cmd and complete:
            ok &= 90-1e-8<=ratio<=110+1e-8
        if not cmd and complete and axis==2:
            ok &= leakage<=.08+1e-10
    state = rows[start+1:end+1]
    stopped = state[:,9]>0
    quiet = (np.linalg.norm(state[:,14:17],axis=1)<.02)&(np.linalg.norm(state[:,17:20],axis=1)<.08)
    out.update(stand_ticks=int(stopped.sum()),stand50=complete and final_hold(stopped,50),
               quiet_ticks=int(quiet.sum()),quiet50=complete and final_hold(quiet,50),
               tracking=bool(ok))
    return out


def response_ms(v, t, end, axis, delta):
    prior = v[t-10:t,axis].mean()
    sample = v[t:min(end,len(v)),axis]
    if len(sample)<5:
        return None
    means = np.convolve(sample,np.ones(5)/5,mode='valid')
    hit = np.flatnonzero((means-prior)/delta>=.1)
    return (int(hit[0])+5)*10 if len(hit) else None


def edge(base, idx, t, end, old, new, v, rows, write, trace):
    change = int(np.flatnonzero(old!=new)[0])
    held = np.flatnonzero((old==new)&(new!=0))
    kind = ('held' if len(held) else 'stop' if not new.any() else
            'restart' if not old.any() else 'reversal')
    out = dict(base,edge=idx,tick=t,kind=kind,axis='xyw'[change],before=old[change],
               after=new[change],reached=t<len(v),window_complete=t+30<=len(v),
               support=None,contact_sequence=None,response_ms=None,no_response=None,
               trough_mps=None,trough_relative_ms=None,interruption=None,
               force_pairs=0,tau_step_nm=None,tau_peak_delta_nm=None,saturated_pct=None)
    if not out['reached']:
        return out
    lo,hi = t-10,min(t+30,len(v))
    out['support'] = contact(rows[t,10:14])
    out['contact_sequence'] = contact_sequence(rows[lo:hi,10:14],lo-t)
    ms = response_ms(v,t,end,change,new[change]-old[change])
    out.update(response_ms=ms,no_response=(ms is None) if end<=len(v) else None)
    if len(held):
        axis = held[0]
        speed = v[lo:hi,axis]*np.sign(new[axis])
        out.update(trough_mps=float(speed.min()),trough_relative_ms=int(speed.argmin()-10)*10,
                   interruption=bool(speed.min()<=0) if out['window_complete'] else None)
    # Adjacent commanded torques only. A position-controlled tick breaks the series.
    w = write[lo-1:hi]
    force = (w[:,0]==1)&(w[:,1]==0)
    valid = force[1:]&force[:-1]
    dtau = abs(np.diff(w[:,7:19],axis=0)).max(1)
    if valid.any():
        out['force_pairs'] = int(valid.sum())
        out['tau_peak_delta_nm'] = float(dtau[valid].max())
        if valid[t-lo]:
            out['tau_step_nm'] = float(dtau[t-lo])
    if trace is not None and force[1:].any():
        tr = trace[lo:hi][force[1:]]
        out['saturated_pct'] = float(100*(abs(tr[:,3:15]-tr[:,15:27])>1e-6).mean())
    return out


def score(file, registered=None):
    with np.load(file,allow_pickle=False) as a:
        case = json.loads(str(a['case']))
        base,ticks,commands = schedule(case,registered)
        r,w = a['rows'],a['write']
        fault = str(a['fault'])
        trace = a['trace'] if 'trace' in a and a['trace'].size else None
        boot = bool(a['boot']) if 'boot' in a else False
        attempts = int(a['attempts'].size) if 'attempts' in a else None
        source = a['source'] if 'source' in a else None
        boundary = a['boundary'] if 'boundary' in a else None
        prep = a['prep'] if 'prep' in a else None
    n,k = ticks[-1],len(r)-1
    if k==0 and not w.size:
        w = np.empty((0,19))
    if (r.shape!=(k+1,59) or w.shape!=(k,19) or k>n+220 or
            not np.array_equal(r[:,0],np.arange(k+1)) or
            not np.isfinite(r).all() or not np.isfinite(w).all() or
            not np.isin(w[:,1],[0,1]).all()):
        raise ValueError(f'{file}: bad telemetry')
    expected = np.zeros((k+1,3))
    for t,stop,u in zip(ticks,ticks[1:],commands):
        expected[t:stop] = u
    if not np.allclose(r[:,56:59],expected,atol=1e-8,rtol=0):
        raise ValueError(f'{file}: command timeline mismatch')
    if trace is not None:
        if trace.shape!=(k,39) or not np.isfinite(trace).all():
            raise ValueError(f'{file}: invalid trace')
        mask = (w[:,0]==1)&(w[:,1]==0)
        if not np.allclose(trace[mask,15:27][:,LEG_ORDER],w[mask,7:19],rtol=1e-6,atol=1e-6):
            raise ValueError(f'{file}: torque audit mismatch')
    v = velocity(r)
    segments = [segment(base,i,t,stop,u,v,r) for i,(t,stop,u) in
                enumerate(zip(ticks,ticks[1:],commands))]
    edges = [edge(base,i,t,ticks[i+2],commands[i],commands[i+1],v,r,w,trace)
             for i,t in enumerate(ticks[1:-1])]
    # A sign reversal necessarily crosses zero; an explicit stop is intentional.
    maintained = base['group']!='flip'
    # Exclude initial Stand but retain any return after departing it.
    moving = r[:min(k+1,n),9]>0
    midstand = int((moving & np.maximum.accumulate(~moving)).sum()) if maintained else 0
    reentry = int(np.sum(np.diff(r[:,7],prepend=0)>0))
    reposition = int(np.sum(np.diff(r[:,8],prepend=0)>0))
    roll,pitch = abs(r[:,4:6]).max(0)
    home = final_hold(r[n+1:,9]>0,100)
    stand = final_hold(r[n+1:,9]>0,50)
    one = bool(k and (w[:,0]==1).all())
    # Historical files without ownership telemetry cannot prove solver independence.
    audited = bool(source is not None and source.shape==(k,7) and np.isfinite(source).all()
                   and boundary is not None and boundary.shape==(3,) and np.isfinite(boundary).all()
                   and attempts is not None)
    solo = bool(audited and one and case['path']!='A' and not w[:,2:7].any() and attempts==0
                and np.all(source==[2,0,-1,-1,-1,0,0]) and not boundary[0])
    independent_boot = bool(solo and boot and prep is not None and prep.shape==(5,)
                            and not prep.any() and not boundary.any())
    cuts = sum(e['interruption'] is True for e in edges)
    tracking = all(s['tracking'] for s in segments)
    failures = [key for key,bad in (
        ('fault',fault),('short',k!=n+220),('tilt',max(roll,pitch)>10),
        ('recovery',reentry),('reposition',reposition),('write',not one),
        ('cut',cuts),('midstand',midstand),('home',not home)) if bad]
    stop = next((s for s in segments if s['intentional_stop']),None)
    result = dict(base,ticks=k,fault=fault,roll=roll,pitch=pitch,recovery=reentry,
                  reposition=reposition,stand50=stand,home=home,solo=solo,boot=boot,
                  audited=audited,independent_boot=independent_boot,
                  midstand_ticks=midstand,interruptions=cuts,
                  stop_quiet50=stop['quiet50'] if stop else None,
                  stop_stand50=stop['stand50'] if stop else None,
                  no_response=sum(e['no_response'] is True for e in edges),
                  unmeasured=sum(e['no_response'] is None for e in edges),
                  physical=not failures,tracking=tracking,
                  combined=not failures and tracking and solo,
                  reason=' '.join(failures+([] if tracking else ['tracking'])+([] if solo else ['solver_audit'])))
    return result,segments,edges


def write_table(path,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        if fields:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def report(root,out,plan=None):
    src = root/'results' if (root/'results').is_dir() else root
    if plan:
        names = [case['name'] for case in json.loads(plan.read_text()) if TRIAL.match(case['name'])]
        if len(set(names))!=len(names):
            raise ValueError('Duplicate transition cases')
        paths = [src/(name+'.npz') for name in names]
    else:
        paths = sorted(f for f in src.glob('*.npz') if TRIAL.match(f.stem))
    if not paths:
        raise ValueError('No transition cases')
    cases,segments,edges = [],[],[]
    for path in paths:
        try:
            result,parts,changes = score(path)
            if path.stem!=result['name']:
                raise ValueError('Filename mismatch')
        except (OSError,KeyError,ValueError,BadZipFile) as exc:
            cases.append(dict(name=path.stem,missing=True,reason=str(exc)))
            continue
        cases.append(dict(result,missing=False))
        segments.extend(parts)
        edges.extend(changes)
    counts = Counter((e['group'],e['path'],e['edge'],e['support']) for e in edges if e['support'])
    support = [dict(group=g,path=p,edge=i,support=s,count=n) for (g,p,i,s),n in sorted(counts.items())]
    out.mkdir(parents=True,exist_ok=True)
    for label,table in [('cases',cases),('segments',segments),('edges',edges),('support',support)]:
        write_table(out/f'transition_{label}.csv',table)
    missing = sum(c['missing'] for c in cases)
    print('cases',len(cases),'missing',missing,'combined',sum(bool(c.get('combined')) for c in cases),
          'edges',len(edges))
    return 2 if missing else 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--plan',type=Path)
    args = parser.parse_args()
    raise SystemExit(report(args.root,args.out or args.root,args.plan))
