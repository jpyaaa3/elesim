"""Compare recovered Go2 cohorts, retaining the original safety and solver gates."""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
from zipfile import BadZipFile
import numpy as np

from .go2_compound_audit import extract, fingerprint, verify_registry
from .go2_compound_score import velocity
from .go2_compound_transitions import score as transition, write_table
from .go2_repair_home import inspect as home, replay
from ..experiments.go2_repair_evaluation import BLIND, OLD, NEW, PIN, PREVIOUS


def first_violation(d,rows,segments,edges):
    n=d['n']
    events=[]
    def mark(mask,label,offset=0):
        inds=np.flatnonzero(mask)
        if inds.size:
            events.append((offset+int(inds[0]),label))
    if d['fault']:
        events.append((len(rows)-1,d['fault']))
    mark((abs(rows[:,4:6])>10.).any(1),'tilt')
    mark(rows[:,7]!=0,'recovery')
    mark(rows[:,8]!=0,'reposition')
    if segments:
        for s in segments:
            if s['complete'] and not s['tracking']:
                events.append((s['end'],'tracking'))
        for e in edges:
            if e['interruption']:
                t=e['tick']
                a='xyw'.index(e['axis'])
                u=rows[t,56:59].copy()
                u[a]=0.
                axis=np.flatnonzero(u)[0]
                mark(velocity(rows)[t-10:t+30,axis]*np.sign(u[axis])<=0.,'interruption',t-9)
        if d['group']=='T':
            moving=rows[:n,9]>0
            mark(moving & np.maximum.accumulate(~moving),'midstand')
    else:
        if not d['initial']:
            events.append((0,'preparation'))
        if len(rows)>350:
            for i,axis in enumerate(('rx','ry','rw')):
                if rows[0,56+i] and not 90.-1.e-8<=d[axis]<=110.+1.e-8:
                    events.append((350,axis))
    ready=rows[n+1:,9]>0
    mark(np.maximum.accumulate(ready)&~ready,'stand_revoked',n+1)
    if len(ready)==220:
        mark(~ready[-100:],'home100',n+121)
    return min(events,default=(None,''))


def commands(c,n):
    from .go2_compound_score import commanded
    return commanded(c,n+220)


def control_check(f,c,d):
    with np.load(f,allow_pickle=False) as z:
        r=z['rows']
        if c['path'] in ('D2','diagnostic'):
            stride=z['stride_trace']
            if (not len(stride) or np.any(stride[:,0]%2) or
                    not np.all(np.diff(stride[:,0])>=2)):
                raise ValueError('Missing or mistimed CTS data')
            delta=stride[:,1:13]
            amp=float(abs(delta).max())
            slew=float(abs(np.diff(delta,axis=0,prepend=np.zeros((1,12)))).max())
            if not np.isfinite([amp,slew]).all() or max(amp-.04,slew-.01)>1.e-8:
                raise ValueError('Joint correction limit')
            tr=z['trace']
            live=np.any(r[:-1,56:59],axis=1)
            effective=r[:-1,56:59]*c['scales']
            # A pending intermediate brake can withhold a restart until measured Stand.
            held=live & (z['write'][:,1]==1)
            d.update(max_rad=amp,slew_rad=slew,pending_restart_ticks=int(held.sum()),
                     release_offset=int(z['release_offset']),
                     transfers_held=int(z['held_transfers']),order_changes=int(z['reordered']))
            if not np.allclose(tr[live & ~held,:3],effective[live & ~held],atol=1.e-9,rtol=0):
                raise ValueError('External command changed')
            if 'correction' in c and (int(z['draw_version'])!=c['correction']['version'] or z['draw_explore']):
                raise ValueError('Version or exploration mismatch')
            idx=stride[:,0].astype(int)
            if not np.array_equal(idx,np.flatnonzero(z['timing'][:,0]>0)):
                raise ValueError('Inconsistent inference records')
        if c.get('dynamic'):
            from .go2_repair_sensing import arm_metrics
            d.update(arm_metrics(z,c))
        return r


def original_gate(key, record):
    metric=('brake_pass' if key in ('W','S') else 'support_ok' if key in replay.SHIFTS else 'pass')
    return record.get(metric) if record.get('completed') else False


def trial(file, c, lane, sha, freeze, ref, reg):
    extra=None
    cond=c.get('condition')
    if lane.startswith(('new','blind')):
        extra=reg[cond]
        if any(c.get(k)!=v for k,v in extra.items()):
            raise ValueError('Changed held-out condition')
    d,base,variation=extract(file,c,lane,sha,freeze,ref,extra)
    d.update(cohort=cohort(lane),condition=cond,diagnostic=c.get('diagnostic'),
             final_pose='capture' if c.get('pose')=='capture' else 'home')
    rows=control_check(file,c,d)
    segments,edges=[],[]
    if c['group'] in ('T','flip'):
        result,segments,edges=transition(file,extra)
        d.update(cut=result['interruptions'],no_response=result['no_response'],
                 max_response_ms=max((e['response_ms'] or 0 for e in edges),default=0))
        if not d['stand']:
            d['task_pass']=False
            d['reason']+=' stand'
    if c['group']=='R':
        h=home(file)
        gate=original_gate(c['key'],h)
        d.update(quality=gate,task_pass=bool(gate and d['independent']) if gate is not None else None)
        d.update(first_violation=h.get('first_breach_tick'),first_cause=h.get('first_breach'),
                 r_group=c['r_group'])
    else:
        t,reason=first_violation(d,rows,segments,edges)
        if variation and variation.get('first_event') is not None:
            event,label=variation['first_event']
            if t is None or t>event:
                t,reason=event,label
        d.update(first_violation=t,first_cause=reason)
    return d,base,variation,segments,edges


def previous(c):
    if c['group']=='R':
        return c['name'].replace('-RFixed-','-RHome-')
    return c['name'].replace('-D2-','-D0-')


def cohort(lane):
    return next(k for k in ('old','new','blind') if lane.startswith(k))


def match(left,right):
    with np.load(left) as a,np.load(right) as b:
        c,e=(json.loads(str(z['case'])) for z in (a,b))
        if c.get('n',350)!=e.get('n',350) or c.get('tail',220)!=e.get('tail',220):
            return False
        for k in ('key','settle','pose','mu','dynamic','push','delay','gain','gyro_sigma',
                  'noise_seed','heading','source','wait','half','arm_certificate'):
            if c.get(k)!=e.get(k):
                return False
        n=c.get('n',350)
        if not np.array_equal(commands(c,n),commands(e,n)):
            return False
        for field in ('arm0','stand','mu','history0'):
            if not np.array_equal(a[field],b[field]):
                return False
        return np.array_equal(a['rows'][0,:56],b['rows'][0,:56])


def audit(root,prior,partial=False):
    freeze,queue=verify_registry(root)
    with np.load(root/'src/home_gait/loaded_stand.npz') as ref:
        ref={k:ref[k] for k in ('body','feet','joints','rpy')}
    if (fingerprint(root/'checks/novel.json')!=PIN or fingerprint(root/'checks/blind.json')!=BLIND or
        fingerprint(prior/'sealed/plan.json')!=PREVIOUS):
        raise ValueError('Registration has changed')
    novel=json.loads((root/'checks/novel.json').read_text())
    blind=json.loads((root/'checks/blind.json').read_text())
    reg={c['condition']:c for c in novel['conditions']+blind}
    if len(reg)!=182:
        raise ValueError('Overlapping test conditions')
    out=root/'audit'
    out.mkdir(exist_ok=True)
    with (prior/'audit/trials.csv').open() as f:
        old={r['name']:r for r in csv.DictReader(f)}
    counts=Counter()
    data=defaultdict(list)
    by_name={}
    paired=defaultdict(list)
    for name,(c,lane,sha) in queue.items():
        if lane.startswith('solo_'):
            continue  # Dedicated handover schedule and ownership gates.
        split=cohort(lane)
        counts[split,c['group'],c.get('diagnostic',c['path'])]+=1
        f=root/'results'/(name+'.npz')
        if not f.is_file():
            data['missing'].append(dict(cohort=split,name=name,lane=lane))
            continue
        try:
            d,initial,x,segments,edges=trial(f,c,lane,sha,freeze,ref,reg)
            if x:
                data['domains'].append(x)
            data['segments'].extend(segments)
            data['edges'].extend(edges)
            if c['path'] in ('D2','RFixed'):
                control=previous(c)
                if split=='old':
                    b=old[control]
                    bf=prior/'results'/(control+'.npz')
                    if fingerprint(bf)!=b['sha256']:
                        raise ValueError('Changed historical control')
                    equal=match(f,bf)
                    prior_pass=(original_gate(c['key'],home(bf)) if c['group']=='R'
                                else b['task_pass']=='True')
                    d.update(prior=control,matched=equal,prior_pass=prior_pass,
                             same_arm_law=not c.get('dynamic',False))
                    d.update(lost=bool(d['prior_pass'] and not d['task_pass']),
                             gained=bool(not d['prior_pass'] and d['task_pass']))
                    if not equal:
                        data['mismatch'].append(dict(condition=name,reference=control))
                    if c.get('dynamic'):
                        # The former D0 arm driver fought the commanded sweep.
                        # Preserve its result, and compare walking against the
                        # rerun D0 that uses the identical arm actuation law.
                        d.update(historical_pass=prior_pass,historical_lost=d.pop('lost'),
                                 historical_gain=d.pop('gained'),historical_matched=equal)
                        d.update(prior_pass=None,matched=None)
                    elif d['lost']:
                        data['losses'].append(d)
                else:
                    d.update(prior=control)
            paired[split,cond_key(c)].append((d,initial))
            data['trials'].append(d)
            by_name[name]=d
        except (OSError,IndexError,KeyError,ValueError,TypeError,AssertionError,BadZipFile) as exc:
            data['invalid'].append(dict(name=name,lane=lane,error=repr(exc)))
    for (split,cond),items in paired.items():
        if len(items)<2:
            continue
        delta=max(float(abs(v-items[0][1]).max()) for d,v in items)
        data['pairs'].append(dict(cohort=split,condition=cond,max_error=delta,
                            paths=','.join(d['path'] for d,_ in items)))
        if delta:
            data['mismatch'].append(dict(condition=cond,max_error=delta))
        for d,_ in items:
            paired_control = d['cohort'] in ('new','blind') or 'historical_pass' in d
            if paired_control and d.get('prior') in by_name:
                b=by_name[d['prior']]
                if 'historical_pass' in d:
                    if not match(root/'results'/(d['name']+'.npz'),root/'results'/(b['name']+'.npz')):
                        raise ValueError('Different arm comparison starts')
                    d['same_arm_law']=True
                d.update(matched=not delta,prior_pass=b['task_pass'],
                         lost=bool(b['task_pass'] and not d['task_pass']),
                         gained=bool(not b['task_pass'] and d['task_pass']))
                if d['lost']:
                    data['losses'].append(d)
    for d in data['trials']:
        if 'historical_pass' in d and not d.get('same_arm_law') and not partial:
            data['mismatch'].append(dict(condition=d['name'],reference=d['prior']))
    for split,expected in [('old',OLD),('new',NEW),('blind',dict(X=32))]:
        if {g:n for (s,g,p),n in counts.items() if s==split and p in ('D2','RFixed')}!=expected:
            raise ValueError('Incomplete candidate inventory')
    for (split,g,p),n in sorted(counts.items()):
        group=[d for d in data['trials'] if (d['cohort'],d['group'],d['diagnostic'] or d['path'])==(split,g,p)]
        output=dict(cohort=split,group=g,path=p,planned=n,recorded=len(group),
                    passed=sum(bool(d['task_pass']) for d in group),
                    lost=sum(bool(d.get('lost')) for d in group),gained=sum(bool(d.get('gained')) for d in group),
                    home=sum(d['home'] for d in group),stand=sum(d['stand'] for d in group),
                    faults=sum(bool(d['fault']) for d in group),solo=sum(d['solo'] for d in group),
                    independent=sum(d['independent'] for d in group))
        data['summary'].append(output)
        print(*output.values())
    for item in ('trials','summary','domains','segments','edges','losses','pairs','missing','invalid','mismatch'):
        write_table(out/(item+'.csv'),data[item])
    n={k:len(v) for k,v in data.items()}
    (out/'counts.json').write_text(json.dumps(n,indent=2))
    if n['invalid'] or n['mismatch'] or (n['missing'] and not partial):
        raise ValueError(n)


def cond_key(c):
    return c.get('condition') or previous(c)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('prior',type=Path)
    p.add_argument('--partial',action='store_true')
    audit(**vars(p.parse_args()))
