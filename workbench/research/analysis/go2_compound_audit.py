"""Re-extract measured scores from a sealed single-scene evaluation."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile
import argparse
import json
import numpy as np

from .go2_compound_score import score
from .go2_compound_transitions import score as transition,write_table
from .go2_compound_variation import variation
from ..experiments.go2_compound_regression import score_regression


def fingerprint(file):
    return sha256(file.read_bytes()).hexdigest()


def verify_registry(root):
    reg=root/'sealed'
    freeze=json.loads((reg/'freeze.json').read_text())
    calculated=sha256(json.dumps(freeze['files'],sort_keys=True).encode()).hexdigest()
    if calculated!=freeze['id']:
        raise ValueError('freeze digest changed')
    for name,expected in freeze['files'].items():
        if fingerprint(root/name)!=expected:
            raise ValueError('different source '+name)
    queue={}
    for name,count in freeze['counts'].items():
        f=reg/(name+'.json')
        rows=json.loads(f.read_text())
        if len(rows)!=count:
            raise ValueError('incorrect count '+name)
        for c in rows:
            if c['name'] in queue:
                raise ValueError('duplicate '+c['name'])
            queue[c['name']]=(c,name,freeze['files']['sealed/'+f.name])
    if [c for c,_,_ in queue.values()]!=json.loads((reg/'plan.json').read_text()):
        raise ValueError('queues do not cover plan')
    return freeze,queue


def measured_stop(rows,ref):
    from scipy.spatial.transform import Rotation
    rot=Rotation.from_euler('xyz',rows[:,4:7],degrees=True).inv().as_matrix()
    feet=rows[:,44:56].reshape(-1,4,3)
    local=np.einsum('tij,tfj->tfi',rot,feet-rows[:,None,1:4])
    rpy=np.deg2rad(rows[:,4:6])
    return ((rows[:,10:14]>5.).all(1) & (np.ptp(feet[:,:,2],axis=1)<.01)
        & (abs(rpy).max(1)<=.06) & (np.linalg.norm(rows[:,14:17],axis=1)<.02)
        & (np.linalg.norm(rows[:,17:20],axis=1)<.08)
        & (abs(rows[:,20:32]-ref['joints']).max(1)<=np.deg2rad(3))
        & (np.linalg.norm(local[:,:,:2]-ref['feet'][:,:2],axis=2).max(1)<=.01)
        & (abs(rows[:,3]-ref['body'][2])<=.01)
        & (abs(rpy-ref['rpy'][:2]).max(1)<=np.deg2rad(1)))


def check_force(z,case,stats):
    """Test provenance against the positive A control or the no-solver guard."""
    src=z['source']
    writes=z['write']
    if not stats['audited'] or len(src)!=stats['ticks'] or not np.all(writes[:,0]==1):
        raise ValueError('missing owner evidence')
    if case['path']=='A':
        solver=json.loads(str(z['solver_meta']))
        expected=dict(samples=4096,iterations=4,dt=.02,horizon=12,backend='jax_mppi',
                      friction=.55,fz=180.,seed=case.get('seed',1215000))
        if not all(solver.get(k)==v for k,v in expected.items()):
            raise ValueError('solver settings changed')
        if not np.all(src[:,0]==1) or not np.all(np.diff(writes[:,2:7],axis=0)>=0):
            raise ValueError('bad A counters')
        if not np.array_equal(src[:,1],np.arange(1,len(src)+1)):
            raise ValueError('incomplete control call audit')
        if not stats['fault'] and stats['submits']==0:
            raise ValueError('A did not submit')
        ids=src[:,3]
        force=writes[:,1]==0
        if np.any(ids>writes[:,5]) or np.any(src[:,4]>np.arange(len(src))):
            raise ValueError('invalid solver time order')
        stats.update(scorer=solver['scorer'],receives=int(writes[-1,6]),
                     reused=int((force & (src[:,4]>=0)&(src[:,4]<np.arange(len(src)))).sum()),
                     uncommitted_force=int((force & (src[:,4]<0)).sum()))
    else:
        if not stats['solo']:
            raise ValueError('unproven non-MPPI ownership')
        stats.update(scorer='',receives=0,reused=0,uncommitted_force=0)
        if not case.get('r_home'):
            trace=z['trace']
            mask=writes[:,1]==0
            leg=np.arange(12).reshape(3,4).T.ravel()
            if trace.shape!=(len(src),39) or not np.isfinite(trace).all() or not np.allclose(
                    trace[mask,15:27][:,leg],writes[mask,7:],atol=1e-6,rtol=1e-6):
                raise ValueError('torque mismatch')
            if case['path'] in ('C','D0','B'):
                n=min(case.get('n',350),len(src))
                u=z['rows'][:n,56:59]*np.array(case.get('scales',[1.,1.,1.]))
                if not np.allclose(trace[:n,:3],u,atol=1e-9,rtol=0):
                    raise ValueError('external command changed')
                if not np.array_equal(trace[1:n:2,27:],trace[:n-1:2,27:]):
                    raise ValueError('odd tick re-inference')


def extract(file,case,lane,sha,freeze,ref,registered=None):
    d=score(file,case)
    group=case['group']
    k=d['ticks']
    with np.load(file,allow_pickle=False) as z:
        if str(z['freeze'])!=freeze['id'] or str(z['plan_hash'])!=sha:
            raise ValueError('incompatible freeze')
        if bool(z['boot'])!=(lane in freeze['boot']):
            raise ValueError('startup mismatch')
        rows=z['rows']
        base=np.r_[rows[0,1:56],z['arm0'],z['stand'],z['mu']]
        if group!='R':
            if z['history0'].shape!=(237,) or z['history0'].any():
                raise ValueError('nonzero CTS history')
            if z['knee_z'].shape!=(k+1,4):
                raise ValueError('missing knee observations')
            if case.get('pose')=='capture':
                ref={key:z['capture_'+key] for key in ('joints','feet','rpy','body')}
            if not np.array_equal(measured_stop(rows,ref),rows[:,9]):
                raise ValueError('physical Stand mismatch')
        for column,shape in [('elapsed_ms',(k,)),('timing',(k,4))]:
            value=z[column]
            if value.shape!=shape or not np.isfinite(value).all() or (value<0).any():
                raise ValueError('timing '+column)
        if group=='F' and (len(z['pos'])!=k//4+1 or len(z['quat'])!=k//4+1):
            raise ValueError('missing film data')
        check_force(z,case,d)
        d.update(group=group,lane=lane,tag=case['name'].split('-')[0],n=case.get('n',350),
                 seed=case.get('seed',''),mu=case.get('mu',1.),domain=case.get('domain',''),
                 prepared_mp=int(z['prep'][3]),setup_s=float(z['setup_seconds']),
                 command_boot=bool(z['boot']),floor_ready=bool(rows[0,9]))
    d['quality']=d['physical'] and d['home'] and d['legacy']
    d['task_pass']=d['quality'] if d['path']=='A' else d['strict']
    if lane in freeze['boot']:
        d['task_pass']=d['task_pass'] and d['independent']
    extra=None
    if group in ('H','P','X'):
        extra=variation(file,registered)
        d['task_pass']=bool(d['task_pass'] and extra['variation_ok'])
        if not extra['variation_ok']: d['reason']+=' variation'
    elif group in ('T','flip'):
        s,_,_=transition(file,registered)
        d.update(transition_physical=s['physical'],track_windows=s['tracking'],
                 stop50=s['stop_stand50'],reason=s['reason'])
        d['quality']=s['physical'] and s['tracking']
        d['task_pass']=d['quality'] if d['path']=='A' else bool(s['combined'] and d['independent'])
    elif group=='R':
        s=score_regression(file)
        d['quality']=s.get('pass')
        d['task_pass']=None if s.get('pass') is None else bool(s['pass'] and d['independent'])
        d['reason']='see R tables'
    d['sha256']=fingerprint(file)
    return d,base,extra


def pairing(c):
    a=c['name'].split('-')
    a.remove(c['path'])
    return '-'.join(a)


def audit(root,out,partial=False):
    freeze,queue=verify_registry(root)
    out.mkdir(exist_ok=True,parents=True)
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref={k:z[k] for k in ('joints','feet','rpy','body')}
    missing=[]
    errors=[]
    paired=defaultdict(dict)
    observations=[]
    stats=[]
    expected=Counter()
    for name,(case,lane,sha) in queue.items():
        f=root/'results'/(name+'.npz')
        expected[case['group'],case['path']]+=1
        if not f.is_file():
            missing.append(dict(name=name,group=case['group'],path=case['path']))
            continue
        try:
            row,base,domain=extract(f,case,lane,sha,freeze,ref)
        except (ValueError,KeyError,IndexError,TypeError,OSError,AssertionError,BadZipFile) as exc:
            errors.append(dict(name=name,group=case['group'],path=case['path'],error=str(exc)))
            continue
        if domain:
            observations.append(domain)
        stats.append(row)
        paired[pairing(case)][case['path']]=(row,base)
    comparisons=[]
    for key,items in paired.items():
        if len(items)<2:
            continue
        samples=np.array([base for d,base in items.values()])
        e=float(abs(samples-samples[0]).max())
        comparisons.append(dict(condition=key,paths=' '.join(sorted(items)),count=len(items),max_start_err=e))
        if e:
            for d,_ in items.values():
                d['unmatched']=True
    summary=[]
    for (group,path),n in sorted(expected.items()):
        data=[r for r in stats if r['group']==group and r['path']==path]
        passed=sum(bool(d['task_pass']) for d in data)
        undecided=sum(d['task_pass'] is None for d in data)
        summary.append(dict(group=group,path=path,planned=n,records=len(data),passed=passed,
            failed=len(data)-passed-undecided,undecided=undecided,
            missing=sum(d['group']==group and d['path']==path for d in missing),
            invalid=sum(d['group']==group and d['path']==path for d in errors),
            stopped_early=sum(bool(d['fault']) for d in data),home=sum(d['home'] for d in data),
            unmatched=sum(bool(d.get('unmatched')) for d in data),
            no_solver=sum(d['solo'] for d in data),independent=sum(d['independent'] for d in data)))
    for filename,rows in [('trials',stats),('summary',summary),('missing',missing),('invalid',errors),
                          ('paired',comparisons),('domains',observations)]:
        write_table(out/(filename+'.csv'),rows)
    print('registered',len(queue),'audited',len(stats),'missing',len(missing),'invalid',len(errors),
          'paired',len(comparisons),'different starts',sum(r['max_start_err']>0 for r in comparisons))
    if errors:
        print(errors[:3])
    if errors or (missing and not partial):
        raise SystemExit(2)
    return stats,summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    audit(args.root,args.out or args.root/'audit',args.partial)
