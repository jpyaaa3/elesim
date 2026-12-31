"""Recompute measured D100 residual failures, compare exact prefixes and entry geometry."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_repair_pivot import first, read, summarize, write_csv
from .go2_measured_pivot_pairs import first_difference
from .go2_robust_acceptance_registry import require
from .go2_robust_acceptance_trials import stand_window
from ..experiments import go2_repair_pivot_control as control
from ..experiments.go2_repair_pivot import EXPECTED, measured_entry
from ..experiments.go2_robust_integration import MEASURED
from ..experiments.go2_robust_pivot import GROUPS, schedule


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def stand_from(snapshot):
    ref={key:snapshot['stand_'+key] for key in ('joints','rpy','body')}
    return dict(ref,feet=snapshot['stand_feet_body'])


def motion(a,i,j):
    if i<0 or j<=i or j>=len(a['rpy']):
        return None
    w=a['requested'][i:j].mean()
    if abs(w)<1.e-9:
        return None
    theta=np.unwrap(np.deg2rad(a['rpy'][i:j+1,2]))
    return float((theta[-1]-theta[0])*1.e4/((j-i)*w))


def match(a,b):
    """Strictly require common inputs, loaded entry, release and state at first change."""
    for key in ('seed','path','motion','rng','warm_start','mu','preload','first','release','begin'):
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    force=first(a['kind']=='force')
    require(force is not None and first(b['kind']=='force')==force,'changed input to MPPI')
    changed=first_difference(a['out'],b['out'])
    n=min(len(a['out']),len(b['out']))
    end=n if changed is None else changed
    require(end>=force,'changed before first physical MPPI effort')
    for key in ('kind','writer','requested','yaw_target','phase','home_request'):
        limit=end+int(key in ('requested','home_request'))
        np.testing.assert_array_equal(a[key][:limit],b[key][:limit],err_msg=key)
    for key in ('q','dq','feet','loads','pos','rpy','vel','omega','stand'):
        np.testing.assert_array_equal(a[key][:end+1],b[key][:end+1],err_msg=key)
    state=[first_difference(a[k],b[k]) for k in ('q','dq','feet','loads','pos','rpy')]
    return dict(first_effort=force,changed=changed,
                first_state=min((v for v in state if v is not None),default=None))


def residual_issues(a):
    """Identify physical failure times, separating a normal Stand handoff."""
    start,stop=int(a['first']),int(a['tail'])
    k=len(a['out'])
    events=[]
    for key,mask in (('tilt',(abs(a['rpy'][:,:2])>10.).any(1)),
                     ('recovery',a['recovery']),('solver_cost',a['no_finite']>0)):
        i=first(mask)
        if i is not None:
            events.append((i,key))
    if int(a['blocked'])>=0:
        events.append((int(a['blocked']),'blocked'))
    if str(a['fault']):
        events.append((k,str(a['fault'])))
    if start<0 or stop<=start+100 or k!=stop+220:
        return sorted(events+[(k,'incomplete')])
    ratio=motion(a,start+100,stop)
    if ratio is None or not 90.<=ratio<=110.:
        events.append((stop,'residual_tracking'))
    delta=a['pos'][stop:,:2]-a['pos'][stop,:2]
    over=first(np.linalg.norm(delta,axis=1)>.01)
    if over is not None:
        events.append((stop+over,'brake_center'))
    _,missed=stand_window(a['stand'][stop+1:],stop)
    events.extend(missed)
    if abs(np.deg2rad(a['rpy'][-1,2]+18.16))>.085:
        events.append((k,'final_yaw'))
    return sorted(events)


def ownership(a):
    start,stop,k=int(a['first']),int(a['tail']),len(a['out'])
    require(all(a[name].shape==(k,) for name in ('writer','kind','source_tick','accepted_count',
                'no_finite','submits','yaw_target','requested','home_request','shaped')),
            'invalid owner or solver log')
    if start<0 or stop<start+101:
        return False
    effort=(a['kind']=='force')
    source=a['source_tick'][effort]
    require((a['writer'][start:stop]=='MPC').all() and
            (a['home_request'][start:stop]=='brake').all() and
            np.allclose(a['yaw_target'][start:stop],a['requested'][start:stop],rtol=0.,atol=1.e-10)
            and not effort[:start].any() and effort[start+100:stop].all(),
            'residual not owned by MPC or changed command')
    require(np.all((0<=source)&(source<=np.flatnonzero(effort))) and
            (a['writer'][effort]=='MPC').all() and np.all(a['accepted_count'][effort]>0),
            'motor action without a valid solution')
    # Once a supported landing starts it must use the same hardware-limited
    # path through the final zero command. No new turn may be introduced.
    back=first(a['writer'][stop:]=='Home')
    if back is not None:
        j=stop+back
        require((a['loads'][j]>5.).all() and (a['confirmed'][j]).all() and
                a['pose'][j]=='to_stand' and a['kind'][j]=='position',
                'unsupported loaded return')
    require((a['requested'][stop:]==0.).all(),'rotation was re-requested')
    return bool(a['submits'][-1]==a['accepted_count'][-1]>0 and a['no_finite'][-1]==0)


def damping_evidence(a):
    """Independently bound every active auxiliary term and reconstruct its force."""
    missing=dict(damper_first=None,damper_count=0,damper_nm=None,damper_n=None)
    if 'pivot_damping' not in a:
        require(json.loads(str(a['pins'])).get('strategy') not in ('damped','angular'),'missing damping log')
        return missing
    log=a['pivot_damping']
    require(log.ndim==2 and log.shape[1]==30 and np.isfinite(log).all(),'damper schema')
    if not len(log):
        require(int(a['tail'])<0 or str(a['path'])!='handoff','no damping during full brake')
        return missing
    k=log[:,0].astype(int)
    require(np.array_equal(k,log[:,0]) and np.all(np.diff(k)>0) and k[0]>=int(a['first'])
            and k[-1]<len(a['out']) and (a['writer'][k]=='MPC').all()
            and (a['kind'][k]=='force').all() and not np.any(a['recovery'][k]),'wrong damper clock')
    f,weight,v,e=log[:,1],log[:,2:6],log[:,6:8],log[:,8:10]
    if 'vel' in a:
        np.testing.assert_allclose(v,a['vel'][k,:2],atol=5.e-6,rtol=0.)
    force=log[:,10:18].reshape(-1,4,2)
    tau=log[:,18:].reshape(-1,4,3)
    active=weight>0.
    limit=a['confirmed'][k]*a['shares'][k]*np.maximum(0.,a['observed'][k]-5.)
    require(np.all((0.<f)&(f<=1.)) and (weight>=0.).all() and (weight<=limit+1.e-7).all()
            and (active.sum(1)>=2).all() and not np.any(tau[~active])
            and abs(tau).max()<=2.5+1.e-12,'unloaded support or motor budget')
    # The spring is anchored on the first zero request, never a future body pose.
    t=int(a['tail'])
    shift=np.zeros_like(e)
    if t>=0:
        used=k>=t
        shift[used]=a['pos'][k[used],:2]-a['pos'][t,:2]
    np.testing.assert_allclose(e,shift,atol=5.e-6,rtol=0)
    cmd=230.*v+1250.*e
    ratio=np.minimum(.12/np.maximum(np.linalg.norm(cmd,axis=1),1.e-9),
                     1./np.maximum(weight.sum(1),1.))
    np.testing.assert_allclose(force,weight[:,:,None]*(cmd*(ratio*f)[:,None])[:,None,:],
                               atol=1.e-10,rtol=0.)
    return dict(damper_first=int(k[0]),damper_count=len(k),damper_nm=float(abs(tau).max()),
                damper_n=float(np.linalg.norm(force.sum(1),axis=1).max()))


def revoked_channels(a,ref):
    """Report the first sensor which leaves Stand after initial success."""
    t=int(a['tail'])
    blank=dict(revoked_tick=None,revoked_causes='',revoked_speed=None,revoked_omega=None,
               revoked_min_load=None,revoked_foot_mm=None,peak_omega_after_stand=None)
    if t<0:
        return blank
    ready=a['stand'][t+1:]
    index=first(ready)
    if index is None:
        return blank
    w=np.linalg.norm(a['omega'],axis=1)
    blank['peak_omega_after_stand']=float(np.max(w[t+1+index:]))
    miss=first(np.maximum.accumulate(ready)&~ready)
    if miss is None:
        return blank
    k=t+miss+1
    rpy=np.deg2rad(a['rpy'][k])
    local=Rotation.from_euler('xyz',rpy).inv().apply(a['feet'][k]-a['pos'][k])
    xy=1.e3*np.linalg.norm(local[:,:2]-ref['feet'][:,:2],axis=1).max()
    speed=np.linalg.norm(a['vel'][k])
    bad=dict(load=a['loads'][k].min()<=5.,foot_level=np.ptp(a['feet'][k,:,2])>=.01,
             tilt=abs(rpy[:2]).max()>.06,speed=speed>=.02,omega=w[k]>=.08,
             joints=abs(a['q'][k]-ref['joints']).max()>np.deg2rad(3),footprint=xy>10.,
             height=abs(a['pos'][k,2]-ref['body'][2])>.01,
             angle=abs(rpy[:2]-ref['rpy'][:2]).max()>np.deg2rad(1.))
    require(any(bad.values()),'unexplained loss of Stand')
    return dict(blank,revoked_tick=k,revoked_causes=' '.join(c for c in bad if bad[c]),
                revoked_speed=speed,revoked_omega=w[k],revoked_min_load=a['loads'][k].min(),
                revoked_foot_mm=xy)


def score(path,initial,spec,base,source=None):
    from .go2_robust_acceptance_special import pivot
    group,seed,n,mu=spec
    a=read(path,initial)
    pins=json.loads(str(a['pins']))
    require(all(pins[name]==digest for name,digest in EXPECTED.items()),'fixture or solver changed')
    if source is not None:
        for name in ('go2_robust_pivot.py','go2_repair_pivot_cancel.py','go2_repair_pivot_residual.py',
                     'go2_repair_pivot.py','go2_repair_pivot_control.py','go2_compound_finish.py',
                     'go2_repair_finish.py'):
            require(fingerprint(source/name)==pins[name],'changed worker source '+name)
    case=dict(seed=seed,motion=n,friction=.8*mu)
    result=pivot(path,case,initial,'handoff',stand=stand_from(initial))
    row=summarize(path,a)
    common=match(base,a) if base is not None else dict(first_effort=row['first_force'],changed=None,first_state=None)
    solution=ownership(a)
    events=residual_issues(a)
    i,j=int(a['first']),int(a['tail'])
    valid=i>=0 and j>i+100
    cut=first(abs(a['requested'][i+100:j])<.15-1.e-9) if valid else None
    split=j if cut is None else i+100+cut
    stop=None if j<0 else first(a['writer'][j:]=='Home')
    shift=None if stop is None else j+stop
    radius=1.e3*np.linalg.norm(a['pos'][j:,:2]-a['pos'][j,:2],axis=1) if j>=0 else None
    over=first(radius>10.) if radius is not None else None
    pre=radius if stop is None else radius[:stop+1]
    dist=1.e3*np.linalg.norm(a['pos'][i:j+1,:2]-a['pos'][i,:2],axis=1) if valid else None
    ready=first(a['stand'][j+1:]) if j>=0 else None
    yaw_max=first(abs(np.deg2rad(a['rpy'][j:,2]+18.16))>.085) if j>=0 else None
    return dict(condition=group,seed=seed,name=path.stem,sha256=fingerprint(path),
                friction=row['mu'],begin=row['begin'],home_rate=row['cruise_rad_s'],
                first_stop=row['release'],first_brake_mm=row['brake_mm'],first_mpc=i,
                **common,**damping_evidence(a),**revoked_channels(a,stand_from(initial)),
                steady_pct=motion(a,i+100,split) if valid else None,
                slowing_pct=motion(a,split,j),turn_pct=motion(a,i+100,j) if valid else None,
                turn_peak_mm=max(dist) if valid else None,zero=j,loaded=shift,
                release_m_s=np.linalg.norm(a['vel'][j,:2]) if j>=0 else None,
                mpc_stop_mm=None if pre is None else max(pre),
                home_stop_mm=None if stop is None else max(radius[stop:]),
                stop_mm=row['residual_stop_mm'],over_at=None if over is None else j+over,
                release_error_deg=a['rpy'][j,2]+18.16 if j>=0 else None,
                outside_at=None if yaw_max is None else j+yaw_max,
                final_deg=row['residual_error_deg'],first_ready=j+1+ready if ready is not None else None,
                stand100=row['stand100'],last_miss=row['last_stand_miss'],
                submitted=row['mpc_submits'],accepted=row['mpc_accepts'],recovery=row['recovery'],
                tilt_deg=max(row['max_roll'],row['max_pitch']),fault=row['fault'],
                first_bad_tick=events[0][0] if events else None,issues=' '.join(x[1] for x in events),
                ok=bool(solution and result['status']=='PASS' and not events))


def entry_pairs(prior,initial):
    """Recreate the second waypoint refusal from the measured controller inputs."""
    files=prior/'livepair'
    ref=measured_entry(files/'d100/entry.npz',MEASURED)
    for idx,scale in enumerate((1.,.97931,1.02445)):
        orig,new=[files/'results'/f'pivot-k7157-{idx}-{suffix}.npz' for suffix in ('original','replan')]
        a,b=[read(p,ref) for p in (orig,new)]
        require(bool(a['original_route']) and not bool(b['original_route']),'mislabeled refusal')
        np.testing.assert_array_equal(a['requested'],b['requested'][:len(a['requested'])])
        for field in ('preload','rng','warm_start','mu','motion','seed'):
            np.testing.assert_array_equal(a[field],b[field])
        np.testing.assert_allclose(a['mu'],.8*scale,rtol=0.,atol=1.e-7)
        for field in ('rng','warm_start'):
            np.testing.assert_array_equal(a[field],ref[field])
        np.testing.assert_array_equal(a['preload'],ref['leg_target'])
        i=first(a['entry_steps']>0)
        k=int(a['blocked'])
        require(i is not None and k>i and first_difference(a['out'],b['out'])==k
                and not a['home_outputs'].any(),'unexpected entry decision')
        for field in ('q','dq','feet','loads','pos','rpy','vel','omega'):
            np.testing.assert_array_equal(a[field][:k+1],b[field][:k+1])
        p=a['pos'][i]
        center=p.copy()
        center[2]=initial['stand_body'][2]
        heading=np.deg2rad(a['rpy'][i,2])
        final=Rotation.from_euler('xyz', [*initial['stand_rpy'][:2],heading])
        target=center+final.apply(initial['stand_feet_body'])

        def state(t):
            feet=a['feet'][t,:,:2]
            cop=np.average(feet,axis=0,weights=a['loads'][t])
            return feet,p[:2]+cop-a['pos'][t,:2],a['pos'][t]-p
        xy,com,offset=state(i)
        route=control.choose_route(xy,target[:,:2],heading,com,offset)
        xy,com,offset=state(k)
        plan=control.shorten_waypoint(xy,route[1:],com,offset)
        leg=route[1].leg
        require(leg==2 and plan and control.supported_step(xy,leg,route[1].xy,com,offset) is None,
                'the estimated refusal does not match the measured decision')
        original=route[1].xy-xy[leg]
        shorter=plan[0].xy-xy[leg]
        sweep=lambda delta: 1.e3*np.linalg.norm(offset+np.r_[.25*delta,0.])
        result=summarize(new,b)
        yield dict(pair=idx,mu=.8*scale,first_change=k,first_state=first_difference(a['q'],b['q']),
                   prior_load_min=a['loads'][k].min(),original_mm=1.e3*np.linalg.norm(original),
                   original_sweep_mm=sweep(original),shorter_mm=1.e3*np.linalg.norm(shorter),
                   shorter_sweep_mm=sweep(shorter),minimum_margin_mm=1.e3*min(p.margin for p in plan),
                   actual_sweep_mm=result['sweep_mm'],begin=result['begin'],turn=result['cruise_rad_s'],
                   brake_mm=result['brake_mm'],ok=result['passed'],input_sha256=MEASURED,
                   original_sha256=fingerprint(orig),replan_sha256=fingerprint(new))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('--results',type=Path)
    p.add_argument('--source',type=Path,default=Path(__file__).parents[1]/'experiments')
    p.add_argument('--cases',help='e.g. dev2:42,novel1:45,novel2:45')
    p.add_argument('--tag')
    p.add_argument('--previous',type=Path,help='prior staged batch with src and results subfolders')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if bool(args.tag)!=bool(args.results) or (args.tag and not args.tag.isalnum()):
        p.error('--results and an alphanumeric --tag go together')
    rows=[]
    path=args.prior/'d100/snapshot.npz'
    require(fingerprint(path)==EXPECTED['snapshot.npz'],'changed seed pose')
    with np.load(path,allow_pickle=False) as z:
        initial=dict(z)
    fixtures=(args.cases.split(',') if args.cases else
              [g+':'+str(s) for g,(_,_,seeds) in GROUPS.items() for s in seeds])
    for group,seed,motion_ticks,mu in schedule(fixtures):
        case=group,seed,motion_ticks,mu
        src=args.prior/'results'/f'pivot-{group}-{seed}-handoff.npz'
        base=read(src,initial)
        rows.append(score(src,initial,case,None))
        if args.previous:
            prior=args.previous
            raw=prior/'results'/f'pivot-{prior.name}_{group}-{seed}-handoff.npz'
            rows.append(score(raw,initial,case,base,prior/'src'))
            base=read(raw,initial)
        if args.tag:
            dest=args.results/f'pivot-{args.tag}_{group}-{seed}-handoff.npz'
            rows.append(score(dest,initial,case,base,args.source))
    pairs=list(entry_pairs(args.prior,initial))
    for row in rows:
        print(*(row[k] for k in ('name','turn_pct','stop_mm','final_deg','stand100','ok','issues')))
    print('legacy measured entry',sum(r['ok'] for r in pairs),'/',len(pairs))
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        write_csv(args.out/'residual.csv',rows)
        write_csv(args.out/'entry.csv',pairs)


if __name__=='__main__':
    main()
