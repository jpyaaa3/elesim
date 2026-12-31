"""Pre-landing balancing action. Paired against all 80 public XC development trials."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_brake_recheck import parents,RobustControl,observed_outputs
from .go2_robust_acceptance_registry import checked_path,require,read,fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_support_probe import verify_force
from .go2_robust_stable_trials import score
from ..experiments.go2_robust_control import LEG_ORDER
from ..experiments.go2_robust_decel_balance import BalancePolicy,proposal


def sources(root,job):
    for c,path,actor,r in parents(root):
        if int(r['job'][-1])-1 not in (int(job[-1])-1,int(job[-1])+3):
            continue
        require(c['boot'] and c['split']=='development' and 'ablate' not in c
                and c['guarded_landing'] and actor.stem==r['actor'],'unexpected cohort')
        yield dict(c,name=path.parents[1].name+'-'+c['name']),path,r


def requests(z,n):
    obs,clock=z['robust_feedback'],z['rl_clock'][:,1]
    phases=z['robust_phase']
    for k in range(n+12+n%2,min(n+24,len(obs)),2):
        if phases[k]!='decel':
            continue
        v=proposal(k,k-n,obs[k],obs[k-1],clock[k],clock[k-1])
        if v is None:
            continue
        delta,force,torque,demand=v
        verify_force(obs[k],obs[k-1],k-clock[k],'transfer',delta[LEG_ORDER]*20/90,force,torque)
        yield k,delta,force,torque,float(torque@demand/(demand@demand))


def replay(z,case,actor,stand):
    spec=dict(case['robust'],path=str(actor))
    ctrl=RobustControl(spec,stand['feet'])
    ctrl.actor=BalancePolicy(spec)
    est=observed_outputs(z,ctrl,'context')
    for field in ('rl_options','robust_targets','robust_policy_raw','decel_balance'):
        np.testing.assert_allclose(est[field],z[field],atol=1.e-9,rtol=1.e-9)
    for field in ('rl_index','rl_clock'):
        np.testing.assert_array_equal(est[field],z[field])
    expected=list(requests(z,case['n']))
    for (k,d,f,m,_),row in zip(expected,z['decel_balance'],strict=True):
        np.testing.assert_allclose(row,np.r_[k,d,f.ravel(),m],atol=1.e-9,rtol=0)
    return [k for k,*_ in expected]


def audit(folder,dry):
    pairs=list(sources(folder.parent,folder.name))
    plan=folder/'plans'/(folder.name+'.json')
    require(read(plan)==[c for c,_,_ in pairs] and pairs,'wrong cases')
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    rows=[]
    for c,old,r in pairs:
        actor=checked_path(folder,'plans/'+r['actor']+'.npz',c['robust']['sha256'])
        with np.load(old,allow_pickle=False) as prev:
            a=dict(prev)
        n=c['n']
        preview=list(requests(a,n))
        row=dict(name=c['name'],passed_before=r['passed'],prior=r['sha'],
                 opportunities=[k-n for k,*_ in preview],projection=[x[-1] for x in preview])
        if not dry:
            file=folder/'results'/(c['name']+'.npz')
            with np.load(file,allow_pickle=False) as data:
                z=dict(data)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(plan)
                    and str(z['rl_checkpoint'])==fingerprint(actor),'unregistered replay')
            active=replay(z,c,actor,stand)
            effect=contrast(a,z,role='decel_balance')
            first=effect['first_write']
            if first is None:
                np.testing.assert_array_equal(a['rows'],z['rows'])
            else:
                require(active and preview and preview[0][0]==active[0]<=first<n+24
                        and effect['next_tick'],'unexplained action')
                for key in ('rows','rl_clock','robust_feedback','rl_sensors','robust_phase'):
                    np.testing.assert_array_equal(a[key][:first+1],z[key][:first+1])
                np.testing.assert_array_equal(a['robust_targets'][first,26:38],z['robust_targets'][first,26:38])
                require(effect['load_changed'],'missing load response')
            row.update(active=active,effect=effect,after=score(file,c,z,stand),
                       tilt_before=np.max(abs(a['rows'][n:,4:6]),axis=0).tolist(),
                       tilt_after=np.max(abs(z['rows'][n:,4:6]),axis=0).tolist())
        rows.append(row)
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    rows=audit(args.folder,args.preview)
    path=args.folder/'checks'/('preview.json' if args.preview else 'balance.json')
    path.write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    print(len(rows),sum(r['passed_before'] for r in rows),sum(bool(r['opportunities']) for r in rows))
