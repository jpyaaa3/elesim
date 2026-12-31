"""Compare matched public traces, separating policy changes from changed states."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_trials import reference
from .go2_robust_hold_study import settling

from ..experiments.go2_robust_context import head, load
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_public_replicate import compare_control, ledger
from .go2_robust_public_summary import GROUPS


def nearest_offset(errors, limit=10.):
    """Smallest common body-plane translation satisfying all four XY errors, in mm.

    The projection onto an intersection of disks is the origin, a projection
    onto a single circle, or an intersection of two active circles.
    """
    d = np.asarray(errors, dtype=float)
    require(d.shape==(4,2) and np.isfinite(d).all() and limit>0, "invalid footprint")
    norm = np.linalg.norm
    if norm(d,axis=1).max() <= limit:
        return [0.,0.]
    candidates = []
    for i, x in enumerate(d):
        if norm(x)>limit:
            candidates.append(x*(1-limit/norm(x)))
        for y in d[:i]:
            distance=norm(y-x)
            if distance==0 or distance>2*limit:
                continue
            u,v=(y-x)/distance
            p=np.array([-v,u])*np.sqrt(max(0.,limit**2-distance**2/4))
            candidates.extend(((x+y)/2+p,(x+y)/2-p))
    valid=[x for x in candidates if norm(d-x,axis=1).max()<=limit+1e-10]
    return min(valid,key=norm).tolist() if valid else None


def front_transfer(rows, phases, ref):
    """Locate loss of front support relative to the first programmed swing."""
    swings=np.flatnonzero(np.char.startswith(phases.astype(str),'place_'))
    if not len(swings):
        return None
    start=int(swings[0])
    label=phases[start]
    if label not in ('place_FR','place_FL'):
        return None
    leg=int(label=='place_FR')
    leave=np.flatnonzero(phases[start:]!=label)
    stop=start+int(leave[0]) if leave.size else len(phases)
    forces=rows[:,10+leg]
    loaded=np.flatnonzero(forces[:start+1]>5)
    feet=rows[:,44:56].reshape(-1,4,3)
    pair=feet[:,0]-feet[:,1]
    local=Rotation.from_euler('xyz',rows[:,4:7],degrees=True).inv().apply(pair)
    width=1000*(local[:,1]-(ref['feet'][0,1]-ref['feet'][1,1]))
    return dict(leg=str(label[6:]),start=start,stop=stop,
                last_load=int(loaded[-1]) if len(loaded) else None,
                lift_mm=float(1000*(feet[start,leg,2]-np.median(feet[start,:,2]))),
                peak_load_N=float(forces[start:stop+1].max()),
                width_error_mm={str(t):float(width[t]) for t in (0,24,start,stop,121) if t<len(rows)})


def deadline(z, case, stand):
    rows, n = z['rows'],case['n']
    ref = reference(z,case,stand)
    result = settling(rows,n,ref)
    result['front_transfer']=front_transfer(rows[n:],z['robust_phase'][n:],ref)
    if not result['complete']:
        return result
    state = rows[n+121]
    pos = state[44:56].reshape(4,3)-state[1:4]
    local = Rotation.from_euler('xyz',state[4:7],degrees=True).inv().apply(pos)
    errors = 1000*(local-ref['feet'])[:,:2]
    result.update(foot_errors_mm=errors.tolist(),body_plane_shift_mm=nearest_offset(errors),
                  phase=str(z['robust_phase'][n+120]))
    return result


def decisions(options, own, alternate):
    """Replay both actors at each observation of this one trajectory."""
    flips = []
    for event in options:
        tick, channel, selected = map(int, event[:3])
        features = event[7:]
        row = head(channel, features)
        score = own[row] @ features
        require(event[4] == 1 and event[2] == (score > 0)
                and abs(score-event[3]) < 1e-10, "not a deterministic actor replay")
        other = alternate[row] @ features
        if (other > 0) != selected:
            flips.append(dict(tick=tick, channel=channel, selected=selected,
                              gap=float(score), other=float(other)))
    return flips


def collect(root, group, index):
    folder = root/GROUPS[group][index]
    plan = folder/'plans'/(folder.name+'.json')
    conditions = read(plan)
    audit = folder/'checks'/('domains.json' if index else 'assessment.json')
    records = read(audit)['rows']
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    by_key = {}
    for c in conditions:
        actor = Path(c['robust']['path']).name
        model = folder/'plans'/actor
        role = 'off' if c.get('ablate')=='off' else read(root/model.stem/'checks/training.json')['role'].split('-')[0]
        key = c['condition'], role
        if index:
            a, = [r['scores'][role] for r in records if r['condition']==key[0]]
            m, passed = a['motion'], a['passed']
        else:
            a, = [r for r in records if r['condition']==c['name'].split('-')[1]
                  and r['role'].split('-')[0]==role]
            m, passed = a, a['status']=='PASS'
        path = checked_path(folder,'results/'+c['name']+'.npz',a['sha256'])
        with np.load(path,allow_pickle=False) as z:
            require(str(z['plan_hash'])==fingerprint(plan) and
                    str(z['rl_checkpoint'])==c['robust']['sha256'], 'changed trial')
            diag=deadline(z,c,stand)
        w, _, updates = load(model,c['robust']['sha256'])
        require(key not in by_key and updates==2, 'duplicate condition or wrong update')
        fixed = {k:v for k,v in c.items() if k not in ('name','robust')}
        score = dict(settling=diag, passed=passed, reason=m['reason'], hold=m.get('final_hold'),
                     fault=m['fault'], digest=a['sha256'])
        by_key[key] = fixed, path, w, score
    require(len(by_key)==(6,7,2,5)[index]*3, 'missing development traces')
    return by_key


def analyze(root,index):
    old, new = [collect(root,g,index) for g in ('aligned','brake-first')]
    require(old.keys()==new.keys(),'changed comparison roster')
    result = []
    for key,(fixed,source,w,a) in old.items():
        c,target,v,b = new[key]
        require(c==fixed,'unmatched conditions')
        with np.load(source,allow_pickle=False) as x,np.load(target,allow_pickle=False) as y:
            row = dict(condition=key[0],role=key[1],walk_first=a,brake_first=b,release=c['n'])
            if key[1]=='off':
                compare_control(x,y)
            else:
                effect = contrast(y,x,role='off',shared_weights=False)
                forward = decisions(x['rl_options'],w,v)
                reverse = decisions(y['rl_options'],v,w)
                t = effect['first_write']
                if t is not None:
                    require(forward and reverse and forward[0]['tick']==reverse[0]['tick']<=t
                            and effect['next_tick'],'motor change without earlier decision')
                row.update(effect=effect,walk_trace_flips=forward,brake_trace_flips=reverse)
            result.append(row)
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('index',type=int,choices=range(4))
    args=cli.parse_args()
    stats=[s for g in ('aligned','brake-first') for s in ledger(args.root,g).values()]
    for field in ('initialization','architecture','steps','seed','updates'):
        require(len({s[field] for s in stats})==1,'unmatched '+field)
    rows=analyze(args.root,args.index)
    (args.root/'checks'/f'order-effect-{args.index}.json').write_text(
        json.dumps(rows,allow_nan=False,indent=2)+'\n')
    for row in rows:
        if row['role']!='off':
            print(row['condition'],row['role'],row['walk_first']['passed'],row['brake_first']['passed'],
                  row['effect']['first_write'],row['release'],row['brake_first']['reason'])
