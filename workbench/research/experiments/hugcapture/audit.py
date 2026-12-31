"""Final independent risk gate on a coprime grid and sub-ring checks at the aim."""
import json
from pathlib import Path
import numpy as np
from .data import OUT, OLD, read, write, features, LIB, placements
from .risk import arrays, margin, uncertain, radii
from .refine import pressure
from .evaluate import metrics

def fallback(x,xy,t):
    # Unresolved collision/hold modes in close configurations. Do not certify by FK.
    return (xy[:,0,0,None]>-130)|uncertain(margin(x,xy),t)|pressure(x,xy)


def prepare():
    from elesim_pilot.reconstruction.hug import HugModel
    model=HugModel(Path('payload/data/policies/hug-d100'))
    raw=model.sample_triangle(19)
    rows=[]
    seen=set()
    for r in model.solve_many([p['xy_mm'] for p in raw]):
        if not r:continue
        key=tuple(np.rint(np.array(r['weights'])*19).astype(int))
        if max(key)==19 or key in seen:continue
        seen.add(key)
        rows.append(dict(r,rank=0,point=len(rows)+1))
    rng=np.random.default_rng(491)
    centers=np.array([r['xy_mm'] for r in rows])
    picks=[]
    for region in [centers[:,0]<-130,(centers[:,0]>=-130)&(centers[:,1]>=200),centers[:,1]<200]:
        picks.extend(rng.choice(np.flatnonzero(region),8,replace=False).tolist())
    assert len(set(picks))==24
    rows=[rows[i] for i in picks]
    cmd=[model.commands(r) for r in rows]
    xy=arrays(rows)
    x=np.stack([features(LIB,c,z) for c,z in zip(cmd,xy)])
    frozen=json.loads((OUT/'frozen.json').read_text())
    t=frozen['threshold']
    spec=dict(query=fallback(x,xy,t).tolist(),pred=(margin(x,xy).min(-1)<=t).tolist())
    (OUT/'gate.json').write_text(json.dumps(spec))
    primary,paths=read(OUT/'dense')
    idx=frozen['targets']['30']
    aim=primary[idx]
    extra=[]
    for radius in (1,2,3.5,5,7.5,10,12.5,15,17.5,20,25,30):
        for angle in np.arange(16)*22.5+11.25:
            a=np.deg2rad(angle)
            delta=radius*np.array([np.cos(a),np.sin(a)])
            extra.append(dict(aim,angle_deg=angle,radius_mm=radius,shape='ring',
                              actual_xy_mm=(aim['xy_mm']+delta).tolist()))
    for r in [5,10,15,20,30]:
        for sign in [[1,1],[1,-1],[-1,1],[-1,-1]]:
            delta=np.array(sign)*r
            extra.append(dict(aim,angle_deg=float(np.rad2deg(np.arctan2(*delta[::-1]))%360),
                              radius_mm=float(np.linalg.norm(delta)),shape='corner',half=r,
                              actual_xy_mm=(aim['xy_mm']+delta).tolist()))
    folder=OUT/'audit'
    write(folder,rows+[aim],model.meta,np.stack(cmd+[paths[idx]]))
    (folder/'extra.json').write_text(json.dumps(extra))
    (folder/'sparse').touch()
    print(len(extra),np.sum(spec['query']))


def evaluate():
    from .export import save
    folder=OUT/'audit'
    rows,cmd=read(folder)
    expected,_=placements(rows[:-1])
    extra=json.loads((folder/'extra.json').read_text())
    with (folder/'run.log').open() as fp:
        actual,=[json.loads(s[7:]) for s in fp if s.startswith('RESULT ')]
    for a,r in zip(expected+extra,actual,strict=True):
        assert all(a[k]==r[k] for k in a) and r['placement_error_mm']<.001
        if r['reason']=='success':
            assert r['grasp'] and r['hold_s']>=5 and r['slip_mm']<=10 and r['clearance_mm']>=20
            assert r['contact_fraction']>=.8 and not r['joint_fault']
    spec=json.loads((OUT/'gate.json').read_text())
    mask=np.array(spec['query'])
    pred=np.array(spec['pred'])
    truth=np.array([a['reason']!='success' for a in actual[:len(expected)]]).reshape(pred.shape)
    stats=dict(raw=metrics(pred,truth),mixed=metrics(np.where(mask,truth,pred),truth),
               queries=int(mask.sum()),groups=truth.sum(1).tolist())
    print(stats)
    (OUT/'gate_scores.json').write_text(json.dumps(stats,indent=2))
    save('audit.csv',actual[:len(expected)])
    more=actual[len(expected):]
    save('aim_extra.csv',[dict(half=0,**{k:v for k,v in r.items() if k!='half'})|{'half':r.get('half',0)} for r in more])
    print('misses',[(r['shape'],r['radius_mm'],r['angle_deg'],r['reason']) for r in more if r['reason']!='success'])
