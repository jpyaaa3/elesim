"""Reconstruct upper assembly reactions from public physical timelines only."""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_deadline_transfer_pairs import contents, require, source
from .go2_gen2_deadline_payload_hull import reaction, _verify_inertia
from .go2_wrench_map_ground import phases
from .go2_gen2_impact_readback import verify_trace


def split(key):
    return {'WQ':0,'SE':0,'AQ':0,'DE':0,'WE':1,'DQ':1,'SQ':2,'AE':2,'W':3}[key]


def screens(base):
    for sid in (1,2):
        p=base/f'v2-control1206{sid}0/scores.json'
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        require(any(s.split()[0]==digest and s.endswith('/scores.json')
                    for s in (p.parent/'review.ok').read_text().splitlines()),'wrong score input')
        data=json.loads(p.read_text())
        require(data['public'] and not data['sealed'],'not public')
        for _,r in sorted(data['records']['parent'].items()):
            with source(base/'v2-raw1206',r) as z:
                yield 'screen',r['evidence']['hash'],z


def captures(base):
    yield from screens(base)
    for task in ['pair1017'+mode+name for mode in 'gh' for name in ('floor','load','abrupt','hit')]+[
            'mix974climb','mix974undulation']:
        path=base/('jobs-'+task)/'optimized/work/trials'
        receipt=json.loads((path/'receipt.json').read_text())
        require(receipt['accepted'] is True,'uncertified collection')
        for name,pin in sorted(receipt['files'].items()):
            require(Path(name).name==name and name.endswith('.npz'),'unsafe receipt')
            with np.load(BytesIO(contents(path/'results'/name,pin)),allow_pickle=False) as z:
                yield task,pin,z


def pose(z):
    x=z['held_samples'].astype(float)
    names=z['links'].tolist()
    n=len(names)
    k=int(-z['held_ticks'][0])
    require(x.shape==(len(z['rows'])+k,14+7*n) and np.array_equal(z['held_ticks'],np.arange(len(x))-k),'pose clock')
    xyz=x[:,14:14+3*n].reshape(len(x),n,3)
    q=x[:,14+3*n:].reshape(len(x),n,4)
    require(np.allclose(np.linalg.norm(q,axis=2),1.,atol=1e-5),'invalid orientation')
    def get(name):
        j=names.index(name)
        return xyz[:,j],Rotation.from_quat(q[:,j][:,[1,2,3,0]])
    base,body=get('base')
    position=z['terrain_world'][:,0] if 'terrain_world' in z else z['rows'][:,1:4]
    require(np.allclose(base[k:],position,atol=1e-6)
            and np.allclose(body[k:].as_euler('xyz',degrees=True),z['rows'][:,4:7],atol=.002),'base mismatch')
    return base,body,get,k


def upper(z,case,ticks,stride):
    """Net gravitational and inertial load. No exogenous arm contact or push."""
    _verify_inertia(case['gen2_carry'],z)
    base,body,get,k=pose(z)
    names=z['links'].tolist()
    ids=[names.index(name) for name in ('plate','housing','wedge',*(f'node{i}' for i in range(10)),
             'gripper_base','gripper_claw_left','gripper_claw_right','camera')]
    m,c,J=z['g2_mass'].astype(float),z['held_centers'],z['held_tensors']
    obj=case['gen2_carry']['expected']['payload']
    require(abs(sum(m[ids])-4.5-obj['mass_kg'])<1.e-5,'unexpected upper mass')
    require(not z['g2_applied'].size and not z['domain_force'].size,'external force')
    total=np.zeros((len(ticks),6))
    gravity=np.zeros_like(total)
    ix=ticks+k
    for j in ids:
        p,r=get(names[j])
        com=p+r.apply(c[j])
        total+=reaction(base,body,com,r,m[j],J[j],ix,stride)
        f=np.tile([0.,0.,-9.81*m[j]],(len(ix),1))
        gravity[:,:3]+=f
        gravity[:,3:]+=np.cross(com[ix]-base[ix],f)
    gravity=np.column_stack([body[ix].inv().apply(b) for b in np.split(gravity,2,axis=1)])
    grip,rot=get('gripper_base')
    load=reaction(base,body,grip+rot.apply(obj['center_m']),rot,obj['mass_kg'],
                  np.asarray(obj['inertia_kg_m2']),ix,stride)
    return total,gravity,load


def actual_hit(z,c):
    n=len(z['write'])
    verify_trace(c['gen2_impacts'],z,n,planned_ticks=c['n']+c['tail'])
    rows=json.loads(str(z['g2_wrench']))
    if not rows:
        return []
    base,body,_,k=pose(z)
    ix=k+np.array([r['tick'] for r in rows])
    force=np.array([r['force_world_n'] for r in rows])
    torque=np.cross(np.array([r['point_world_m'] for r in rows])-base[ix],force)
    inv=body[ix].inv()
    return np.column_stack((inv.apply(force),inv.apply(torque))).tolist()


def extract(base,dest):
    chunks=[]
    runs=[]
    for name,pin,z in captures(base):
        c=json.loads(str(z['case']))
        require(c['split'] in ('surface_transport','train','screen'),'unregistered set')
        x=z['rows']
        obs=dict(task=name,sha256=pin,name=c['name'],key=c['key'],length=len(x),fault=str(z['fault']),
                 mass=c['gen2_carry']['expected']['payload']['mass_kg'],terrain=c.get('gen2_terrain'))
        idx=len(runs)
        runs.append(obs)
        if c.get('gen2_impacts'):
            if name.startswith('mix974'):
                obs['excluded']='paired terrain instrumentation and duplicate replay'
                continue
            obs['incident']=actual_hit(z,c)
            continue
        end=min(len(x)-1,int(z['domain_contacts'][0,0]) if z['domain_contacts'].size else len(x)-1)
        ticks=np.arange(2,end-1)
        obs['used']=len(ticks)
        if not len(ticks):
            continue
        w,g,p=upper(z,c,ticks,1)
        coarse=upper(z,c,ticks,2)[0]
        stage=phases(dict(c,switch=c.get('switch',[])),len(x))[ticks]
        chunks.append(dict(wrench=w,gravity=g,payload=p,coarse=coarse,phase=stage,tick=ticks,
                           split=np.full(len(ticks),split(c['key'])),run=np.full(len(ticks),idx),
                           key=np.repeat(c['key'],len(ticks)),tilt=abs(x[ticks,4:6]).max(1)))
    (dest/'runs.json').write_text(json.dumps(runs,indent=2,allow_nan=False))
    np.savez_compressed(dest/'moving.npz',**{k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]})


def impacts(base,dest):
    from .go2_wrench_map_impacts import sample_impacts
    blocks=[]
    for i,(_,pin,z) in enumerate(screens(base)):
        c=json.loads(str(z['case']))
        for j,k in enumerate((50,125)):
            d=sample_impacts(z,seed=125500+i*2+j,start_tick=k,directions=12)
            n=len(d['peak'])
            blocks.append(dict(**{key:a for key,a in d.items() if key!='wrench'},
                               split=np.full(n,split(c['key'])),sha256=np.repeat(pin,n),
                               key=np.repeat(c['key'],n)))
    np.savez_compressed(dest/'impacts.npz',**{k:np.concatenate([c[k] for c in blocks]) for k in blocks[0]})


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    {'moving':extract,'impacts':impacts}[sys.argv[2]](folder,folder/'v2-review1255')
