"""Public lateral interventions. Project measured momentum at the second lift."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require


def margin(row, first, second):
    """Signed distance to the opposite edge, positive toward the first landing."""
    require(first!=second and {first,second}<=set(range(4)),'invalid pair')
    feet=row[44:56].reshape(4,3)
    a,b=np.delete(feet[:,:2],[first,second],axis=0)
    line=b-a
    normal=np.array([-line[1],line[0]])
    span=np.linalg.norm(normal)
    require(span>1.e-4,'degenerate edge')
    normal/=span
    if (feet[first,:2]-a)@normal<0:
        normal*=-1
    z=row[3]-np.median(feet[:,2])
    require(z>0.,'invalid body height')
    horizon=np.sqrt(z/9.81)
    theta=np.deg2rad(row[6])
    front=np.array([np.cos(theta),np.sin(theta)])
    side=np.array([-front[1],front[0]])
    pos=(row[1:3]-a)@normal
    vx=(row[14:16]@front)*(front@normal)*horizon
    vy=(row[14:16]@side)*(side@normal)*horizon
    return dict(position_mm=float(pos*1000),longitudinal_mm=float(vx*1000),
                lateral_mm=float(vy*1000),projected_mm=float((pos+vx+vy)*1000))


def lift(raw,t):
    if t is None:
        return None
    row,=[row for row in raw['landing_log'] if row[0]==t and row[4]==1 and row[7]]
    first=int(row[5]).bit_length()-1
    second=int(row[3])
    require(int(row[5]).bit_count()==1 and int(row[6])==1,'invalid admission')
    legs=('FL','FR','RL','RR')
    sample=raw['rows'][t]
    load=sample[10:14]
    observed=raw['robust_feedback'][t,12:16]
    require(np.delete(observed,second).min()>5.,'unconfirmed lift')
    return dict(first=legs[first],second=legs[second],measured_N=float(load[first]),
                delivered_N=float(observed[first]),minimum_N=float(np.delete(load,second).min()),
                **margin(sample,first,second))


def front_width(rows,side):
    feet=rows[:,44:56].reshape(-1,4,3)
    angle=np.deg2rad(rows[:,6])
    axis=np.column_stack((-np.sin(angle),np.cos(angle)))
    y=np.einsum('tij,tj->ti',feet[:,:2,:2]-rows[:,None,1:3],axis)
    return dict(width_mm=float(1000*(y[-1,0]-y[-1,1])),
                outward_mm=float(1000*side*y[-1,int(side<0)]),
                narrowest_mm=float(1000*(y[:,0]-y[:,1]).min()))


def audit(folder):
    records=read(folder/'checks/swing_brake.json')
    cases=read(folder/'plans/xp04.json')
    lookup={c['name']:c for c in cases}
    require(len(lookup)==len(records)==54 and {r['name'] for r in records}==set(lookup),'roster')
    out=[]
    for record in records:
        name=record['name']
        c=lookup[name]
        file=checked_path(folder,'results/'+name+'.npz',record['sha256'])
        with np.load(file,allow_pickle=False) as z:
            r=lift(z,record['second_lift'])
            k=c['n']
            released=z['rows'][k:]
            side=1 if c['key']=='AQ' else -1
            yaw=np.deg2rad(released[0,6])
            normal=side*np.array([-np.sin(yaw),np.cos(yaw)])
            disp=(released[:,1:3]-released[0,1:3])@normal
            width=front_width(released[:27],side) if len(released)>=27 else None
        m=record['score']
        out.append(dict(name=name,key=c['key'],release=k,role=record['role'],lift=r,front_260ms=width,
                        peak_lateral_mm=float(disp.max()*1000),active=record['support']['ticks'],
                        motor=record.get('effect',{}).get('first_write'),roll=m['roll'],
                        v45=record['lateral_mps']['45'],passed=m['status']=='PASS',
                        hold=m.get('final_hold'),reason=m['reason']))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    report=audit(folder)
    (folder/'checks/margin.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
