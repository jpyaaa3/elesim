"""Retrospective whole-body capture-point estimate on public XC trajectories only."""
from argparse import ArgumentParser
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_lift_audit import lifts
from .go2_robust_lift_margin import margin
from .go2_robust_refit_compare import records

URDF = 'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'
LEGS = ('FL','FR','RL','RR')


def xyz(element, name='xyz'):
    return np.fromstring(element.get(name,'0 0 0'),sep=' ') if element is not None else np.zeros(3)


def kinematics(model, z):
    rows=z['rows']
    names=z['arm_joint_names']
    require(len(names)==14 and z['arm_measured'].shape==(len(rows)-1,12),'missing arm history')
    require(len(rows)>2 and z['arm_target'].shape==(len(rows)-1,4)
            and len(set(names))==14 and len(set(z['links']))==len(z['links'])==46
            and all(np.isfinite(z[key]).all() for key in ('rows','arm_target','arm0')),
            'invalid reconstruction samples')
    # The two unrecorded finger translations are held at their measured reset.
    # The ideal mover writes the new arm command before link snapshots.
    # No final target is recorded at the post-rollout endpoint.
    arm=np.repeat(np.vstack((z['arm_target'],z['arm_target'][-1])),[1,1,5,5],axis=1)
    angles={name:arm[:,i] for i,name in enumerate(names[:12])}
    angles.update({name:np.full(len(rows),x) for name,x in zip(names[12:],z['arm0'][12:],strict=True)})
    for j,part in enumerate(('hip','thigh','calf')):
        for i,leg in enumerate(LEGS):
            angles[f'{leg}_{part}_joint']=rows[:,20+4*j+i]
    poses={'base':(rows[:,1:4],Rotation.from_euler('xyz',rows[:,4:7],degrees=True))}
    joints={j.find('child').get('link'):j for j in model.findall('joint')}
    def resolve(link):
        if link in poses:
            return poses[link]
        j=joints[link]
        parent,axis=resolve(j.find('parent').get('link'))
        origin=j.find('origin')
        pos=parent+axis.apply(xyz(origin))
        rot=axis*Rotation.from_euler('xyz',xyz(origin,'rpy'))
        if j.get('type')!='fixed':
            motion=angles[j.get('name')][:,None]*xyz(j.find('axis'))
            if j.get('type')=='prismatic':
                pos=pos+rot.apply(motion)
            else:
                require(j.get('type')=='revolute','unknown joint')
                rot=rot*Rotation.from_rotvec(motion)
        poses[link]=(pos,rot)
        return poses[link]
    for name in z['links']:
        resolve(name)
    return poses


def centroid(model,z,reference):
    poses=kinematics(model,z)
    masses=json.loads(str(z['domain_live_links'])) or reference
    require(set(masses)==set(poses) and abs(sum(masses.values())-float(z['domain_mass']))<2.e-5,
            'wrong mass roster')
    require(all(np.isfinite(m) and m>0 for m in masses.values()),'invalid link mass')
    centers={link.get('name'):xyz(link.find('inertial/origin')) for link in model.findall('link')}
    if 'e2_model' in z:
        require(json.loads(str(z['e2_model']))['source_hash']==URDF,'wrong plant')
        centers.update(zip(z['e2_names'],z['e2_centers'],strict=True))
    positions=[]
    for name in z['links']:
        origin,rot=poses[name]
        positions.append(origin+rot.apply(centers[name]))
    total=np.average(np.stack(positions),axis=0,weights=[masses[x] for x in z['links']])
    def contact(leg):
        name=leg+'_foot'
        origin,rot=poses[name]
        offset=xyz(model.find(f"./link[@name='{name}']/collision/origin"))
        return origin+rot.apply(offset)
    feet=np.stack([contact(leg) for leg in LEGS],axis=1)
    error=np.linalg.norm(feet-z['rows'][:,44:56].reshape(-1,4,3),axis=2)
    audit=dict(feet_max_mm=float(error.max()*1000),mass_kg=sum(masses.values()))
    if len(z['pos']):
        est=np.stack([poses[name][0] for name in z['links']],axis=1)[::4]
        require(est.shape==z['pos'].shape,'link history alignment')
        count=len(range(0,len(total)-1,4))
        diff=np.linalg.norm(est[:count]-z['pos'][:count],axis=2)
        audit.update(link_mm={str(name):float(err*1000) for name,err in zip(z['links'],diff.max(0),strict=True)})
    return total,audit


def at(rows, com, k, a, b):
    require(1<=k<len(rows)-1,'missing prior frame or joint target')
    row=rows[k].copy()
    trunk=margin(row,a,b)
    # Use a backward difference of the centroid relative to the body origin.
    # This includes the arm movement and body rotation, without future samples.
    shift=com[k-1:k+1]-rows[k-1:k+1,1:4]
    row[1:4]=com[k]
    row[14:17]+=(shift[1]-shift[0])/.01
    whole=margin(row,a,b)
    edges={i:margin(row,i,b)['projected_mm'] for i in range(4) if i!=b}
    weak=min(edges,key=edges.get)
    return dict(triangle_mm=edges[weak], opposite=weak, body_mm=trunk['projected_mm'],whole_mm=whole['projected_mm'],
                shift_mm=(shift[1]*1000).tolist(),
                position_change_mm=whole['position_mm']-trunk['position_mm'],
                change_mm=whole['projected_mm']-trunk['projected_mm'])


def front_trace(rows, com, release, k):
    """Freeze the front line at lift to separate foot motion from momentum."""
    stop=min(len(rows)-1, release+101)
    require(release<k<stop, 'lift outside brake window')
    samples=rows[k:stop].copy()
    shift=com[k-1:stop]-rows[k-1:stop,1:4]
    samples[:,1:4]=com[k:stop]
    samples[:,14:17]+=np.diff(shift,axis=0)/.01
    feet=samples[:,44:56].reshape(-1,4,3)
    line=feet[0,1,:2]-feet[0,0,:2]
    normal=np.array([-line[1],line[0]])
    require(np.linalg.norm(normal)>1.e-4,'degenerate front line')
    normal/=np.linalg.norm(normal)
    if (feet[0,2,:2]-feet[0,0,:2])@normal<0:
        normal*=-1
    height=samples[:,3]-np.median(feet[:,:,2],axis=1)
    require(np.all(height>0),'invalid centroid height')
    capture=samples[:,1:3]+samples[:,14:16]*np.sqrt(height[:,None]/9.81)
    fixed=(capture-feet[0,0,:2])@normal*1000
    current=np.array([margin(row,2,3)['projected_mm'] for row in samples])
    def first(mask):
        found=np.flatnonzero(mask)
        return int(found[0]+k-release) if len(found) else None
    return dict(start=k-release, end=stop-1-release, fixed_cross=first(fixed<0),
                moving_cross=first(current<0), front_unloaded=first(np.min(samples[:,10:12],axis=1)<=5),
                rear_unloaded=first(np.max(samples[:,12:14],axis=1)<=5),
                tilt=first(np.max(abs(samples[:,4:6]),axis=1)>10),
                fixed_mm=fixed.tolist(), moving_mm=current.tolist())


def rank(rows,field,outcome):
    bad=[r[field] for r in rows if r[outcome]]
    good=[r[field] for r in rows if not r[outcome]]
    require(bad and good,'empty outcome')
    # Threshold-free descriptive statistic. These are correlated repeated runs.
    d=np.subtract.outer(bad,good)
    return dict(bad=len(bad),good=len(good),bad_median=float(np.median(bad)),
                good_median=float(np.median(good)),lower_when_bad=float(((d<0)+.5*(d==0)).mean()))


def audit(root):
    source=Path('payload/data/models/assemblies/zed-mini/robot.physics.urdf')
    require(fingerprint(source)==URDF,'wrong assembly')
    model=ET.parse(source)
    roster=[]
    for group in ('aligned','second'):
        report=read(root/'checks'/('replication-'+group+'.json'))
        for (name,label),(case,path,score) in records(root,group,report).items():
            require(case['split']=='development','public records only')
            roster.append((group,name,label,case,path))
    # The older controller recorded only the total. Recover the per-link
    # nominal masses from a verified nominal plant of the same assembly.
    ref=next(p for *_,p in roster if p.parents[1].name=='xf01')
    with np.load(ref,allow_pickle=False) as base:
        meta=json.loads(str(base['e2_model']))
        require(meta['key']==[4.5,0.,0.] and meta['source_hash']==URDF,'wrong reference')
        reference=json.loads(str(base['domain_live_links']))
    rows=[]
    for group,name,label,c,path in roster:
        with np.load(path,allow_pickle=False) as data:
            z=dict(data)
        if not json.loads(str(z['domain_live_links'])):
            require('e2_model' not in z and 'physical' not in c,'unverified reference')
        com,checks=centroid(model,z,reference)
        r=z['rows']
        events=lifts(z,c)
        e=next(x for x in events if x['approved'] and len(x['done'])==1 and x['step']==1)
        a,b=e['done'][0],e['leg']
        k=c['n']+e['tick']
        t=k-e['delay']
        rows.append(dict(group=group,name=name,branch=label,sha256=fingerprint(path),
                         first=a,second=b,diagonal=a+b==3,release=c['n'],lift=k,
                         tilt=bool(np.any(abs(r[k+1:,4:6])>10)),loss=e['first_loss']==1,
                         front=front_trace(r,com,c["n"],k), delayed=at(r,com,t,a,b),checks=checks,**at(r,com,k,a,b)))
    summary={}
    for key,group in [('all',rows),('diagonal',[r for r in rows if r['diagonal']])]:
        summary[key]={outcome:{field:rank(group,field,outcome) for field in ('body_mm','whole_mm','triangle_mm')}
                      for outcome in ('tilt','loss')}
    return dict(urdf=URDF,reference_sha256=fingerprint(ref),summary=summary,rows=rows)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    report=audit(root)
    (root/'checks/centroid.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(report['summary'])
