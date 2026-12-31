"""Convert the installed D100 pre-step trace to measured link poses for the mesh player."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_repair_pivot_task import load_trace
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_live_capture import CASE, INPUTS
from ..experiments.go2_robust_pivot_overlay import CYLINDER, POSE_FORMAT, POSE_HEADER
from ..experiments.go2_robust_pivot_trials import check_tags


OBJECT_SHA = 'cba9c8d16086bfd1d5d789413a7dfe7ba21e2d33ffbe69f528ac6d66617750fa'
OBJECT = Path(__file__).resolve().parents[3]/'payload/data/models/objects/cylinder_100mm.obj'


def _sample(row, k, scene_step, count):
    """The inner clock travels with the payload, including across the launch reset."""
    data = base64.b64decode(row['pose_sample'],validate=True)
    require(len(data)>=POSE_HEADER.size,'truncated D100 pose')
    tick,step,visible,width = POSE_HEADER.unpack_from(data)
    require(tick==row['tick']==k and step==scene_step
            and abs(row['sim_time_s']-.01*scene_step)<1.e-6,'pose and motor clocks differ')
    require(visible in (0,1) and width in (4,8) and
            len(data)==POSE_HEADER.size+7*(count+1)*width,'invalid D100 pose shape')
    data = np.frombuffer(data,dtype=f'<f{width}',offset=POSE_HEADER.size)
    return (data[:3*count].reshape(count,3),data[3*count:-7].reshape(count,4),
            data[-7:-4],data[-4:],bool(visible))


def frames(setup, rows, names, fps):
    """Validate every tick before sampling. Sim time restarts, the movie clock never does."""
    require(setup['pose_format']==POSE_FORMAT and setup['pose_object']==CYLINDER,
            'missing installed D100 pose stream')
    links = setup['links']
    require(len(set(links))==len(links) and sorted(links)==sorted(names) and 'base' in links,
            'unexpected assembly or link order')
    n, count = len(rows),len(links)
    require(fps in (25,100) and n>100//fps,'unsupported playback rate or short trace')
    resets = np.flatnonzero([r['scene_reset'] for r in rows])
    require(len(resets)<=1 and (not len(resets) or resets[0]>0),'invalid launch reset')
    scene_steps = np.arange(n)
    if len(resets):
        at = int(resets[0])
        require(all(not r['request'] and not r['output'] and not np.any(r['cmd'])
                    and r['calls']==1 for r in rows[:at]),'launch reset during motion')
        scene_steps[at:] -= at
    pos,quat = np.empty((n,count,3)),np.empty((n,count,4))
    xyz,q,visible = np.empty((n,3)),np.empty((n,4)),np.empty(n,bool)
    base = links.index('base')
    for k,r in enumerate(rows):
        pos[k],quat[k],xyz[k],q[k],visible[k] = _sample(r,k,scene_steps[k],count)
        if 'snapshot' in r:
            root = np.asarray(r['snapshot']['qpos']).ravel()
            require(root.size>=7 and np.allclose(root[:3],pos[k,base],atol=1.e-5,rtol=0.)
                    and abs(abs(root[3:7]@quat[k,base])-1.)<1.e-4,'snapshot base mismatch')
    for p,u in ((pos,quat),(xyz,q)):
        require(np.isfinite(p).all() and np.allclose(np.linalg.norm(u,axis=-1),1.,
                atol=1.e-4,rtol=0.),'invalid link or cylinder pose')
    w,x,y,z = quat[:,base].T
    yaw = np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))
    diff = yaw-np.asarray([r['base_yaw_rad'] for r in rows])
    require(np.all(np.abs(np.arctan2(np.sin(diff),np.cos(diff)))<1.e-5),'base heading mismatch')
    ids = np.arange(0,n,100//fps)
    order = [links.index(name) for name in names]
    return dict(links=names, pos=pos[ids][:,order], quat=quat[ids][:,order],
                frame_tick=ids, fps=fps, terminal_tick=n-1, scene_step=scene_steps[ids],
                scene_reset_tick=resets, object_name=CYLINDER, object_visible=visible[ids],
                object_pos=xyz[ids],object_quat=q[ids])


def convert(root, index, index_sha, destination, fps=25):
    """The SHA of the original index belongs in media.json. Never replace a raw file."""
    from .go2_compound_movie import MODEL, PHYSICS_HASH, model_links

    files = read(checked_path(root,index,index_sha))
    paths = {k:checked_path(root,files[k]['path'],files[k]['sha256']) for k in ('trace',*INPUTS)}
    evidence = read(paths['evidence'])
    check_tags(evidence)
    setup,rows = load_trace(paths['trace'])
    boot = read(paths['report'])['scan']['sim_boot_id']
    require(boot and boot==setup['sim_boot_id'] and setup['case_id']==CASE
            and setup['role'] in ('candidate','off') and setup['enabled']==(setup['role']=='candidate')
            and all(setup[key]==value for key,value in evidence.items())
            and setup['sha']['evidence.json']==files['evidence']['sha256'],'unbound replay input')
    require(fingerprint(OBJECT)==OBJECT_SHA,'incorrect 100 mm object mesh')
    motion = frames(setup,rows,model_links(MODEL),fps)
    require(fingerprint(paths['trace'])==files['trace']['sha256'],'trace changed while reading')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        pending = Path(scratch)/'poses.npz'
        np.savez_compressed(pending,**motion,**evidence,sim_boot_id=boot,index_sha256=index_sha,
                            trace_sha256=files['trace']['sha256'],physics_sha256=PHYSICS_HASH,
                            object_sha256=OBJECT_SHA)
        os.link(pending,destination)
    return dict(kind='auto',id=CASE,role=setup['role'],sha256=index_sha,
                frame0=0,ticks=motion['frame_tick'].tolist())


def mesh_inputs(poses):
    """Use the shared mesh.render pose convention. The final transform is the cylinder."""
    pos = np.concatenate((poses['pos'],poses['object_pos'][:,None]),axis=1)
    q = np.concatenate((poses['quat'],poses['object_quat'][:,None]),axis=1)
    rotations = Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix()
    return pos,rotations.reshape(*q.shape[:-1],3,3),poses['object_visible']


def mesh_objects(gl,poses):
    """Return draw lists for hidden and visible cylinder frames in the shared renderer."""
    from .go2_compound_movie import MODEL, PHYSICS_HASH, mesh, model_links

    names = model_links(MODEL)
    require(names==list(poses['links']) and str(poses['physics_sha256'])==PHYSICS_HASH
            and str(poses['object_name'])==CYLINDER
            and str(poses['object_sha256'])==fingerprint(OBJECT)==OBJECT_SHA,'wrong replay assembly')
    robot = mesh.geometry(gl,MODEL/'robot.urdf',names)
    robot = [(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node')) else color)
             for i,b,m,color in robot]
    v,n,f = mesh.mesh(OBJECT)
    ident = gl.glGenLists(1)
    gl.glEnableClientState(0x8074)
    gl.glEnableClientState(0x8075)
    gl.glVertexPointer(3,0x1406,0,mesh.pointer(v))
    gl.glNormalPointer(0x1406,0,mesh.pointer(n))
    gl.glNewList(ident,0x1300)
    gl.glDrawElements(4,f.size,0x1405,mesh.pointer(f))
    gl.glEndList()
    return robot, [*robot,(len(names),ident,np.eye(4),(.85,.04,.04))]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('index',help='Relative path to the original five-file index')
    cli.add_argument('--index-sha256',required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--fps',type=int,choices=(25,100),default=25)
    args = cli.parse_args()
    print(json.dumps(convert(args.root,args.index,args.index_sha256,args.out,args.fps)))


if __name__=='__main__':
    main()
