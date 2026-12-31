"""Render synchronized brake requests with measured foot displacement and load transfer."""
import argparse
import csv
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
import go2_loop_mesh_video as mesh


def capture(folder,source,idle):
    with (folder/'scores.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    i=next(i for i,r in enumerate(rows) if int(r['source'])==source and int(r['idle_tick'])==idle)
    with np.load(folder/'motion.npz') as d:
        onset=int(d['stop_ticks'][i])
        span=slice(onset-24,onset+111)
        lane=d['pose_lanes'].tolist().index(i) if 'pose_lanes' in d else i
        pos=d['pos'][span,lane]
        quat=d['quat'][span,lane]
        orientation=Rotation.from_quat(quat[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*quat.shape[:-1],3,3)
        body=d['state'][span,i]
        links=d['links'].tolist()
        h=d['heading'][i]
    with np.load(folder/'stop.npz') as d:
        feet=d['feet'][:,i,:,:2]
        loads=d['loads'][:,i]
        contact=loads>1
        second_front='FL' if loads[0,[0,3]].sum()>loads[0,[1,2]].sum() else 'FR'
    displacement=np.zeros((len(feet),4))
    anchor=feet[0].copy()
    for t in range(1,len(feet)):
        reset=~contact[t-1]|~contact[t]
        anchor[reset]=feet[t,reset]
        displacement[t]=1000*np.linalg.norm(feet[t]-anchor,axis=1)*contact[t]
    peak=np.maximum.accumulate(displacement.max(1))
    np.testing.assert_allclose(peak[-1],float(rows[i]['slip_m'])*1000,atol=1e-5)
    return body,pos,orientation,links,contact,peak,h,dict(rows[i],second_front=second_front)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('before','after','urdf','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--show-reach',action='store_true')
    p.add_argument('--labels',nargs=2,default=('Original CTS stop','Two diagonal landings'))
    p.add_argument('--encoder',default='ffmpeg')
    p.add_argument('--source',type=int,default=2)
    p.add_argument('--idle',type=int,default=99)
    args=p.parse_args()
    traces=[capture(d,args.source,args.idle) for d in (args.before,args.after)]
    mesh.W,mesh.H=580,300
    gl=mesh.gl_context()
    geometry=mesh.geometry(gl,args.urdf,traces[0][3])
    height=438 if args.show_reach else 410
    with subprocess.Popen([args.encoder,'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{2*mesh.W}x{height}',
                           '-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',
                           str(args.output)],stdin=subprocess.PIPE) as proc:
        for t in range(len(traces[0][0])):
            panels=[]
            age=(t-24)*.02
            for label,(body,pos,rots,links,contact,peak,h,row) in zip(args.labels,traces):
                panel=np.full((height,mesh.W,3),245,np.uint8)
                panel[:mesh.H]=mesh.render(gl,geometry,pos[t],rots[t],body[t,:3])
                stage='Walk' if age<0 else 'Brake'
                if age>=0 and 'second_landing_s' in row:
                    if age>=float(row['second_landing_s'])>=0:stage='Second pair loaded'
                    elif age>=float(row['first_landing_s'])>=0:stage='First pair loaded'
                if row['hold_s'] and age>=float(row['hold_s']):stage='Four-foot hold'
                mesh.label(panel,f'{label}    {stage}',(10,mesh.H+23),.63)
                mesh.label(panel,f'Request {age:+.2f} s     0.5x     Start {args.source}/{args.idle}',(10,mesh.H+48),.52)
                if t>=24:
                    k=(t-24)*2
                    cm=100*((body[t,:2]-body[24,:2])@[np.cos(h),np.sin(h)])
                    mesh.label(panel,f'Distance {cm:.1f} cm     Peak foot movement {peak[k]:.1f} mm',(10,mesh.H+72),.55)
                    names='   '.join(n for n,c in zip(('FL','FR','RL','RR'),contact[k]) if c)
                    mesh.label(panel,'Ground contact: '+names,(10,mesh.H+96),.52)
                if args.show_reach and t>=24:
                    leg=row['second_front']
                    foot=links.index(leg+'_foot')
                    centre=pos[t,foot]+rots[t,foot]@[-.002,0.,0.]
                    rel=centre[:2]-pos[t,links.index(leg+'_hip'),:2]
                    reach=100*(rel@[np.cos(h),np.sin(h)])
                    mesh.label(panel,f'{leg} foot ahead of shoulder: {reach:.1f} cm',(10,mesh.H+120),.55)
                panels.append(panel)
            proc.stdin.write(np.hstack(panels).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
