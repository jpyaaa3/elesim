"""Paired physical replays with a body-frame view of the four Stand footholds."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import go2_loop_mesh_video as mesh


def load(motion,stop,lane,whole=False):
    with np.load(motion) as m:
        first=int(m['stop_ticks'][lane])
        selected=list(m['pose_lanes']).index(lane) if 'pose_lanes' in m else lane
        begin=0 if whole else first-24
        poses=m['pos'][begin:first+111,selected]
        q=m['quat'][begin:first+111,selected]
        rots=Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
        links=m['links'].tolist()
        state=m['state'][begin:first+111,lane]
    with np.load(stop) as d:
        data={k:d[k][:,lane] for k in ('body','feet','loads','stand_owner') if k in d}
    return poses,rots,state,links,data,first-begin


def paint(gl,geom,trace,frame,reference,label,front_support=False):
    poses,rots,state,_,data,onset=trace
    age=frame-onset
    panel=np.full((mesh.H+145,mesh.W,3),245,np.uint8)
    panel[:mesh.H]=mesh.render(gl,geom,poses[frame],rots[frame],state[frame,:3])
    mesh.label(panel,label,(12,mesh.H+25),.68)
    rate='1x' if age < -24 else '0.5x'
    mesh.label(panel,f'Brake request {age*.02:+.2f} s   |   {rate}',(12,mesh.H+54),.52)
    if age<0:return panel
    j=2*age;b=data['body'][j]
    local=Rotation.from_quat(b[[4,5,6,3]]).inv().apply(data['feet'][j]-b[:3])
    diff=np.linalg.norm(local[:,:2]-reference['feet'][:,:2],axis=1).max()
    own=data.get('stand_owner')
    mesh.label(panel,'Stand control' if own is not None and own[j] else 'Brake / alignment',(12,mesh.H+82),.55)
    mesh.label(panel,f'Farthest foot from Stand: {100*diff:.1f} cm',(12,mesh.H+111),.52)
    if front_support:
        left,right=data['loads'][j,:2]
        color=(35,35,190) if max(left,right)<=1. else (55,85,45)
        text=f'Front load L/R: {left:.0f}/{right:.0f} N   |   Body: {100*b[2]:.1f} cm'
        cv2.putText(panel,text,(12,mesh.H+137),cv2.FONT_HERSHEY_SIMPLEX,.53,color,1,cv2.LINE_AA)
    def pixel(xy):
        return tuple(np.rint([mesh.W-80-xy[1]*168,mesh.H+70-xy[0]*168]).astype(int))
    for expected,actual,load_n in zip(reference['feet'],local,data['loads'][j]):
        cv2.circle(panel,pixel(expected),5,(30,150,35),1,cv2.LINE_AA)
        cv2.circle(panel,pixel(actual),3,(125,65,35),-1 if load_n>1 else 1,cv2.LINE_AA)
    return panel


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('before_motion','before_stop','after_motion','after_stop','reference','urdf','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--lane',type=int,default=0);cli.add_argument('--encoder',required=True)
    cli.add_argument('--direction',required=True)
    cli.add_argument('--labels',nargs=2,default=('Original brake','Stand return'))
    cli.add_argument('--front-support',action='store_true',help='Show measured front contact loads and body height')
    cli.add_argument('--whole-run',action='store_true',help='Include walking from the first recorded frame, at real time')
    a=cli.parse_args()
    traces=[load(m,s,a.lane,a.whole_run) for m,s in [(a.before_motion,a.before_stop),(a.after_motion,a.after_stop)]]
    if traces[0][-1]!=traces[1][-1]:raise ValueError('Brake request times differ')
    with np.load(a.reference) as file:reference=dict(file)
    mesh.W,mesh.H=570,285
    gl=mesh.gl_context()
    geometry=mesh.geometry(gl,a.urdf,traces[0][3])
    with subprocess.Popen([a.encoder,'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1140x430',
                           '-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out)],
                          stdin=subprocess.PIPE) as proc:
        for k in range(len(traces[0][0])):
            if k<traces[0][-1]-24 and k%2:continue
            panels=[paint(gl,geometry,trace,k,reference,a.direction+'  |  '+label,a.front_support)
                    for trace,label in zip(traces,a.labels)]
            proc.stdin.write(np.hstack(panels).tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Encoding failed')
