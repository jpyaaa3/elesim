"""Render two simultaneous CTS pivot replays at their measured physical speed."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

import go2_loop_mesh_video as mesh


def render(path,urdf,output,encoder,lane=None):
    with np.load(path) as m:
        pos=m['pos'];quat=m['quat'];links=m['links'].tolist()
        state=m['state'];angle=m['angle_rad'];center=m['center_m'];dt=float(m['dt'])
        duration=float(m['duration'])
    with path.with_name('comparison.csv').open() as stream:
        rows=list(csv.DictReader(stream))
        stand_at=[duration+float(row['stand_s']) if row['stand_s'] else np.inf for row in rows]
    rotations=Rotation.from_quat(quat[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*quat.shape[:-1],3,3)
    if len(pos)!=(len(state)+1)//2:raise ValueError('Pose and metric streams are not aligned')
    mesh.W,mesh.H=600,440
    gl=mesh.gl_context();geometry=mesh.geometry(gl,urdf,links)
    lanes=(0,1) if lane is None else (lane,)
    stop_tick=round(duration/dt)
    fps=1/(2*dt)
    with subprocess.Popen([encoder,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{600*len(lanes)}x522',
                           '-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],
                          stdin=subprocess.PIPE) as proc:
        for k in range(len(pos)):
            j=2*k
            panels=[]
            for i in lanes:
                label=('Left','Right (mirrored)')[i]
                panel=np.full((522,600,3),245,np.uint8)
                panel[:440]=mesh.render(gl,geometry,pos[k,i],rotations[k,i],state[0,i,:3])
                phase='Turn' if j*dt<duration else ('Stand' if j*dt>=stand_at[i]-1.e-8 else 'Stop / realign')
                mesh.label(panel,f'{label}     {j*dt:.2f} s     {phase}',(15,470),.65)
                mesh.label(panel,f'Angle {np.degrees(angle[j,i]):+.1f} deg     Center offset {100*center[j,i]:.2f} cm',(15,501),.6)
                if lane is not None:
                    stop_label=f'Stop at {duration:.2f} s'
                    if 'phase_deg' in rows[i]:
                        stop_label+=f"   Phase {float(rows[i]['phase_deg']):.1f} deg"
                    mesh.label(panel,stop_label,(15,34),.65)
                    if j>=stop_tick:
                        drift=100*np.linalg.norm(state[j,i,:2]-state[stop_tick,i,:2])
                        mesh.label(panel,f'From stop point {drift:.2f} cm',(15,64),.65)
                panels.append(panel)
            proc.stdin.write(np.hstack(panels).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Video encoder failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('motion','urdf','output'):p.add_argument(field,type=Path)
    p.add_argument('--encoder',required=True)
    p.add_argument('--lane',type=int,choices=(0,1))
    a=p.parse_args();render(a.motion,a.urdf,a.output,a.encoder,a.lane)
