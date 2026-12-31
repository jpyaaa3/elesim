"""Show each of the original twenty matched starts through its complete stop."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
import go2_loop_mesh_video as mesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('motion',type=Path)
    p.add_argument('urdf',type=Path)
    p.add_argument('video',type=Path)
    args=p.parse_args()
    replay=mesh.Replay.load(args.motion)
    if len(replay.idle_ticks)<20:
        p.error('Expected five banks of four starts')
    with np.load(args.motion) as d:
        onset=d['stop_ticks'][:20]
        loads=d['foot_loads_n'][:,:20]
    mesh.W,mesh.H=420,235
    gl=mesh.gl_context()
    geometry=mesh.geometry(gl,args.urdf,replay.links)
    height=mesh.H+59
    stride=4
    with subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
                           '-s',f'{2*mesh.W}x{2*height}','-r',str(50/stride),'-i','-',
                           '-c:v','libx264','-pix_fmt','yuv420p','-crf','21','-movflags','+faststart',
                           str(args.video)],stdin=subprocess.PIPE) as proc:
        for start in range(0,20,4):
            for t in range(0,len(replay.states),stride):
                panels=[]
                for lane in range(start,start+4):
                    state=replay.states[t,lane]
                    panel=np.full((height,mesh.W,3),243,np.uint8)
                    panel[:mesh.H]=mesh.render(gl,geometry,replay.positions[t,lane],replay.rotations[t,lane],state[:3])
                    phase='Start' if t<48 else 'Walk' if t<onset[lane] else 'Stop'
                    source=int(replay.entries[lane,0])+1
                    mesh.label(panel,f'{source}/{replay.idle_ticks[lane]}    {phase}    {t*.02:.2f} s',
                               (9,mesh.H+23),.55)
                    delta=state[:2]-replay.states[0,lane,:2]
                    h=replay.heading[lane]
                    side=100*(delta@[-np.sin(h),np.cos(h)])
                    contact=' '.join(k for k,v in zip(('FL','FR','RL','RR'),loads[max(0,2*t-1),lane]) if v>1)
                    mesh.label(panel,f'Offset {side:+.1f} cm   Feet {contact}',(9,mesh.H+47),.49)
                    panels.append(panel)
                proc.stdin.write(np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')

if __name__=='__main__':
    main()
