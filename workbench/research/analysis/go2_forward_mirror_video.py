"""Render the recorded forward start, cruise, braking and four-foot hold at 1x."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
import go2_loop_mesh_video as mesh


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('urdf',type=Path)
    cli.add_argument('--lane',type=int,default=0)
    args=cli.parse_args()
    lane=args.lane
    with (args.folder/'scores.csv').open() as f:
        row=list(csv.DictReader(f))[lane]
    path=args.folder/'motion.npz'
    replay=mesh.Replay.load(path)
    with np.load(path) as trace:
        supported=trace['foot_loads_n'][:,lane]>1.
        onset=int(trace['stop_ticks'][lane])
    hold=onset+float(row['hold_s'])*50 if row['hold_s'] else np.inf
    mesh.W,mesh.H=960,480
    gl=mesh.gl_context()
    objects=mesh.geometry(gl,args.urdf,replay.links)
    states=replay.states[:,lane]
    heading=replay.heading[lane]
    axis=np.array([np.cos(heading),np.sin(heading)])
    corridor=(states[0,:2],heading+np.pi,.1)
    out=args.folder/'home-forward-full.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x540',
                           '-r','50','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(out)],stdin=subprocess.PIPE) as writer:
        for tick,state in enumerate(states):
            frame=np.full((540,960,3),243,np.uint8)
            frame[:480]=mesh.render(gl,objects,replay.positions[tick,lane],replay.rotations[tick,lane],state[:3],corridor)
            if tick:
                feet='  '.join(name if down else '--' for name,down in zip(('FL','FR','RL','RR'),supported[2*tick-1]))
                mesh.label(frame,'Ground contact   '+feet,(22,36),.67)
            stage='Forward start' if tick<24 else 'Forward gait' if tick<onset else 'Braking' if tick<hold else 'Standing hold'
            mesh.label(frame,stage,(22,517),.8)
            distance=(state[:2]-states[0,:2])@axis
            mesh.label(frame,f'{tick*.02:.2f} s    |    {distance:.2f} m    |    {np.linalg.norm(state[7:9]):.2f} m/s',
                       (378,517),.65)
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError('Video encoder failed')


if __name__=='__main__':
    main()
