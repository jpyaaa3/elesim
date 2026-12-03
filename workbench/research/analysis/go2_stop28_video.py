"""Render two measured stop phases with command-relative time and stopping distance."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from go2_loop_mesh_video import H,W,Replay,geometry,gl_context,label,render


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('urdf',type=Path)
    cli.add_argument('--previous-ramp',type=Path,help='Compare a previous ramp on the left')
    cli.add_argument('--lanes',type=int,nargs=2,default=(0,4),choices=range(8))
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    runs=[]
    for folder,method in [(args.previous_ramp or args.folder,'ramp' if args.previous_ramp else 'instant'),(args.folder,'ramp')]:
        trace=folder/f'{method}-trace.npz'
        with np.load(trace) as d:
            onsets=d['stop_ticks']
        with np.load(folder/f'{method}-0.npz') as d:
            data={k:d[k] for k in ('speed','heading','body','loads','handoff','feet','source','idle')}
            data['shear_capped']='allocation' in d
            if 'landing_events' in d:
                data['landing_events']=d['landing_events']
                data['first_pair']=d['first_pair']
        foot=data['feet'][...,:2]
        contact=data['loads']>1.
        anchor=foot[0].copy()
        peak=np.zeros(foot.shape[:2])
        for t in range(1,len(foot)):
            reset=~(contact[t-1]&contact[t])
            anchor[reset]=foot[t,reset]
            moved=np.linalg.norm(foot[t]-anchor,axis=-1)*contact[t]
            peak[t]=np.maximum(peak[t-1],moved.max(axis=-1))
        data['peak_slip']=peak
        runs.append((Replay.load(trace),onsets,data))
    gl=gl_context()
    objects=geometry(gl,args.urdf,runs[0][0].links)
    panel_h=H+106
    height=60+2*panel_h
    path=args.output or args.folder/'stop-comparison.mp4'
    writer=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
                             '-s',f'{2*W}x{height}','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
                             '-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for age in range(-24,111):
            img=np.full((height,2*W,3),245,np.uint8)
            label(img,'Home backward   |   Stop comparison   |   0.5x playback',(15,24),.67)
            label(img,f'{"WALK" if age<0 else "STOP REQUESTED"}   {age*.02:+.2f} s',(800,24),.68)
            for col,(r,onsets,d) in enumerate(runs):
                for row,lane in enumerate(args.lanes):
                    tick=onsets[lane]+age
                    xx=col*W
                    yy=48+row*panel_h
                    updated='Two landings' if 'landing_events' in d else 'Updated ramp and stand'
                    if d['shear_capped']:
                        updated='Force-limited stop'
                    label(img,(('Previous stop' if args.previous_ramp else 'Immediate zero speed') if col==0 else updated)
                          +f'  |  source {d["source"][lane]} / idle {d["idle"][lane]} / phase {onsets[lane]%24}',(xx+8,yy+17),.52)
                    img[yy+22:yy+22+H,xx:xx+W]=render(gl,objects,r.positions[tick,lane],r.rotations[tick,lane],
                        r.states[tick,lane,:3],(r.states[0,lane,:2],r.heading[lane],.1))
                    base=yy+H+46
                    if age>=0:
                        idx=2*age
                        b=d['body'][idx,lane]
                        axis=np.array([np.cos(r.heading[lane]),np.sin(r.heading[lane])])
                        dist=-(b[:2]-d['body'][0,lane,:2])@axis
                        w,x,y,z=b[3:7]
                        yaw=np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))-r.heading[lane])
                        feet=(d['loads'][idx,lane]>1).sum()
                        label(img,f'Travel {dist*100:.1f} / target {48*d["speed"][lane]:.1f} cm   |   yaw {yaw:+.2f} deg',
                              (xx+8,base),.56)
                        label(img,f'Peak stance-foot travel {100*d["peak_slip"][idx,lane]:.2f} cm   |   limit 1 cm',
                              (xx+8,base+46),.53)
                        stage=''
                        if 'landing_events' in d:
                            events=d['landing_events'][lane]
                            count=((events>=0)&(age>=events)).sum()
                            stage=f'   |   transfers {count}/2'
                        label(img,f'Speed {np.linalg.norm(b[7:9]):.3f} m/s   |   feet loaded {feet}/4{stage}',
                              (xx+8,base+24),.55)
            writer.stdin.write(img.tobytes())
    finally:
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError('Stop video encoder failed')


if __name__=='__main__':
    main()
