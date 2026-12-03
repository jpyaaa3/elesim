"""Render synchronized top-down body and foot-contact telemetry from an actual rollout."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('lane',type=int)
    parser.add_argument('output',type=Path)
    parser.add_argument('--lap',type=Path,help='Draw the requested square from the synchronized lap report')
    parser.add_argument('--playback',type=int,default=1,choices=(1,2,4),help='Video playback speed')
    args = parser.parse_args()
    d = np.load(args.trace)
    j = args.lane
    labels = ('Forward','Lateral','Pivot','Planted')
    commands = None
    first_tick = 0
    if 'trace' in d:
        # Replay stores pre-action body state and two post-step contacts per action.
        # Start at the first state with a measured, simultaneous foot sample.
        state = d['trace'][1:,j]
        first_tick = 1
        commands = state[:,13:16]
        feet = d['foot_xy'][1:2*len(state):2,j]
        loads = d['loads'][1:2*len(state):2,j]
        pose = 'Home' if j<d['trace'].shape[1]//2 else 'Capture'
        title = f'{pose} | Walking circuit'
        mode = None
    else:
        state = d['state'][:,j]
        feet = np.concatenate((d['anchor'][None,j],d['feet'][1::2,j]))
        loads = np.concatenate((np.full((1,4),np.nan),d['loads'][1::2,j]))
        mode,speed,dy = d['cases'][j]
        pose = 'Home' if j<len(d['cases'])//2 else 'Capture'
        label = labels[int(mode)]
        title=(f'{pose} | Planted target: forward {speed*1000:+.0f}, left {dy*1000:+.0f} mm' if mode==3
               else f'{pose} | {label} {speed:+.3f} {"rad/s" if mode==2 else "m/s"}')
        if mode==3:
            slip=np.linalg.norm(d['feet'][:,j]-d['anchor'][j],axis=2).max(axis=1)
            max_slip=np.r_[0.,np.maximum.accumulate(slip)[1::2]]*1000
            lost=np.r_[0,np.cumsum(np.any(d['loads'][:,j]<=1.,axis=1))[1::2]]
    w,x,y,z = state[:,3:7].T
    heading = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    body = state[:,:2]
    origin_tick = 0
    if args.lap:
        if commands is None:
            parser.error('Lap input requires a combined-controller replay')
        origin_tick=int(np.flatnonzero(commands[:,0]>0)[0])
    a = heading[origin_tick]
    basis = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    local = (body-body[origin_tick])@basis
    toes = (feet-body[origin_tick])@basis
    square = None
    if args.lap:
        lap=json.loads(args.lap.read_text())[pose.lower()]
        square=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]])*lap['side_m']
        title=f'{pose} | {lap["side_m"]:.2f} m square lap'
    path = np.concatenate((local,toes.reshape(-1,2)))
    low,high = path.min(0),path.max(0)
    scale = min(560/max(high[0]-low[0],.58),440/max(high[1]-low[1],.52))
    center = (high+low)/2
    def pixel(points):
        return (points-center)*[scale,-scale]+[318,300]
    def points(array):
        return ' '.join(f'{x:.1f},{y:.1f}' for x,y in array)
    with tempfile.TemporaryDirectory() as tmp:
        for frame,t in enumerate(range(0,len(state),2*args.playback)):
            center_xy = pixel(local[t])
            yaw = heading[t]-a
            direction = np.array([np.cos(yaw),-np.sin(yaw)])
            arrow = np.stack((center_xy,center_xy+direction*34))
            if commands is None:
                phase='command' if t<int(d['motion']) else 'braking'
            elif commands[t].any():
                phase=' | '.join(f'{labels[k]} {value:+.3f} {"rad/s" if k==2 else "m/s"}'
                                 for k,value in enumerate(commands[t]) if value)
            else:
                phase='stop' if commands[:t].any() else 'idle'
            if mode==3:
                phase='ramp' if t<(20 if speed>0 else 50) else 'hold'
                phase+=f' | Max foot drift {max_slip[t]:.1f} mm | Lost contact {lost[t]} ticks (100 Hz)'
            elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600"><rect width="800" height="600" fill="white"/>',
                        '<g font-family="DejaVu Sans" fill="#20262e">',
                        f'<text x="24" y="34" font-size="23">{title}</text>',
                        f'<text x="24" y="62" font-size="16">{(t+first_tick)*.02:.2f} s | {phase}</text>',
                        f'<polyline points="{points(pixel(local[:t+1:2]))}" fill="none" stroke="#3275b2" stroke-width="3"/>',
                        f'<polyline points="{points(arrow)}" stroke="#172431" stroke-width="4"/>',
                        f'<circle cx="{center_xy[0]:.2f}" cy="{center_xy[1]:.2f}" r="5" fill="#3275b2"/>']
            if square is not None:
                elements.insert(2,f'<polyline points="{points(pixel(square))}" fill="none" stroke="#ab7449" stroke-width="2" stroke-dasharray="6 5"/>')
                elements.append(f'<text x="400" y="555" font-size="15">Dashed: target square | Playback {args.playback}x</text>')
            for foot,(px,py) in enumerate(pixel(toes[t])):
                fill = '#197a52' if loads[t,foot]>1 else '#fff'
                elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="8" fill="{fill}" stroke="#197a52" stroke-width="2"/>')
                elements.append(f'<text x="{px+11:.2f}" y="{py+4:.2f}" font-size="13">{("FL","FR","RL","RR")[foot]}</text>')
            elements.extend([f'<path d="M 28 530 h {scale*.1:.2f}" stroke="#333" stroke-width="3"/>',
                             '<text x="28" y="555" font-size="15">100 mm</text>',
                             f'<text x="460" y="520" font-size="16">Forward {local[t,0]*1000:+.0f} mm</text>',
                             f'<text x="460" y="544" font-size="16">Left {local[t,1]*1000:+.0f} mm</text>',
                             '<text x="28" y="581" font-size="15">Blue: body path | Green: foot load &gt; 1 N | Top-down simulation telemetry</text></g></svg>'])
            (Path(tmp)/f'frame-{frame:04d}.svg').write_text(''.join(elements))
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-framerate','25',
                        '-i',str(Path(tmp)/'frame-%04d.svg'),'-c:v','libx264','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(args.output)],check=True)


if __name__=='__main__':
    main()
