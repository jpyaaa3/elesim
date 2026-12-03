"""Compare synchronized #28 and forward rollouts at identical restored Home states."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
import go2_loop_mesh_video as mesh


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('urdf',type=Path)
    cli.add_argument('traces',type=Path,nargs='+',help='Backward, forward before, optional forward after')
    cli.add_argument('--all-starts',action='store_true',help='Render each of the four starts as its own row')
    cli.add_argument('--labels',nargs='+',help='Panel titles in trace order')
    cli.add_argument('--from-brake',action='store_true',help='Start one gait cycle before the stop request')
    args=cli.parse_args()
    if len(args.traces) not in (2,3):
        cli.error('Expected two or three policies')
    labels=['Backward #28','Forward before PPO','Forward after PPO'][:len(args.traces)]
    if args.labels:
        if len(args.labels)!=len(args.traces):
            cli.error('Supply one label per trace')
        labels=args.labels
    args.out.mkdir(parents=True,exist_ok=True)
    replays=[mesh.Replay.load(p) for p in args.traces]
    rows=[]
    supports=[]
    onsets=[]
    stop_rows=[]
    locked_cruise=[]
    for label,p,r in zip(labels,args.traces,replays):
        np.testing.assert_allclose(r.states[0],replays[0].states[0],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(r.idle_ticks,replays[0].idle_ticks)
        with np.load(p) as trace:
            onsets.append(trace.get('stop_ticks'))
            contact=trace['foot_loads_n']>1.
        score_path=p.parent/'scores.csv'
        scores={}
        if score_path.exists():
            with score_path.open() as stream:
                scores={(int(v['source']),int(v['idle_tick'])):v for v in csv.DictReader(stream)}
        stop_rows.append(scores)
        supports.append(contact)
        audit={}
        locked_start=None
        goal_path=p.parent/'final-goals.npz'
        if goal_path.exists():
            with np.load(goal_path) as log:
                begin=int(log['cruise_tick'])
                if np.all(log['checked']>0):
                    locked_start=begin
                # Native actuator order is hip/thigh/calf, each in FL,FR,RL,RR order.
                q=log['motor_rad'].reshape(-1,len(r.idle_ticks),3,4)
                for lane,end in enumerate(log['stop_tick']):
                    previous=q[begin-12:end-12,lane][:,:,[1,0,3,2]].copy()
                    previous[:,0]*=-1
                    errors=np.max(abs(q[begin:end,lane]-previous),axis=(1,2))
                    audit[lane]=(len(errors),int((errors==0).sum()),float(errors.max()))
                    if log['checked'][lane]:
                        assert log['checked'][lane]==len(errors) and np.all(errors==0)
        locked_cruise.append(locked_start)
        for lane,idle in enumerate(r.idle_ticks):
            # Do not credit a motionless, fallen robot with a smooth stride.
            cycles=min(30,r.complete_cycles(lane))
            end_tick=cycles*24
            active=contact[96:2*end_tick,lane]
            z=r.states[48:end_tick,lane,2].reshape(-1,24)
            start,end=r.states[[48,end_tick],lane,:2]
            h=r.heading[lane]
            speed=(end-start)@np.array([np.cos(h),np.sin(h)])/((cycles-2)*.48) if cycles>2 else np.nan
            pair=[]
            for a,b in [(0,3),(1,2)]:
                pair.append(np.sum(active[:,a]&active[:,b])/max(1,np.sum(active[:,a]|active[:,b])) if cycles>2 else np.nan)
            source=int(r.entries[lane,0])+1
            stop=scores.get((source,int(idle)),{}) if onsets[-1] is not None else {}
            checks,exact,error=audit.get(lane,('','',''))
            rows.append(dict(mirror_ticks=checks,exact_ticks=exact,max_mirror_error_rad=error,
                             fall_s=float(r.ends[lane])*.02 if r.fallen[lane] else '',policy=label,source=source,idle_tick=idle,
                             cycles_completed=cycles,hold_s=stop.get('hold_s',''),strict_stop_pass=stop.get('passed',''),
                             fl_rr_pct=100*pair[0],fr_rl_pct=100*pair[1],
                             bob_cm=100*np.ptp(z,axis=1).mean() if cycles>2 else np.nan,signed_speed_m_s=speed))
    with (args.out/'paired.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    lanes=range(len(replays[0].idle_ticks)) if args.all_starts else [0]
    mesh.W,mesh.H=(480,240) if args.all_starts else (600,300)
    panel_height=mesh.H+68
    gl=mesh.gl_context()
    geometry=mesh.geometry(gl,args.urdf,replays[0].links)
    # Stop at the shortest recorded rollout to avoid constructing an artificial stop.
    frames=min(len(r.states) for r in replays)
    width=mesh.W*len(replays)
    first_frame=0
    if args.from_brake:
        if any(onset is None for onset in onsets):
            cli.error('--from-brake requires a stop tick in every trace')
        first_frame=max(0,min(int(np.min(onset)) for onset in onsets)-24)
    with subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',
                           f'{width}x{len(lanes)*panel_height}','-r','25','-i','-','-c:v','libx264','-crf','19','-pix_fmt',
                           'yuv420p','-movflags','+faststart',str(args.out/'paired.mp4')],stdin=subprocess.PIPE) as proc:
        for t in range(first_frame,frames,2):
            rendered_rows=[]
            for lane in lanes:
                panels=[]
                for label,r,c,onset,scores,locked in zip(labels,replays,supports,onsets,stop_rows,locked_cruise):
                    source=int(r.entries[lane,0])+1
                    idle=int(r.idle_ticks[lane])
                    panel=np.full((panel_height,mesh.W,3),243,np.uint8)
                    panel[:mesh.H]=mesh.render(gl,geometry,r.positions[t,lane],r.rotations[t,lane],r.states[t,lane,:3])
                    stage='Gait' if t>=24 else 'Start'
                    if locked is not None:
                        stage='Fixed gait' if t>=locked else 'Start'
                    if onset is not None and t>=onset[lane]:
                        hold=scores.get((source,idle),{}).get('hold_s')
                        stage='Brake'
                        if hold and (t-onset[lane])*.02>=float(hold):
                            stage='Hold'
                    if r.fallen[lane] and t>=r.ends[lane]:
                        stage='Fallen'
                    mesh.label(panel,f'{label}   |   {source}/{idle}   |   {stage}',(10,mesh.H+24),.54)
                    if t:
                        feet=' '.join(n if hit else '--' for n,hit in zip(('FL','FR','RL','RR'),c[2*t-1,lane]))
                        mesh.label(panel,f'{t*.02:.2f} s    Support   {feet}',(10,mesh.H+52),.52)
                    panels.append(panel)
                rendered_rows.append(np.concatenate(panels,axis=1))
            proc.stdin.write(np.concatenate(rendered_rows,axis=0).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')


if __name__=='__main__':
    main()
