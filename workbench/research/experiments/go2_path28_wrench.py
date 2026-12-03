"""Track direct #28 with a planar wrench delivered through loaded leg joints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_half_stride_ppo import BATCH, PERIOD, REF, limits
from go2_knee_entry import build_knee_trial, standing_entries
from go2_loop_gait_metrics import MAX_CYCLE_NET_DEG, cycle_yaw
from go2_path28_gate import centered_cost, centered_pass, physical_pass

LEFT = np.array([1,-1,1,-1])
FRONT = np.array([1,1,-1,-1])


def middle_wave(phase, mean_shift, cosine, sine):
    """Angle and physical angular rate of a correction with flat, zero endpoints."""
    c1,c2=np.cos(phase),np.cos(2*phase)
    s1,s2=np.sin(phase),np.sin(2*phase)
    angle=mean_shift*(1-c1)+cosine*(c1-c2)+sine*(s1-.5*s2)
    rate=(2*np.pi/.48)*(mean_shift*s1+cosine*(-s1+2*s2)+sine*(c1-c2))
    return angle,rate


def terminal_pulse(phase, amplitude):
    """Zero-area second-half pulse with zero angle and rate at the handoff."""
    u=2*(phase-np.pi)
    active=(phase>np.pi)
    angle=amplitude*np.sin(u)**3
    rate=amplitude*(4*np.pi/.48)*3*np.sin(u)**2*np.cos(u)
    return active*angle,active*rate


class PlanarTracking:
    def __init__(self, trial, settings, kp, stop=None):
        self.stop = stop
        self.trial = trial
        self.params = np.repeat(settings,4,axis=0)
        self.wave = self.params[:,12:]
        self.params = self.params[:,:12]
        self.active = np.any(self.params != 0.,axis=1)
        self.kp = kp
        self.lo,self.hi = limits()

    def __call__(self,tick,quat,heading,command):
        plant=self.trial.plant
        position=plant.robot.get_pos().cpu().numpy()
        w,x,y,z=quat.T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if tick==0:
            self.origin=position.copy()
            self.initial=yaw.copy()
            self.previous=yaw.copy()
            self.memory=np.zeros_like(yaw)
            self.angle_sum=np.zeros_like(yaw)
            self.mean_trim=np.zeros_like(yaw)
            return command
        angle=np.arctan2(np.sin(yaw-self.initial),np.cos(yaw-self.initial))
        rate=np.arctan2(np.sin(yaw-self.previous),np.cos(yaw-self.previous))/.02
        self.previous=yaw.copy()
        stiffness,damping,ky,kv,kx,ref_speed,amp,lead,bias,first,second,ki=self.params.T
        phase=2*np.pi*(tick%PERIOD)/PERIOD
        if tick%PERIOD==0:
            self.memory=np.clip(self.memory-angle,-.3,.3)
        # The boundary integral aligns successive strides, while the periodic target allows yaw swing.
        ref=amp*np.sin(phase)+lead*(1-np.cos(phase))
        ref_rate=(2*np.pi/.48)*(amp*np.cos(phase)+lead*np.sin(phase))
        ref+=bias+np.where(tick<PERIOD,first,np.where(tick<2*PERIOD,second,0.))
        if self.wave.shape[1]:
            # All corrections and their slopes vanish at phase zero. The shape terms
            # have zero mean, so tuning them preserves the first target's zero mean.
            gain=self.wave[:,0]
            self.angle_sum+=np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))
            if tick%PERIOD==0:
                self.mean_trim=np.clip(self.mean_trim-gain*self.angle_sum/PERIOD,-.12,.12)
                self.angle_sum.fill(0)
            stage=min(tick//PERIOD,2)
            mean_shift=-(lead+bias+(first if stage==0 else second if stage==1 else 0.))+self.mean_trim
            cosine=self.wave[:,1+2*stage]
            sine=self.wave[:,2+2*stage]
            offset,offset_rate=middle_wave(phase,mean_shift,cosine,sine)
            ref+=offset
            ref_rate+=offset_rate
            if self.wave.shape[1]==9 and stage<2 and phase>np.pi:
                # Opposite lobes in the second half change the approach to handoff
                # without shifting the mean, angle, or slope at either endpoint.
                offset,offset_rate=terminal_pulse(phase,self.wave[:,7+stage])
                ref+=offset
                ref_rate+=offset_rate
        if self.stop is not None:
            command,ref_speed,ref,ref_rate,correction=self.stop.update(
                tick,heading,position,command,ref_speed,ref,ref_rate,self.initial,self.memory,ki,stiffness)
        torque=stiffness*(ref-angle)+damping*(ref_rate-rate)+ki*self.memory
        delta=position-self.origin
        side=-delta[:,0]*np.sin(heading)+delta[:,1]*np.cos(heading)
        vx,vy,_=plant.robot.get_vel().cpu().numpy().T
        along=vx*np.cos(heading)+vy*np.sin(heading)
        cross=-vx*np.sin(heading)+vy*np.cos(heading)
        fx=kx*(-ref_speed*min(tick/24,1.)-along)
        if self.stop is not None:
            fx+=correction
        fy=-ky*side-kv*cross
        # Express horizontal forces in the heading of the body.
        a=yaw-heading
        fx,fy=fx*np.cos(a)+fy*np.sin(a),-fx*np.sin(a)+fy*np.cos(a)
        robot=plant.robot
        raw=robot.get_contacts(with_entity=self.trial.probe.floor,is_padded=True)
        normal=raw['force_a'][...,2].abs()*raw['valid_mask']
        loads=torch.stack([(normal*((raw['link_a']==f.idx)|(raw['link_b']==f.idx))).sum(-1)
                           for f in plant.feet],-1).cpu().numpy()
        wt=loads/np.maximum(loads.sum(1,keepdims=True),1.)
        q=plant.joints()[0][:,ab.LEG_ORDER].reshape(-1,4,3)
        hip,thigh,calf=np.moveaxis(q,-1,0)
        sh,ch=np.sin(hip),np.cos(hip)
        foot_x=-.213*(np.sin(thigh)+np.sin(thigh+calf))
        depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
        fore=.1934*FRONT+foot_x
        left=.0465*LEFT+.0955*LEFT*ch+depth*sh
        cx=(wt*fore).sum(1)
        cy=(wt*left).sum(1)
        rx,ry=fore-cx[:,None],left-cy[:,None]
        inertia=(wt*(rx**2+ry**2)).sum(1)
        spin=np.clip((torque-cx*fy+cy*fx)/np.maximum(inertia,.012),-1600,1600)
        # A foot actuator pushes opposite the requested ground reaction.
        ax=-wt*(fx[:,None]-spin[:,None]*ry)
        ay=-wt*(fy[:,None]+spin[:,None]*rx)
        scale=np.minimum(1.,.7*loads/np.maximum(np.hypot(ax,ay),1e-8))
        if getattr(self.stop,'shear_caps',None) is not None:
            age=tick-self.stop.onsets
            braking=(age>=0)&(age<=42)
            if braking.any():
                from go2_stop28_shear import bounded_wrench
                idx=np.flatnonzero(braking)
                support=self.stop.support_xy[idx]
                preferred=np.stack((ax[idx],ay[idx]),axis=-1)+support
                side_arm=np.stack((-left[idx],fore[idx]),axis=-1)
                request=np.column_stack((-fx[idx],-fy[idx],-torque[idx]/.25))
                request[:,:2]+=support.sum(1)
                request[:,2]+=(side_arm*support).sum((1,2))/.25
                capacity=np.where(loads[idx]>1,loads[idx]*self.stop.shear_caps,0.)
                assigned,error,gap=bounded_wrench(preferred,capacity,fore[idx],left[idx],request)
                self.stop.shear_log[idx,age[idx]]=np.column_stack((error,gap))
                ax[idx],ay[idx]=np.moveaxis(assigned,-1,0)
                scale[idx]=1.
        ax*=scale
        ay*=scale
        # Transpose of the hip/thigh/calf planar foot Jacobian at the measured pose.
        jt=np.stack(((depth*ch-.0955*LEFT*sh)*ay,
                     -depth*ax+sh*foot_x*ay,
                     -.213*np.cos(thigh+calf)*ax-.213*sh*np.sin(thigh+calf)*ay),axis=-1)
        goals=REF+.25*command.numpy()
        updated=np.clip(goals+jt.reshape(-1,12)/self.kp,self.lo,self.hi)
        out=command.numpy().copy()
        out[self.active]=((updated[self.active]-REF)/.25).astype('f')
        return torch.from_numpy(out)


def report(run_dir):
    """Export matched direct and frozen-policy results for each recorded evaluation start."""
    choice=json.loads((run_dir/'candidate.json').read_text())['index']
    with (run_dir/'comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['bank','source','idle_tick','method','cycles','speed_m_s','max_boundary_yaw_deg',
                         'max_step_yaw_deg','max_cycle_mean_deg','max_path_cm','knee_min_cm','nonfoot_samples','passed'])
        for bank,ticks in [('selection',(78,84)),('holdout',(92,99)),('additional',(87,96)),('independent',(91,98)),('fresh',(64,85))]:
            path=run_dir/(bank+'.npz')
            if not path.exists():
                continue
            with np.load(path) as d:
                for method,j in [('direct',0),('corrected',choice if bank=='selection' else 1)]:
                    for lane in range(4):
                        writer.writerow([bank,lane//2+1,ticks[lane%2],method,d['rows'][j,lane,0],d['speed'][j,lane],
                                         max(abs(d['boundary'][:,j,lane])),max(abs(d['net'][:,j,lane])),
                                         max(abs(d['center'][:,j,lane])),100*d['path'][j,lane],100*d['knee'][j,lane],
                                         d['rows'][j,lane,4],d['passed'][j,lane]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','gait','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--rounds',type=int,default=18)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--replay',type=Path,help='Replay a frozen parameter vector from JSON')
    parser.add_argument('--nearby',action='store_true',help='Refine the current policy on two independent training banks')
    parser.add_argument('--mean-wave',type=Path,help='Freeze the existing 12 gains and optimize the mean-yaw waveform')
    parser.add_argument('--robust-wave',type=Path,help='Start waveform refinement at a frozen policy and screen across training banks')
    parser.add_argument('--terminal-wave',action='store_true',help='Fit localized first/second-cycle corrections on training starts')
    args=parser.parse_args()
    if args.mean_wave:
        args.nearby=True
    with np.load(args.source) as data:
        source=dict(data)
    with np.load(args.gait) as data:
        coeff=np.repeat(data['coeff'][28:29],BATCH,axis=0)
        gains=tuple(np.full(BATCH,data[k][28]) for k in ('kp','kd'))
        baseline=data['rows'][28]
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)
    def run(label,settings,cycles,record=False):
        ctrl=PlanarTracking(trial,settings,gains[0][0])
        _,rows=trial.measure(coeff,cycles,knee_metrics=True,tracking_gains=gains,command_filter=ctrl,record=record,record_lanes=8)
        _,net,center,_=cycle_yaw(trial.history,trial.h)
        net=net.reshape(cycles,BATCH,4)
        boundary=np.cumsum(net,axis=0)
        delta=trial.history[::PERIOD,:,:2]-trial.history[:1,:,:2]
        lat=(-delta[:,:,0]*np.sin(trial.h)+delta[:,:,1]*np.cos(trial.h)).reshape(cycles+1,BATCH,4)
        drift=abs(boundary).max(0)
        path=abs(lat).max(0)
        speed=-rows[:,:,1]
        knee=np.minimum(trial.knee_floor,trial.knee_sole).min(axis=(0,2)).reshape(BATCH,4)
        sole=trial.knee_floor[1:]-trial.knee_sole[1:]
        swing=(sole.reshape(cycles,2*PERIOD,BATCH,4,2).max(1).min(-1)>.01).mean(0)
        metrics=dict(cycles=rows[:,:,0],hits=rows[:,:,4],knee=knee,swing=swing,
                     path=path,speed=speed,step=abs(net).max(0),drift=drift,
                     center=abs(center.reshape(net.shape)).max(0),first=net[0],early=abs(net[:2]).max(0))
        physical=physical_pass(metrics,cycles)
        if args.mean_wave:
            passed=centered_pass(metrics,cycles,speed[0])
        else:
            passed=physical&(drift<=1)&(path<=.1)&(speed>=speed[0])
            if args.nearby:
                passed &= (metrics['step']<=MAX_CYCLE_NET_DEG)&(metrics['center']<=2.5)
        loss=centered_cost(metrics,cycles,speed[0],nearby=args.nearby,terminal=args.terminal_wave,
                           robust=args.robust_wave,mean_wave=args.mean_wave)
        if record:
            for j,method in enumerate(('direct','corrected')):
                sl=slice(4*j,4*j+4)
                streams={k:np.asarray(v)[:,sl] for k,v in trial.recording.items()}
                np.savez_compressed(args.out/f'{label}-{method}.npz',state=trial.history[:,sl],
                                    heading=trial.h[sl],entries=trial.entries,
                                    idle_ticks=[t+trial.warm for _,t in trial.entries],
                                    links=[link.name for link in trial.plant.robot.links],**streams)
        np.savez(args.out/(label+'.npz'),settings=settings,rows=rows,net=net,boundary=boundary,
                 center=center.reshape(net.shape),lat=lat,path=path,speed=speed,knee=knee,swing=swing,
                 physical=physical,passed=passed,loss=loss)
        j=1+loss[1:].argmin()
        print(label,j,'yaw/path/speed/score',drift[j].max(),path[j].max(),speed[j].min(),loss[j],flush=True)
        return loss,passed

    if args.replay:
        frozen=np.asarray(json.loads(args.replay.read_text())['parameters'])
        if len(frozen) in (19,21):
            args.mean_wave=args.replay
            args.nearby=True
        settings=np.repeat(frozen[None],BATCH,axis=0)
        settings[0]=0
        for name,split in [('selection','select'),('holdout','knee_holdout')]:
            trial.replay_entries(source,standing_entries(source,split))
            _,passed=run(name,settings,30,record=True)
            if not passed[1].all():
                return
        if args.mean_wave:
            trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in (87,96)])
            run('additional',settings,30)
        return

    rng=np.random.default_rng(3421)
    # Mechanical gains (Nm/rad, Nm s/rad, N/m, N s/m), speed and phase targets in SI.
    low=np.array([20,1,30,2,8,.72,-.09,-.09,-.13,-.12,-.12,0])
    high=np.array([1100,70,1600,150,140,1.05,.09,.09,.13,.12,.12,650])
    scale=(high-low)
    elite=np.array([[240,13,450,40,60,.87,0,0,0,0,0,100.]])
    if args.resume:
        with np.load(args.resume) as d:
            elite=d['settings'][1:][np.argsort(d['loss'][1:])[:(1 if args.nearby else 6)]]
    if args.mean_wave:
        base=np.asarray(json.loads(args.mean_wave.read_text())['parameters'])[:12]
        low=np.r_[base,.05,np.full(6,-.09)]
        high=np.r_[base,.85,np.full(6,.09)]
        scale=high-low
        elite=np.r_[base,.35,np.zeros(6)][None]
        if args.robust_wave:
            elite=np.asarray(json.loads(args.robust_wave.read_text())['parameters'])[None]
        if args.resume:
            with np.load(args.resume) as d:
                elite=d['settings'][[1+d['loss'][1:].argmin()]]
    if args.terminal_wave:
        base=elite[0].copy()
        low=np.r_[base,-.030,-.030]
        high=np.r_[base,.030,.030]
        low[13:17]-=.025
        high[13:17]+=.025
        scale=high-low
        elite=np.r_[base,0.,0.][None]
    archive=[]
    settings=np.zeros((BATCH,len(low)))
    for r in range(args.rounds):
        cycles=8 if r<7 else (15 if r<11 else 30)
        if args.nearby:
            ticks=(65,70) if r%2==0 else (73,88)
            if args.robust_wave:
                ticks=[(65,70),(73,88),(67,81),(76,90)][r%4]
            trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks])
        settings[1:]=elite[rng.integers(len(elite),size=BATCH-1)]
        sigma=.14 if r<7 else .08
        if args.nearby:
            sigma*=(.85 if r%3!=2 else .42) if args.mean_wave else (.20 if r%3!=0 else .45)
        if args.robust_wave:
            sigma*=1.8 if args.terminal_wave else .32
        settings[1:]+=scale*rng.normal(0,sigma*(.45 if r%3==2 else 1.),size=settings[1:].shape)
        settings[1:1+len(elite)]=elite
        settings[1:]=np.clip(settings[1:],low,high)
        loss,passed=run(f'train-{r:02}',settings,cycles)
        order=1+np.argsort(loss[1:])
        elite=settings[order[:5]].copy()
        if cycles==30 or args.robust_wave:
            archive.extend((loss[j],settings[j].copy()) for j in order[:6])
        if cycles==30 and passed[order[0]].all() and len(archive)>=12:
            break
    if args.mean_wave:
        # Freeze on the last training bank before any evaluation starts are opened.
        ranked=sorted(range(1,BATCH),key=lambda i:(not passed[i].all(),loss[i]))
        frozen=settings[ranked[0]].copy()
        if args.robust_wave:
            pool=[]
            for _,param in sorted(archive,key=lambda e:e[0]):
                if not any(np.array_equal(param,q) for q in pool):
                    pool.append(param)
                if len(pool)==BATCH-1:
                    break
            for j in range(1,BATCH):
                settings[j]=pool[(j-1)%len(pool)]
            costs=[]
            qualifies=np.ones(BATCH,dtype=bool)
            checks=[(65,70),(73,88),(67,81),(76,90),(82,94)]
            if args.terminal_wave:
                checks+=[(71,95),(77,97)]
            for ticks in checks:
                trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks])
                cost,passed=run(f'screen-{ticks[0]}',settings,30)
                costs.append(cost)
                qualifies &= passed.all(1)
            scores=np.max(costs,axis=0)+.25*np.mean(costs,axis=0)
            winner=min(range(1,BATCH),key=lambda j:(not qualifies[j],scores[j]))
            frozen=settings[winner].copy()
        settings[1:]=frozen
        (args.out/'candidate.json').write_text(json.dumps(dict(index=1,parameters=frozen.tolist()),indent=2))
        banks=[('selection',(78,84)),('holdout',(92,99)),('additional',(87,96))]
        if args.robust_wave:
            banks.append(('independent',(91,98)))
        if args.terminal_wave:
            banks.append(('fresh',(64,85)))
        for name,ticks in banks:
            trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks])
            run(name,settings,30,record=name=='holdout')
        report(args.out)
        return
    pool=sorted(archive,key=lambda e:e[0]) if archive else [(i,p) for i,p in enumerate(elite)]
    unique=[]
    for _,p in pool:
        if not any(np.array_equal(p,q) for q in unique):
            unique.append(p)
    for j in range(1,BATCH):
        settings[j]=unique[(j-1)%len(unique)]
    trial.replay_entries(source,standing_entries(source,'select'))
    loss,passed=run('selection',settings,30)
    with np.load(args.out/'selection.npz') as d:
        np.testing.assert_array_equal(d['rows'][0],baseline[:,:d['rows'].shape[-1]])
    j=min(range(1,BATCH),key=lambda i:(not passed[i].all(),loss[i]))
    print('selected',j,passed[j],flush=True)
    (args.out/'candidate.json').write_text(json.dumps(dict(index=j,parameters=settings[j].tolist()),indent=2))
    if passed[j].all():
        settings[1:]=settings[j].copy()
        trial.replay_entries(source,standing_entries(source,'knee_holdout'))
        _,test_pass=run('holdout',settings,30)
        if args.nearby and test_pass[1].all():
            trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in (87,96)])
            run('additional',settings,30)
    report(args.out)


if __name__=='__main__':
    main()
