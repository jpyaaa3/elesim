"""Fit a mirrored Home-backward loop with clearance and cycle heading objectives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, REF, Trials, feasible, limits, tables
from go2_half_stride_heading import update_mean
from go2_half_stride_refine import entries_for
from go2_loop_gait_metrics import FloorProbe, cycle_yaw

DT = .02
TRAIN_CYCLES = 8
CLEARANCE = .020
NET_DEG = 1.
CENTER_DEG = 2.5
MIN_SPEED = .64
CONTACT_FORCE = 1.
FIELDS = ('cycles', 'speed', 'minimum_gap_m', 'minimum_ground_m', 'contact_samples',
          'peak_force_n', 'mean_abs_net_deg', 'max_abs_net_deg', 'tail_center_deg',
          'tail_mean_abs_center_deg', 'peak_yaw_deg', 'final_lateral_m')


class ClearanceTrials(Trials):
    def __init__(self, source, entries, batch=BATCH):
        super().__init__(source, entries, batch)
        self.probe = FloorProbe(self.plant)
        self.lo, self.hi = limits()

    def measure(self, coeff, cycles, *, record=False, knee_metrics=False, record_lanes=8,
                tracking_gains=None, startup_goals=None, phase_probe=None, command_filter=None, final_goal_filter=None):
        plant = self.plant
        goals = tables(coeff)
        if not ((goals >= self.lo).all() and (goals <= self.hi).all()):
            raise ValueError('Joint goal exceeds URDF limits')
        actions = np.repeat(((goals-REF)/.25).astype('f'), 4, axis=0)
        actions = torch.from_numpy(actions.transpose(1,0,2).copy())
        prefix = None
        if startup_goals is not None:
            prefix = np.asarray(startup_goals)
            if (prefix.ndim != 3 or prefix.shape[1:] != (len(coeff)*4, 12)
                    or not 0 < len(prefix) <= cycles*PERIOD
                    or not ((prefix >= self.lo) & (prefix <= self.hi)).all()):
                raise ValueError('Invalid time-by-lane leg targets for startup')
            prefix = torch.from_numpy(((prefix-REF)/.25).astype('f'))
        gains = {}
        if tracking_gains is not None:
            for name, values in zip(('kp','kd'), tracking_gains, strict=True):
                value = np.asarray(values, dtype=float)
                if value.shape != (len(coeff),) or not np.isfinite(value).all() or (value<=0).any():
                    raise ValueError('Expected one finite positive tracking gain per gait table')
                gains[name] = np.repeat(value,4)[:,None]
        if final_goal_filter is not None:
            gains["final_goal_filter"]=final_goal_filter
        plant.scene.reset(self.bank)
        plant.robot.control_dofs_position(plant.targets, dofs_idx_local=plant.arms)
        np.testing.assert_allclose(plant.robot.get_qpos().cpu().numpy(), self.q, atol=1e-6, rtol=0)
        np.testing.assert_allclose(plant.robot.get_dofs_velocity().cpu().numpy(), self.dq, atol=1e-5, rtol=0)
        states, gaps, grounds, loads, contacts, positions, rotations = [], [], [], [], [], [], []
        knee_sole, knee_floor = [], []
        foot_loads, foot_positions = [], []
        if record and knee_metrics:
            from go2_cts_batch import foot_sample
        if knee_metrics:
            _, _, initial_sole, initial_floor = self.probe.geometry(knee_metrics=True)
            knee_sole.append(initial_sole)
            knee_floor.append(initial_floor)

        def support():
            if phase_probe is not None:
                phase_probe.physics(plant, self.probe.floor)
            points, force = self.probe.contacts()
            contacts.append(points)
            loads.append(force)
            if record and knee_metrics:
                pos, load = foot_sample(plant.robot, self.probe.floor, plant.feet)
                foot_positions.append(pos[:record_lanes])
                foot_loads.append(load[:record_lanes])
            if record or knee_metrics:
                gap, ground, *knees = self.probe.geometry(knee_metrics=knee_metrics)
                gaps.append(gap)
                grounds.append(ground)
                if knee_metrics:
                    knee_sole.append(knees[0])
                    knee_floor.append(knees[1])

        for tick in range(cycles*PERIOD+1):
            pos, quat, _, vel, omega = plant.state()
            states.append(np.column_stack((pos,quat,vel,omega)))
            if phase_probe is not None:
                phase_probe.control(tick, plant, vel, omega)
            if record:
                positions.append(plant.robot.get_links_pos().cpu().numpy()[:record_lanes].copy())
                rotations.append(plant.robot.get_links_quat().cpu().numpy()[:record_lanes].copy())
            if tick < cycles*PERIOD:
                command = prefix[tick] if prefix is not None and tick < len(prefix) else actions[tick%PERIOD]
                if command_filter is not None:
                    command = command_filter(tick, quat, self.h, command)
                tick_gains=gains
                if hasattr(final_goal_filter,'gains_at'):
                    kp,kd=final_goal_filter.gains_at(tick,gains['kp'],gains['kd'])
                    tick_gains=dict(gains,kp=kp,kd=kd)
                plant.tick(command,False,after_step=support,**tick_gains)
                if not (record or knee_metrics):
                    gap, ground = self.probe.geometry()
                    gaps.append(gap)
                    grounds.append(ground)
        self.history = state = np.stack(states)
        gap_m, ground_m, force_n, contact_count = map(np.stack,(gaps,grounds,loads,contacts))
        self.knee_sole = np.stack(knee_sole) if knee_metrics else None
        self.knee_floor = np.stack(knee_floor) if knee_metrics else None
        self.recording = None
        if record:
            self.recording = dict(pos=positions,quat=rotations,gap_m=gap_m[:,:record_lanes],
                                  knee_ground_m=ground_m[:,:record_lanes],nonfoot_force_n=force_n[:,:record_lanes],
                                  nonfoot_contact_points=contact_count[:,:record_lanes])
            if knee_metrics:
                self.recording.update(knee_sole_m=self.knee_sole[:,:record_lanes],
                                      knee_center_floor_m=self.knee_floor[:,:record_lanes],
                                      foot_loads_n=np.stack(foot_loads),
                                      foot_centers_m=np.stack(foot_positions))
        return scores(state, self.h, gap_m, ground_m, force_n, cycles)


def scores(state, heading, gap, ground, force, cycles):
    _, net, center, peak = cycle_yaw(state,heading,period=PERIOD)
    tilt = 1-2*np.sum(state[:,:,4:6]**2,axis=2)
    fell = (tilt<=.5)|(state[:,:,2]<.15)
    first = np.where(fell.any(0),fell.argmax(0),cycles*PERIOD+1)
    done = (first-1)//PERIOD
    alive = np.arange(1,cycles+1)[:,None]<=done
    xy = state[:,:,:2]-state[:1,:,:2]
    along = -(xy[:,:,0]*np.cos(heading)+xy[:,:,1]*np.sin(heading))
    side = xy[:,:,1]*np.cos(heading)-xy[:,:,0]*np.sin(heading)
    progress = np.diff(along[::PERIOD],axis=0)/(PERIOD*DT)
    stride_gap = gap.reshape(cycles,-1,*gap.shape[1:]).min(axis=(1,3))
    stride_force = force.reshape(cycles,-1,force.shape[1])
    hit = (stride_force>CONTACT_FORCE).sum(1)
    deficit = np.maximum(CLEARANCE-stride_gap,0)
    # Weight the net change above transient yaw. A biased but steady gait still pays for its mean.
    center_cost = np.log1p(abs(center)/CENTER_DEG)
    yaw_cost = np.log1p(abs(net)/NET_DEG)
    swing_cost = np.maximum(peak-8.,0)/8.
    back = np.clip(progress/.8,0,1)
    reward = (alive*(1.4*back - .8*abs(progress-.8)
                     - 1.5*deficit/CLEARANCE - .40*np.log1p(hit)
                     - .50*yaw_cost - .25*center_cost - .03*swing_cost)).mean(0)
    reward -= 3.*(1-done/cycles)
    reward -= 2.*np.maximum(MIN_SPEED-(progress*alive).sum(0)/np.maximum(done,1),0)
    end = np.minimum(first-1,cycles*PERIOD)
    before = np.arange(len(gap))[:,None] < end[None,:]*(len(gap)//(cycles*PERIOD))
    force_before = np.arange(len(force))[:,None] < end[None,:]*2
    minimum_gap = np.where(before[:,:,None],gap,np.inf).min(axis=(0,2))
    minimum_ground = np.where(before[:,:,None],ground,np.inf).min(axis=(0,2))
    lanes = np.arange(len(done))
    tail = np.maximum(0,done-5)[None,:] <= np.arange(cycles)[:,None]
    tail &= alive
    values = (done,-along[done*PERIOD,lanes]/(np.maximum(done,1)*PERIOD*DT),
              minimum_gap,minimum_ground,((force>CONTACT_FORCE)&force_before).sum(0),
              np.where(force_before,force,0).max(0),(abs(net)*alive).sum(0)/np.maximum(done,1),
              np.where(alive,abs(net),0).max(0),
              (center*tail).sum(0)/np.maximum(tail.sum(0),1),
              (abs(center)*tail).sum(0)/np.maximum(tail.sum(0),1),
              np.where(alive,peak,0).max(0),side[done*PERIOD,lanes])
    return reward.reshape(-1,4),np.stack(values,axis=1).reshape(-1,4,len(FIELDS))


def rank(rows, cycles):
    speed_floor = max(0., MIN_SPEED+rows[:,1].max())
    deficit = max(0., CLEARANCE-rows[:,2].min())
    net = rows[:,6].max()
    center = rows[:,9].max()
    hits = rows[:,4].max()
    # Failed rollouts and support by non-foot links take priority over yaw.
    return (cycles-rows[:,0].min(), hits>0, speed_floor>0,
            4.*np.log1p(hits)+2.*speed_floor/MIN_SPEED + deficit/CLEARANCE
            + net/NET_DEG + .45*center/CENTER_DEG + .10*rows[:,7].max()/NET_DEG)


def save_table(path, coeff):
    np.savez(path,coeff=coeff,half_goal_rad=tables(coeff[None])[0,:PERIOD//2])


def extension_seed(trial, initial, out):
    # Keep the command smooth and mirrored while extending the front calf near
    # the baseline's low-clearance phase. Probe small changes in knee height too.
    offsets=[]
    for phase in (7,10):
        angle=2*np.pi*phase/PERIOD
        bump=np.array([.375,.5*np.sin(angle),.5*np.cos(angle),
                       .125*np.sin(2*angle),.125*np.cos(2*angle)])
        for calf in (.03,.06,.09,.12):
            for thigh in (-.025,0.,.025,.05):
                offset=np.zeros_like(initial)
                offset[:,1]=thigh*bump
                offset[:,2]=calf*bump
                offsets.append(offset)
    coeff=feasible(initial+np.stack(offsets))
    _,rows=trial.measure(coeff,TRAIN_CYCLES)
    np.savez(out/'extension-probe.npz',coeff=coeff,rows=rows)
    idx=min(range(len(coeff)),key=lambda i:rank(rows[i],TRAIN_CYCLES))
    if rank(rows[idx],TRAIN_CYCLES)<rank(trial.measure(
        np.repeat(initial[None],BATCH,axis=0),TRAIN_CYCLES
    )[1][0],TRAIN_CYCLES):
        initial=coeff[idx]
    save_table(out/'extension-seed.npz',initial)
    print('extension probe',idx,rank(rows[idx],TRAIN_CYCLES),flush=True)
    return initial


def train(trial, initial, mean, optimizer, out, updates, std, seed):
    rng=torch.Generator().manual_seed(seed)
    archive=[]
    _, baseline = trial.measure(np.repeat(initial[None],BATCH,axis=0),TRAIN_CYCLES)
    print('initial',baseline[0].tolist(),flush=True)
    for update in range(1,updates+1):
        old=mean.detach().clone()
        samples=old+torch.randn((BATCH,30),generator=rng)
        coeff=feasible(initial+std*samples.numpy().reshape(BATCH,5,6))
        returns,rows=trial.measure(coeff,TRAIN_CYCLES)
        objective=torch.as_tensor(.65*returns.mean(1)+.35*returns.min(1),dtype=torch.float32)
        update_mean(mean,optimizer,samples,old,objective)
        archive.extend((rank(row,TRAIN_CYCLES),c.copy()) for row,c in zip(rows,coeff))
        archive.sort(key=lambda item:item[0])
        archive=archive[:BATCH-2]
        np.savez(out/f'update-{update:02d}.npz',coeff=coeff,returns=returns,rows=rows)
        print(update,archive[0][0],int((rows[:,:,4].max(1)==0).sum()),flush=True)
    center=feasible(initial[None]+std*mean.detach().numpy().reshape(1,5,6))[0]
    np.savez(out/'shortlist.npz',coeff=np.stack([initial,center]+[entry[1] for entry in archive]))


def evaluate(trial,initial,path,out):
    with np.load(path) as d:
        chosen=d['coeff']
        np.testing.assert_array_equal(d['half_goal_rad'],tables(chosen[None])[0,:PERIOD//2])
    batch=np.stack([initial,chosen]* (BATCH//2))
    _,rows=trial.measure(batch,30,record=True)
    np.testing.assert_array_equal(trial.history[0,:4],trial.history[0,4:8])
    half,net,center,peak=cycle_yaw(trial.history,trial.h)
    with (out/'comparison.csv').open('w',newline='') as f, (out/'cycle-heading.csv').open('w',newline='') as g:
        writer=csv.writer(f)
        writer.writerow(['table','entry_tick',*FIELDS])
        cycle_writer=csv.writer(g)
        cycle_writer.writerow(['table','entry_tick','cycle','first_half_yaw_deg','second_half_yaw_deg',
                               'net_yaw_deg','mean_yaw_deg','peak_yaw_deg'])
        for idx,label in enumerate(('before','after')):
            for n,(_,entry) in enumerate(trial.entries):
                writer.writerow([label,entry,*rows[idx,n]])
                lane=idx*4+n
                for cycle in range(int(rows[idx,n,0])):
                    cycle_writer.writerow([label,entry,cycle+1,*half[2*cycle:2*cycle+2,lane],
                                           net[cycle,lane],center[cycle,lane],peak[cycle,lane]])
            folder=out/label
            folder.mkdir(exist_ok=True)
            subset=slice(idx*4,(idx+1)*4)
            streams={key:np.asarray(value)[:,subset] for key,value in trial.recording.items()}
            np.savez_compressed(folder/'trace.npz',state=trial.history[:,subset],heading=trial.h[subset],
                                entries=trial.entries,links=[link.name for link in trial.plant.robot.links],
                                half_goal_rad=tables(batch[idx:idx+1])[0,:PERIOD//2],**streams)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','initial','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('phase',choices=('train','select','evaluate'))
    parser.add_argument('--updates',type=int,default=24)
    parser.add_argument('--std',type=float,default=.020)
    parser.add_argument('--seed',type=int,default=20261204)
    parser.add_argument('--extension-seed',action='store_true')
    parser.add_argument('--shortlist',type=Path,action='append',default=[])
    parser.add_argument('--selected',type=Path)
    args=parser.parse_args()
    with np.load(args.initial) as d:
        initial=d['coeff']
    with np.load(args.source) as d:
        source=dict(d)
    args.output.mkdir(exist_ok=True,parents=True)
    mean=torch.nn.Parameter(torch.zeros(30))
    optimizer=torch.optim.Adam([mean],lr=.15)
    split={'train':'train','select':'select','evaluate':'fresh'}[args.phase]
    trial=ClearanceTrials(source,entries_for(source,split))
    if args.phase=='train':
        (args.output/'settings.json').write_text(json.dumps(dict(seed=args.seed,updates=args.updates,
            std=args.std,minimum_gap_m=CLEARANCE,net_scale_deg=NET_DEG,center_scale_deg=CENTER_DEG,
            min_speed_mps=MIN_SPEED)))
        if args.extension_seed:
            initial=extension_seed(trial,initial,args.output)
        train(trial,initial,mean,optimizer,args.output,args.updates,args.std,args.seed)
    elif args.phase=='select':
        winner=None
        for path in args.shortlist:
            with np.load(path) as d:
                coeff=d['coeff']
            _,rows=trial.measure(coeff,30)
            for i in range(1,len(coeff)):
                ranking=rank(rows[i],30)
                key=(*ranking[:3],rows[i,:,2].min()<CLEARANCE,ranking[-1])
                if winner is None or key<winner[0]:
                    winner=(key,coeff[i],path,i)
            np.savez(args.output/f'{path.parent.name}-selection.npz',coeff=coeff,rows=rows)
        save_table(args.output/'selected.npz',winner[1])
        print('selected',winner[0],winner[2],winner[3],flush=True)
    else:
        evaluate(trial,initial,args.selected,args.output)


if __name__=='__main__':
    main()
