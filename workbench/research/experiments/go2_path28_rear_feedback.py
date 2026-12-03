"""Sweep one cycle-mean heading gain on the direct-start Home backward gait."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, REF, limits, tables
from go2_cts_batch import foot_sample
from go2_knee_entry import build_knee_trial, standing_entries
from go2_loop_gait_metrics import cycle_yaw
from go2_start28_ppo import L


class RearStride:
    def __init__(self, gait, gains):
        rear = gait.reshape(PERIOD,4,3)[:,2:]
        thigh, calf = rear[...,1], rear[...,2]
        self.x = -L*(np.sin(thigh)+np.sin(thigh+calf))
        self.depth = L*(np.cos(thigh)+np.cos(thigh+calf))
        self.excursion = self.x-self.x.mean(0)
        self.gains = np.repeat(gains,4)
        self.total = np.zeros_like(self.gains)
        self.bias = self.total.copy()
        self.bounds = limits()

    def __call__(self, tick, quat, heading, command):
        phase = tick % PERIOD
        if tick:
            w,x,y,z = quat.T
            yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            relative = yaw-heading
            self.total += np.degrees(np.arctan2(np.sin(relative),np.cos(relative)))
            if phase == 0:
                self.bias = np.clip(self.gains*self.total/PERIOD,-.15,.15)
                self.total.fill(0)
        active = self.bias != 0
        if not active.any():
            return command
        offset = self.bias[active,None]*np.array([1.,-1.])*self.excursion[phase]
        foot_x = self.x[phase]+offset
        depth = self.depth[phase]
        flex = np.arccos(np.clip(np.hypot(foot_x,depth)/(2*L),0.,1.))
        idx = [7,8,10,11]
        goal = np.stack([np.arctan2(-foot_x,depth)+flex,-2*flex],axis=-1).reshape(-1,4)
        low,high = self.bounds
        values = (np.clip(goal,low[idx],high[idx])-REF[idx])/.25
        out=command.numpy().copy()
        out[np.ix_(active,idx)] = values
        return torch.from_numpy(out)


class EndpointBrake:
    """During the second half-stride, shear the loaded diagonal about the yaw axis."""

    def __init__(self, gait, gains, trial):
        leg = gait.reshape(PERIOD,4,3)
        thigh, calf = leg[...,1], leg[...,2]
        self.x = -L*(np.sin(thigh)+np.sin(thigh+calf))
        self.depth = L*(np.cos(thigh)+np.cos(thigh+calf))
        self.gains = np.repeat(gains,4)
        self.trial = trial
        self.bounds = limits()
        self.previous = None
        self.start = None

    def __call__(self, tick, quat, heading, command):
        phase = tick % PERIOD
        w,x,y,z = quat.T
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if tick == 0:
            self.start = yaw.copy()
        if self.previous is None:
            self.previous = yaw
        change = yaw-self.previous
        self.previous = yaw
        if phase < PERIOD//2:
            return command
        heading_error = yaw-self.start
        endpoint = np.degrees(np.arctan2(np.sin(heading_error),np.cos(heading_error))
                              + (PERIOD-phase)*np.arctan2(np.sin(change),np.cos(change)))
        plant = self.trial.plant
        _, load = foot_sample(plant.robot,self.trial.probe.floor,plant.feet)
        # Select the diagonal with the largest common load. Both feet must support it.
        pairs = np.array([[0,3],[1,2]])
        support = load[:,pairs].min(axis=2)
        pair = pairs[support.argmax(axis=1)]
        loaded = (support.max(axis=1)>1.) & (self.gains!=0)
        lanes = np.flatnonzero(loaded)
        if not len(lanes):
            return command
        feet = pair[lanes]
        shift = np.clip(self.gains[lanes]*endpoint[lanes],-.015,.015)
        dx = shift[:,None]*np.where(feet%2==0,-1.,1.)
        foot_x = self.x[phase,feet]+dx
        depth = self.depth[phase,feet]
        flex = np.arccos(np.clip(np.hypot(foot_x,depth)/(2*L),0.,1.))
        joints = feet[:,:,None]*3+np.array([1,2])
        goal = np.stack([np.arctan2(-foot_x,depth)+flex,-2*flex],axis=-1)
        low,high = self.bounds
        action = command.numpy().copy()
        action[lanes[:,None,None],joints] = (np.clip(goal,low[joints],high[joints])-REF[joints])/.25
        return torch.from_numpy(action)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('source','gait','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--endpoint-brake',action='store_true')
    a=ap.parse_args()
    with np.load(a.source) as data:
        source=dict(data)
    with np.load(a.gait) as data:
        coeff=np.repeat(data['coeff'][28:29],BATCH,axis=0)
        gains=tuple(np.full(BATCH,data[k][28]) for k in ('kp','kd'))
        baseline=data['rows'][28]
    strength=np.geomspace(.0003,.12,15)
    if a.endpoint_brake:
        strength=np.geomspace(.000025,.006,15)  # metres of foot displacement per degree
    grid=np.r_[0.,strength,-strength,0.]
    trial=build_knee_trial(source,standing_entries(source,'select'),BATCH)
    gait=tables(coeff)[0]
    control=EndpointBrake(gait,grid,trial) if a.endpoint_brake else RearStride(gait,grid)
    _,rows=trial.measure(coeff,30,knee_metrics=True,tracking_gains=gains,command_filter=control)
    np.testing.assert_array_equal(rows[0],baseline[:,:rows.shape[-1]])
    half,net,center,peak=cycle_yaw(trial.history,trial.h)
    net=net.reshape(30,BATCH,4)
    boundary=np.cumsum(net,axis=0)
    delta=trial.history[::PERIOD,:,:2]-trial.history[:1,:,:2]
    lateral=(delta[:,:,1]*np.cos(trial.h)-delta[:,:,0]*np.sin(trial.h)).reshape(31,BATCH,4)
    drift=abs(boundary).max(0)
    speed=-rows[:,:,1]
    path=abs(lateral).max(0)
    knee=np.minimum(trial.knee_floor,trial.knee_sole).min(axis=(0,2)).reshape(BATCH,4)
    sole=trial.knee_floor[1:]-trial.knee_sole[1:]
    swing=(sole.reshape(30,2*PERIOD,BATCH,4,2).max(1).min(-1)>.01).mean(0)
    from go2_knee_tracking_fit import MIN_SWING_FRACTION
    physical=(rows[:,:,0]==30)&(rows[:,:,4]==0)&(knee>=.15)&(swing>=MIN_SWING_FRACTION)
    guard=physical&(path<=.1)&(speed>=speed[0])
    passed=guard&(drift<=1)
    if a.endpoint_brake:
        first_half=half[0].reshape(BATCH,4)
        np.testing.assert_array_equal(first_half,np.broadcast_to(first_half[0],first_half.shape))
    else:
        np.testing.assert_array_equal(net[0],np.broadcast_to(net[0,0],net[0].shape))
    np.savez(a.out/'sweep.npz',grid=grid,net=net,boundary=boundary,center=center.reshape(net.shape),
             speed=speed,path=path,knee=knee,swing=swing,guard=guard,passed=passed,physical=physical)
    with (a.out/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['foot_offset_m_per_deg' if a.endpoint_brake else 'rear_stride_fraction_per_deg','source','idle_tick','speed_m_s','peak_lateral_cm',
                         'max_cumulative_yaw_deg','min_knee_cm','pass','first_net_deg','second_net_deg'])
        for j in range(len(grid)-1):
            for lane,(source_id,t) in enumerate(trial.entries):
                writer.writerow([grid[j],source_id+1,t+trial.warm,speed[j,lane],path[j,lane]*100,
                                 drift[j,lane],knee[j,lane]*100,passed[j,lane],net[0,j,lane],net[1,j,lane]])
    print('four-lane passes',passed[1:-1].all(1).sum(),flush=True)

if __name__=='__main__':
    main()
