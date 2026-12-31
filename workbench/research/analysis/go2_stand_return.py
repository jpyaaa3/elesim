"""Evaluate the complete one-second Stand window from 100 Hz physical observations."""
import numpy as np
from scipy.spatial.transform import Rotation


def realignments(load,feet,start):
    """Completed post-entry lifts with two unloaded samples and 5 mm rise."""
    per_foot=np.zeros(4,dtype=int)
    for leg in range(4):
        supported=load[start:,leg]>1.
        off=np.flatnonzero(supported[:-1]&~supported[1:])+1
        for first in off:
            touch=np.flatnonzero(supported[first:])
            if len(touch)==0:break
            end=first+touch[0]
            if end-first>=2 and feet[start+first:start+end,leg,2].max()-feet[start+first-1,leg,2]>=.005:
                per_foot[leg]+=1
    return int(np.count_nonzero(per_foot)),int(per_foot.sum())


def cycle_heading(orientation,heading,phase):
    yaw=np.rad2deg(np.unwrap(orientation)-heading)
    yaw-=360*np.round(yaw[0]/360)
    starts=range(2*((-int(phase))%24),len(yaw)-48,48)
    return yaw,max(abs(yaw[j+48]-yaw[j]) for j in starts),max(abs(yaw[j:j+49].mean()) for j in starts)


def compare_stand(data, reference, rows):
    body = data['body']
    frames, lanes = body.shape[:2]
    if frames!=221 or len(rows)!=lanes:
        raise ValueError('Expected one complete 2.20 s trace per brake request')
    rotations = Rotation.from_quat(body[:,:,[4,5,6,3]].reshape(-1,4))
    relative = data['feet'] - body[:,:,:3][:,:,None,:]
    local = np.einsum('tnji,tnfj->tnfi', rotations.as_matrix().reshape(frames,lanes,3,3), relative)
    foot = np.linalg.norm(local[...,:2] - reference['feet'][:,:2],axis=-1).max(-1)
    height = np.abs(body[:,:,2]-reference['body'][2])
    rpy=rotations.as_euler('xyz').reshape(frames,lanes,3)
    tilt = rpy[:,:,:2] - reference['rpy'][:2]
    tilt = np.rad2deg(np.abs(np.arctan2(np.sin(tilt),np.cos(tilt)))).max(-1)
    joints = np.rad2deg(np.abs(data['joints']-reference['joints'])).max(-1)
    stationary = (data['loads']>1).all(-1) & (np.linalg.norm(body[:,:,7:9],axis=-1)<=.03)
    position_ok = (foot<=.01)&(height<=.01)&(tilt<=1.)&(joints<=3.)
    for i,row in enumerate(rows):
        good = stationary[:,i] & position_ok[:,i] & data['stand_owner'][:,i]
        start = next((t for t in range(121) if good[t:t+101].all() and
                      np.linalg.norm(body[t:t+101,i,:2]-body[t,i,:2],axis=-1).max()<=.01),None)
        landed = (data['loads'][:,i]>1)
        t0 = np.flatnonzero(data['aligning'][:,i])
        extra = 0 if not len(t0) else int((~landed[t0[0]:-1]&landed[t0[0]+1:]).sum())
        count,steps=realignments(data['loads'][:,i],data['feet'][:,i],t0[0]) if len(t0) else (0,0)
        distance_ok = False
        if start is not None:
            heading = data['heading'][i]
            displacement = body[start,i,:2]-body[0,i,:2]
            distance = data['travel_sign'] * (displacement @ [np.cos(heading),np.sin(heading)])
            distance_ok = abs(distance-float(row['target_m'])) <= .05
        yaw,net,mean=cycle_heading(rpy[:,i,2],data['heading'][i],data['command_phase'][i])
        hold_yaw=max(abs(yaw[start:start+101])) if start is not None else np.inf
        row.update(realigned_feet=count,realignment_steps=steps,stand_cycle_net_deg=net,stand_cycle_mean_deg=mean,stand_s='' if start is None else start*.01, extra_landings=extra,
                   final_foot_error_cm=foot[-1,i]*100,final_height_error_cm=height[-1,i]*100,
                   final_tilt_error_deg=tilt[-1,i],final_joint_error_deg=joints[-1,i],
                   stand_and_brake_pass=bool(row['passed'] and distance_ok and start is not None and net<=.25 and mean<=.5 and hold_yaw<=.5))
