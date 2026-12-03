"""Rewards used by the collector and paired deterministic physical endpoints."""
import numpy as np
from go2_reward_audit import forward_alignment_metrics, k, yaw, planted_score, trim_quality, motion, signed_progress, motion_segment_score


def tick_returns(quality,gamma,*,progress=None,speed=None,contact=None):
    steps = np.arange(1,len(quality)+1)
    score = np.cumsum(quality)/steps
    if progress is not None:
        score = np.array([motion_segment_score(p,abs(speed)*.02*t,q)
                          for p,t,q in zip(progress,steps,score)])
    if contact is not None:
        score -= 10.*np.logical_or.accumulate(~contact)
    return np.diff(score,prepend=0.) / gamma**(steps-1)


def analyze(data,gamma,*,walking_alignment=False):
    m = int(data['motion'])
    rows, reward = [], []
    for lane,(mode,vx,vy) in enumerate(data['cases']):
        mode = int(mode)
        state = data['state'][:,lane]
        h = yaw(state[:,3:7])
        c,s = np.cos(h[0]),np.sin(h[0])
        delta = state[:,:2]-state[0,:2]
        body = delta @ np.array([[c,-s],[s,c]])
        tilt = np.rad2deg(np.arccos(np.clip(1-2*np.sum(state[:,4:6]**2,axis=1),-1,1)))
        fell = bool(np.any((tilt>=60)|(state[:,2]<.15)))
        row = dict(pose='home' if lane<len(data['cases'])//2 else 'capture',mode=mode,
                   command=float(vx),dy=float(vy),fall=fell)
        if mode == 3:
            distance = np.hypot(vx,vy)
            ramp = 20 if vx>0 else 50
            u = np.minimum(np.arange(1,len(state))/ramp,1.)[:,None]
            error = np.linalg.norm(state[1:,:2]-state[0,:2]-u*(data['target'][lane]-state[0,:2]),axis=1)
            feet = data['feet'][:,lane]-data['anchor'][lane]
            foot = np.linalg.norm(feet,axis=-1).reshape(-1,2,4).max(axis=(1,2))
            contact = (data['loads'][:,lane]>1.).reshape(-1,2,4).all(axis=(1,2))
            quality = planted_score(6*k(error,.008)+k(h[1:]-h[0],np.deg2rad(3)),foot,contact)
            quality = trim_quality(quality,error,distance,ramp)
            rewards = tick_returns(quality,gamma,contact=contact)
            # Same ramp plus 1 s hold as the original planted reference.
            end = ramp+50
            row.update(endpoint_error_m=float(error[end-1]),foot_m=float(foot[:end].max()),
                       lost_ticks=int((~contact[:end]).sum()))
        else:
            cmd = np.zeros(3); cmd[mode] = vx
            if walking_alignment:
                aligned = forward_alignment_metrics(state[:m+1], mode)
                row.update(max_heading_error_deg=aligned['max_heading_error_deg'],
                           max_cross_velocity_m_s=aligned['max_body_side_m_s'],
                           aligned=aligned['forward_aligned'],
                           signed_steady_speed_m_s=float(np.sign(vx)*state[50:m,7+mode].mean()),
                           cross_track_m=float(abs(body[:m+1,1-mode]).max()))
            elif mode == 0 and vx > 0 and vy == 0:
                row.update(forward_alignment_metrics(state[:m+1]))
            quality = motion(state,0,m,cmd,walking_alignment=walking_alignment)
            along = np.sign(vx)*(h[1:m+1]-h[0] if mode==2 else body[1:m+1,mode])
            moving = tick_returns(quality,gamma,progress=along,speed=vx)
            stop = np.linalg.norm(state[m+1:,:2]-state[m,:2],axis=1)
            post = state[m+1:]
            quality = (4*k(stop,.025)+3*k(np.linalg.norm(post[:,7:9],axis=1),.025)
                       +2*k(post[:,12],.05)+k(h[m+1:]-h[m],np.deg2rad(5)))
            rewards = np.r_[moving,tick_returns(quality,gamma)]
            row.update(steady_vx=float(state[50:m,7].mean()),along=float(along[-1]),
                       distance_error=float(abs(along[-1]-abs(vx)*.02*m)),
                       lateral_m=float(abs(body[:m+1,1]).max()),stop_m=float(stop.max()),
                       center_m=float(np.linalg.norm(delta[:m+1],axis=1).max()))
        rows.append(row)
        reward.append(rewards)
    return np.stack(reward,axis=1),rows


def gates(before,after,cfg):
    def field(rows,field,mode,speed=None):
        return np.array([r[field] for r in rows if r['mode']==mode and
                         (speed is None or r['command']==speed)])
    def ratio_each(key,mode,limit,speed=None):
        return bool(np.all(field(after,key,mode,speed)<=limit*field(before,key,mode,speed)))
    def ratio_mean(key,mode,limit):
        return bool(field(after,key,mode).mean()<=limit*field(before,key,mode).mean())
    return dict(forward_speed=bool(np.all(field(after,'steady_vx',0,1.)>=cfg['forward_speed_min_m_s_per_pose'])),
                forward_alignment=all(r['forward_aligned'] for r in after
                                      if r['mode']==0 and r['command']>0 and r['dy']==0),
                forward_path=ratio_each('lateral_m',0,cfg['forward_max_lateral_and_stop_ratio_per_pose'],1.),
                forward_stop=ratio_each('stop_m',0,cfg['forward_max_lateral_and_stop_ratio_per_pose'],1.),
                lateral_signs=int((field(after,'along',1)>0).sum())==cfg['lateral_correct_signs_of_four'],
                lateral_distance=ratio_mean('distance_error',1,cfg['lateral_mean_distance_error_ratio']),
                pivot_angle=bool(np.all(field(after,'along',2)>=cfg['pivot_min_signed_angle_fraction_of_baseline_each']*field(before,'along',2))),
                pivot_center=ratio_mean('center_m',2,cfg['pivot_mean_center_and_stop_ratio']),
                pivot_stop=ratio_mean('stop_m',2,cfg['pivot_mean_center_and_stop_ratio']),
                trim_error=ratio_mean('endpoint_error_m',3,cfg['trim_mean_endpoint_error_ratio']),
                trim_contact=int(field(after,'lost_ticks',3).sum())==cfg['trim_contact_losses'],
                trim_foot=bool(np.all(field(after,'foot_m',3)<=field(before,'foot_m',3)+cfg['trim_max_foot_excursion_increase_m'])),
                falls=sum(r['fall'] for r in after)==cfg['falls'])
