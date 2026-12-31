"""Read-only first-breach and contact geometry audit for the novel W and S stops.

No runtime imports, simulator reset, replanning, observation edits or scoring
changes. A sphere's rolling velocity is a kinematic diagnostic only. The gate
always uses center displacement from the beginning of uninterrupted contact.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .go2_repair_home import inspect

FEET = ('FL','FR','RL','RR')


def anchors_and_travel(positions, loads):
    loaded = loads>1.
    renew = np.ones_like(loaded)
    renew[1:] = ~(loaded[:-1] & loaded[1:])
    anchors = np.maximum.accumulate(np.where(renew,np.arange(len(loads))[:,None],0),axis=0)
    displacement = 1000.*(positions-positions[anchors,np.arange(4)])
    return anchors,displacement


def rolling(z, stop, start, anchors):
    """Integrate the no-slip motion of the sphere center on horizontal ground.

    A 22 mm sphere with world angular increment dθ would roll by
    22*(dθ_y, -dθ_x) mm. This approximation ignores substep compliance
    and is never subtracted from the pass metric. Check orientation against
    the 25 Hz recorded link rotations before using 100 Hz joint kinematics.
    """
    q = stop[:,20:32].reshape(-1,3,4)
    body = Rotation.from_euler('xyz',stop[:,4:7],degrees=True)
    links = list(z['links'])
    recorded = z['quat']
    result = np.zeros((len(stop),4,2))
    error = 0.
    for i,name in enumerate(FEET):
        foot = body*Rotation.from_euler('x',q[:,0,i])*Rotation.from_euler('y',q[:,1,i]+q[:,2,i])
        frames = np.arange((-start)%4,len(stop),4)
        quat = recorded[(start+frames)//4,links.index(name+'_foot')]
        observed = Rotation.from_quat(quat[:,[1,2,3,0]])
        error = max(error,float((foot[frames]*observed.inv()).magnitude().max()))
        rot = (foot[1:]*foot[:-1].inv()).as_rotvec()
        result[1:,i] = np.cumsum(22.*rot[:,[1,0]]*[1.,-1.],axis=0)
    if error>1.e-5:
        raise ValueError('Foot orientation disagrees with recorded quaternions')
    return result-result[anchors,np.arange(4)],error


def events(anchors,delta,roll,loads):
    slips = np.linalg.norm(delta,axis=-1)
    records = []
    for i,name in enumerate(FEET):
        for a in np.unique(anchors[slips[:,i]>10.,i]):
            interval = np.flatnonzero(anchors[:,i]==a)
            t = interval[slips[interval,i]>10.][0]
            peak = interval[slips[interval,i].argmax()]
            records.append(dict(foot=name,anchor=int(a),first=int(t),peak=int(peak),
                                last=int(interval[-1]),prior_mm=slips[t-1,i],first_mm=slips[t,i],
                                peak_mm=slips[peak,i],step_mm=np.linalg.norm(delta[t,i]-delta[t-1,i]),
                                first_xy=delta[t,i].tolist(),peak_xy=delta[peak,i].tolist(),
                                first_roll_mm=np.linalg.norm(roll[t,i]),
                                first_residual_mm=np.linalg.norm(delta[t,i]-roll[t,i]),
                                first_load_N=loads[t,i]))
    return sorted(records,key=lambda e:e['first'])


def neutral_fit(z,stop,anchors,feet):
    """Find a translation of the exact, level reference at the initial heading.

    Intersect the four admissible foot disks with the original 50 mm distance
    band and 100 mm lateral corridor. A failure of this stronger diagnostic
    does not imply failure of the measured Stand with its actual tolerances.
    """
    h = float(z['r_heading'])
    axes = np.array([[np.cos(h),np.sin(h)],[-np.sin(h),np.cos(h)]])
    nominal = Rotation.from_euler('xyz', [*z['r_ref_rpy'][:2],0.]).apply(z['r_ref_feet'])[:,:2]
    final = 1000.*(feet[anchors[-1],np.arange(4)]-stop[0,1:3])@axes.T
    centers = final-1000.*nominal
    along = .48*1000.*(stop[0,14:16]@axes[0])
    side = 1000.*((stop[0,1:3]-z['rows'][0,1:3])@axes[1])
    bounds = [(along-50.,along+50.),(-100.-side,100.-side),(0.,None)]
    def margins(x):
        return x[2]-np.linalg.norm(centers-x[:2],axis=1)
    start = np.r_[centers.mean(0),np.ptp(centers,axis=0).sum()+1.]
    optimum = minimize(lambda x:x[2],start,method='SLSQP',bounds=bounds,
                       constraints={'type':'ineq','fun':margins},tol=1.e-8)
    if not optimum.success or margins(optimum.x).min()<-1.e-6:
        raise ValueError('Failed to establish reference footprint bound')
    distance = np.linalg.norm(centers-optimum.x[:2],axis=1)
    return dict(final_touchdowns=anchors[-1].tolist(),neutral_front_mm=1000.*np.linalg.norm(
                    nominal[0]-nominal[1]),actual_front_anchors_mm=np.linalg.norm(final[0]-final[1]),
                center_xy_mm=optimum.x[:2].tolist(),max_to_nominal_mm=distance.max(),
                nominal_touchdown_shift_mm=np.maximum(0.,distance-10.).tolist())


def forward(z,delta,feet,first,servo):
    i = FEET.index(first['foot'])
    t = first['first']
    if not (first['anchor']<servo<t):
        raise ValueError('First W breach does not straddle the handoff')
    parked = 1000.*(feet[servo:t+1,i]-feet[servo,i])
    # StandTrajectory initializes previous_feet to the handoff position.
    # The existing anticipation is 25 ms, with a 0.6 m/s velocity cap.
    velocity = np.diff(parked,axis=0,prepend=parked[:1])/.01
    lead = .025*np.clip(velocity,-600.,600.)
    def trigger(origin):
        over = np.flatnonzero(np.linalg.norm(origin+lead,axis=1)>6.)
        return int(servo+over[0]) if len(over) else None
    full = delta[servo:t+1,i]
    log = z['r_landing']
    active = log[np.flatnonzero(log[:,3])[0]]
    return dict(shift_at_handoff_mm=np.linalg.norm(full[0]),at_anchor_plus_30ms_xy=
                delta[first['anchor']+3,i].tolist(),seen_at_failure_mm=np.linalg.norm(parked[-1]),
                threshold_from_reset=trigger(parked),threshold_with_anchor=trigger(full),
                first_descent_request=int(round(active[0]*100)),lowered_foot=FEET[int(active[1])])


def backward(z,stop,n,delta,first,servo,stand):
    i = FEET.index(first['foot'])
    a,t = first['anchor'],first['first']
    if t>=servo:
        raise ValueError('First S breach is outside torque control')
    axis = np.array([i,i+4,i+8])
    q,dq = stop[a:t+1,20+axis],stop[a:t+1,32+axis]
    u = z['r_target'][n+a:n+t+1,axis]
    logged = z['write'][n+a:n+t+1,7:].reshape(-1,4,3)[:,i]
    intended = 50.*(u-q)-np.sqrt(50./80.)*dq
    limited = np.clip(intended,np.clip(23.5*(-1.-dq/30.),-23.5,0.),
                      np.clip(23.5*(1.-dq/30.),0.,23.5))
    np.testing.assert_allclose(logged,limited,rtol=0.,atol=3.e-6)
    d = delta[t-1,i]
    preview = d+2.*(d-delta[t-2,i])
    return dict(hip_clipped=(a+np.flatnonzero(abs(intended-limited)[:,0]>1.e-5)).tolist(),
                minimum_requested_hip_Nm=intended[:,0].min(),minimum_sent_hip_Nm=logged[:,0].min(),
                unchanged_prior_goal=bool(np.array_equal(u[-2],u[-3])),
                previous_hip_Nm=logged[-2,0],following_hip_Nm=logged[-1,0],
                prior_20ms_prediction_mm=np.linalg.norm(preview),
                prior_loads_N=stop[t-1,10:14].tolist(),current_loads_N=stop[t,10:14].tolist(),
                center_shifts_at_stand_mm=np.linalg.norm(delta[stand],axis=1).tolist())


def audit(root,key):
    f = root/'results'/f'novel-R-RFixed-{key}-000.npz'
    old = f.with_name(f.name.replace('-RFixed-','-RHome-'))
    score = inspect(f)
    with np.load(f,allow_pickle=False) as z,np.load(old,allow_pickle=False) as ref:
        c = json.loads(str(z['case']))
        n = c['n']
        stop = z['rows'][n:]
        if (not score['completed'] or c['key']!=key or c['r_research_arm'] or
                c['path']!='RFixed' or score['first_breach']!='slip10' or
                not np.array_equal(stop[:,0],np.arange(n,n+221)) or
                not np.array_equal(z['mu'],ref['mu']) or not np.isfinite(stop).all()):
            raise ValueError('Missing or non-matching RFixed data')
        pos = stop[:,44:56].reshape(-1,4,3)[:,:,:2]
        loads = stop[:,10:14]
        anchors,delta = anchors_and_travel(pos,loads)
        roll,error = rolling(z,stop,n,anchors)
        breaches = events(anchors,delta,roll,loads)
        if not breaches or n+breaches[0]['first']!=score['first_breach_tick']:
            raise ValueError('Different first breach from R scoring')
        np.testing.assert_allclose(max(e['peak_mm'] for e in breaches),score['slip_mm'],atol=1.e-9)
        servo = int(np.flatnonzero(z['write'][n:,1])[0])
        stand = int(round(score['stand_s']*100))
        duty = z['write'][n+stand:]
        if not duty[:,1].all() or not (duty[:,7:]==z['stand']).all():
            raise ValueError('Stand does not use the frozen actuator target')
        result = {k:score[k] for k in ('first_breach_tick','slip_mm','stand_s','cycle_net_deg',
                   'cycle_mean_deg','hold_yaw_deg','stop_error_m','distance_pass','primary_pass')}
        result.update(name=f.stem,sha256=sha256(f.read_bytes()).hexdigest(),mu=z['mu'].tolist(),
                      stop_tick=n,servo_tick=servo,events=breaches,max_quat_error_rad=error,
                      fit=neutral_fit(z,stop,anchors,pos),
                      same_as_home={k:np.array_equal(z[k],ref[k]) for k in ('rows','write')})
        if key=='W':
            result.update(forward(z,delta,pos,breaches[0],servo))
        else:
            result.update(backward(z,stop,n,delta,breaches[0],servo,stand))
    return result


def pair(reference,candidate):
    """Check a new single-environment trial without assuming it reached Stand."""
    old,new = inspect(reference),inspect(candidate)
    with np.load(reference,allow_pickle=False) as base,np.load(candidate,allow_pickle=False) as trial:
        a,b = [json.loads(str(z['case'])) for z in (base,trial)]
        for k in ('key','cmd','n','phase','tail','source','half','heading','wait','settle','r_mode',
                  'r_research_arm','r_research_samples','r_receive_mm','r_home','repair_home'):
            if a.get(k)!=b.get(k):
                raise ValueError('Input mismatch '+k)
        for k in ('arm0','stand','history0','mu','r_base_table','r_ref_feet','r_ref_joints'):
            if not np.array_equal(base[k],trial[k]):
                raise ValueError('State mismatch '+k)
        r,w,log = trial['rows'],trial['write'],trial['r_precision_log']
        n = b['n']
        if (not b.get('r_precision') or a.get('r_precision') or b['key'] not in ('W','S') or
                log.shape[1:]!=(30,) or not np.isfinite(log).all() or
                not np.array_equal(log[:,0],np.arange(len(log))) or not (w[:,0]==1).all()):
            raise ValueError('Unexpected precision telemetry')
        start = 21 if b['key']=='W' else 0
        if (not np.array_equal(base['rows'][:n+start+1],r[:n+start+1]) or
                not np.array_equal(base['write'][:n+start],w[:n+start])):
            raise ValueError('Changed command or state before intervention')
        count = min(len(log),len(w)-n)
        live = r[n:n+count]
        feet = live[:,44:56].reshape(-1,4,3)[:,:,:2]
        _,mm = anchors_and_travel(feet,live[:,10:14])
        np.testing.assert_allclose(log[:count,2:10],mm.reshape(count,8)*.001,atol=1.e-9)
        active = np.flatnonzero(log[:count,1]>0)
        force = log[:count,10:18].reshape(-1,4,2)
        extra = log[:count,18:]
        if b['key']=='W':
            if new['completed'] and (len(log)!=21 or active.tolist()!=[20] or log[20,1]!=1):
                raise ValueError('Unexpected forward handoff')
            if force.any() or extra.any():
                raise ValueError('Unexpected additional W force')
        else:
            if new['completed'] and (len(log)!=46 or log[45,1]):
                raise ValueError('Unexpected reverse handoff')
            if (abs(extra).max(initial=0.)>.0400001 or
                    np.any(np.linalg.norm(force,axis=2)>.20*np.maximum(live[:,10:14]-5.,0.)+1.e-8)):
                raise ValueError('Exceeded incremental support or actuator bounds')
            np.testing.assert_allclose(force.sum(1),0.,atol=1.e-8)
            np.testing.assert_allclose((feet[:,:,0]*force[:,:,1]-feet[:,:,1]*force[:,:,0]).sum(1),
                                       0.,atol=1.e-8)
            torque_end = min(count,45)
            q,dq = live[:torque_end,20:32],live[:torque_end,32:44]
            effort = 50.*(trial['r_target'][n:n+torque_end]-q)-np.sqrt(.625)*dq
            actual = w[n:n+torque_end,7:].reshape(-1,4,3).transpose(0,2,1).reshape(-1,12)
            def limit(raw):
                return np.clip(raw,np.clip(23.5*(-1.-dq/30.),-23.5,0.),
                               np.clip(23.5*(1.-dq/30.),0.,23.5))
            np.testing.assert_allclose(actual,limit(effort),atol=6.e-6,rtol=0.)
            added = 50.*extra[:torque_end]
            np.testing.assert_allclose(actual-limit(effort-added),added,atol=6.e-6,rtol=0.)
        length = min(len(w),len(base['write']))
        changed = np.flatnonzero(np.any(w[:length]!=base['write'][:length],axis=1))
    fields = ('name','primary_pass','first_breach','relative_to_stop_ms','slip_mm','stand_s',
              'cycle_net_deg','cycle_mean_deg','hold_yaw_deg','stop_error_m','fault')
    return dict(reference={k:old.get(k) for k in fields},candidate={k:new.get(k) for k in fields},
                intervention_ticks=active.tolist(),
                first_write_after_stop=int(changed[0]-n) if len(changed) else None,
                peak_added_force_N=np.linalg.norm(force,axis=2).max(initial=0.),
                peak_added_goal_rad=abs(extra).max(initial=0.))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?')
    parser.add_argument('--pair',nargs=2,type=Path,metavar=('REFERENCE','CANDIDATE'))
    args = parser.parse_args()
    if bool(args.root)==bool(args.pair):
        parser.error('Supply the evidence root or --pair REFERENCE CANDIDATE')
    if args.pair:
        print(json.dumps(pair(*args.pair),allow_nan=False))
    else:
        for direction in 'WS':
            print(json.dumps(audit(args.root,direction),allow_nan=False))
