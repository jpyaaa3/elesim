"""Select a curriculum seed by late progress and repeated advancing foot placements."""
import argparse
import csv
from pathlib import Path
import numpy as np

from go2_reward_audit import forward_alignment_metrics


def travel_axis(yaw,mode,direction):
    if mode == 0:
        return direction*np.array([np.cos(yaw),np.sin(yaw)])
    if mode == 1:
        return direction*np.array([-np.sin(yaw),np.cos(yaw)])
    raise ValueError('Expected longitudinal or lateral travel')


def summarize(state, feet, loads, *, direction=1,mode=1,motion=300):
    # State starts at command onset. The first contact record is 10 ms later.
    w,x,y,z = state[0,3:7]
    angle = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    left = travel_axis(angle,mode,direction)
    body = (state[:,:2]-state[0,:2]) @ left * 1000
    if motion<=150 or len(state)<=motion:
        raise ValueError('Need more than three seconds of motion and the state at the stop command')
    cross = (state[:motion+1,:2]-state[0,:2]) @ travel_axis(angle,1-mode,1) * 1000
    steps = advancing_landings(feet, loads, left,motion)
    alternating = repeated_alternation(steps)
    late = np.diff(body[motion-150:motion+1:50])
    tilt = np.degrees(np.arccos(np.clip(1-2*(state[:,4]**2+state[:,5]**2),-1,1)))
    windows=(('second4_mm','second5_mm','second6_mm') if motion==300 else
             ('late_first_mm','late_second_mm','late_third_mm'))
    alignment = forward_alignment_metrics(state[:motion+1]) if mode == 0 and direction > 0 else {}
    return dict(**alignment, cross_track_mm=float(np.max(abs(cross))),total_mm=body[motion],late_mm=late.sum(),late_mm_s=late.mean(),
                **dict(zip(windows,late)),
                **{leg:len(v) for leg,v in zip(('FL','FR','RL','RR'),steps)},
                alternating=alternating,stop_mm=1000*np.linalg.norm(state[motion:motion+151,:2]-state[motion,:2],axis=1).max(),
                passed=bool(alignment.get('forward_aligned', True) and (late>0).all() and body[motion]>0 and alternating and tilt.max()<60 and state[:,2].min()>=.15))


def advancing_landings(feet, loads, left,motion=300):
    steps = []
    for leg in range(4):
        unloaded = loads[:,leg] <= 1.
        edges = np.flatnonzero(np.diff(np.r_[False,unloaded,False]))
        landings = []
        for a,b in edges.reshape(-1,2):
            # Count repeated advancing landings wholly inside the last three moving seconds.
            if a<2*motion-300 or b+3>2*motion or b-a<3 or unloaded[b:b+3].any():
                continue
            travel = (feet[b,leg]-feet[a-1,leg]) @ left
            if travel>0:
                landings.append(b)
        steps.append(landings)
    return steps


def repeated_alternation(steps):
    # Two legs must each repeat at distinct phases; diagonal pairs may land together.
    return any(sum(all(abs(t-u)>=3 for u in other) for t in events)>=2
               for i,events in enumerate(steps) for j,other in enumerate(steps)
               if i!=j and len(other)>=2)



def landing_returns(data, gamma):
    """Credit the first two advancing recontacts per foot and the first qualifying pair."""
    motion = int(data['motion'])
    if motion != 300 or not np.isin(data['cases'][:,0],[0,1]).all():
        raise ValueError('Landing reward requires a six-second walking episode')
    bonus = np.zeros((motion + int(data['brake']), len(data['cases'])))
    for lane, (mode, speed, _) in enumerate(data['cases']):
        w,x,y,z = data['state'][0,lane,3:7]
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        axis = travel_axis(yaw,mode,np.sign(speed))
        landings = advancing_landings(data['feet'][:,lane], data['loads'][:,lane], axis)
        events = sorted((t,leg) for leg,times in enumerate(landings) for t in times)
        seen = [[] for _ in landings]
        credited_pair = False
        for t,leg in events:
            # The contact becomes valid after its third 100 Hz support sample.
            tick = (t+2)//2
            seen[leg].append(t)
            if len(seen[leg]) <= 2:
                bonus[tick,lane] += .25
            if not credited_pair and repeated_alternation(seen):
                bonus[tick,lane] += 1.
                credited_pair = True
    return bonus / gamma**np.arange(len(bonus))[:,None]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('evidence',type=Path)
    args=parser.parse_args()
    with np.load(args.run/'sweep.npz') as sweep, np.load(args.evidence/'cts-ppo-p8PnNfS1/out/eval-0.npz') as prior:
        rows=[]
        for pose_i,pose in enumerate(('home','capture')):
            ref=np.load(args.evidence/f'flat4500-three/out/cts-{pose}.npz')['trace'][100:551,:,:13]
            lanes=len(sweep['cases'])//2
            for src,i in [(prior,2+10*pose_i)]+[(sweep,j+lanes*pose_i) for j in range(lanes)]:
                state=src['state'][:,i]
                mode,speed,_=src['cases'][i]
                assert mode==1 and np.isfinite(state).all()
                if speed in (.025,.08):
                    np.testing.assert_array_equal(state,ref[:,5 if speed==.025 else 7])
                rows.append(dict(pose=pose,cmd_mm_s=round(speed*1000),
                                 **summarize(state,src['feet'][:,i],src['loads'][:,i])))
    with (args.run/'selection.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('pair-qualified mm/s:',[s for s in sorted({r['cmd_mm_s'] for r in rows})
                                  if all(r['passed'] for r in rows if r['cmd_mm_s']==s)])


if __name__=='__main__':
    main()
