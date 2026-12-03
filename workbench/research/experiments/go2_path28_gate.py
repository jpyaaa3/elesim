"""The centered #28 walking gate, from the first stride to the last stride boundary."""
import numpy as np

from go2_loop_gait_metrics import cycle_yaw, within_yaw_limits


def walking_metrics(state, heading, knee_floor, knee_sole, nonfoot_force, cycles, direction):
    if direction not in (-1, 1) or cycles < 1:
        raise ValueError('Expected a signed direction and at least one full cycle')
    end = cycles * 24
    state = state[:end+1]
    floor, sole = knee_floor[:2*end+1], knee_sole[:2*end+1]
    force = nonfoot_force[:2*end]
    if len(state) != end+1 or len(floor) != 2*end+1 or floor.shape != sole.shape or len(force) != 2*end:
        raise ValueError('Incomplete gait trace')
    _, net, center, _ = cycle_yaw(state, heading)
    delta = state[::24, :, :2] - state[:1, :, :2]
    lateral = delta[..., 1]*np.cos(heading) - delta[..., 0]*np.sin(heading)
    along = delta[..., 0]*np.cos(heading) + delta[..., 1]*np.sin(heading)
    fell = (state[..., 2] < .15) | (1-2*(state[..., 4:6]**2).sum(-1) <= .5)
    done = np.where(fell.any(0), (fell.argmax(0)-1)//24, cycles)
    completed = np.maximum(done, 0)
    lanes = np.arange(len(heading))
    swing = (floor[1:]-sole[1:]).reshape(cycles, 48, len(heading), 2)
    return dict(cycles=done, speed=direction*along[completed, lanes]/(.48*np.maximum(completed, 1)),
                path=abs(lateral).max(0), drift=abs(net.cumsum(0)).max(0),
                early=abs(net[:2]).max(0), first=net[0],
                step=abs(net).max(0), center=abs(center).max(0),
                knee=np.minimum(floor, sole).min((0, 2)),
                swing=(swing.max(1).min(-1) > .01).mean(0),
                hits=((force > 1.) & (np.arange(len(force))[:, None] < completed*48)).sum(0))


def physical_pass(m, cycles):
    return ((m['cycles'] == cycles) & (m['hits'] == 0)
            & (m['knee'] >= .15) & (m['swing'] >= .4))


def centered_pass(m, cycles, direct_speed):
    return (physical_pass(m, cycles) & (m['path'] <= .10) & (m['speed'] >= direct_speed)
            & within_yaw_limits(m['step'], m['drift']) & (m['center'] <= .5))


def centered_cost(m, cycles, direct_speed, *, nearby=True, terminal=True, robust=True, mean_wave=True):
    """Rank candidate batches over matched starts using the enabled #28 stages."""
    step=m['step'].max(-1)
    center=m['center'].max(-1)
    path=m['path'].max(-1)
    violation=(np.maximum(m['drift']-1,0)+25*np.maximum(m['path']-.10,0)
               +60*np.maximum(direct_speed-m['speed'],0)+100*np.maximum(.15-m['knee'],0)
               +10*(~physical_pass(m,cycles)))
    loss=violation.max(-1)+.35*violation.mean(-1)+.045*m['drift'].max(-1)+.12*path
    if nearby:
        loss+=(4*np.maximum(step-.20,0)+np.maximum(center-2.,0)
               +20*np.maximum(.155-m['knee'].min(-1),0)+12*np.maximum(path-.075,0)+.45*step)
    if terminal:
        loss+=4*m['early'].max(-1)+2*abs(m['first'].mean(-1))
    if robust:
        loss+=6*np.maximum(step-.14,0)+2*np.maximum(center-.29,0)
    if mean_wave:
        loss+=4*np.maximum(center-.4,0)+.2*center
    return loss
