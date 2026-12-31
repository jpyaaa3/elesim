"""Finite-horizon, measured outcomes for temporally extended motor choices."""
from __future__ import annotations

import numpy as np

if __package__:
    from .go2_repair_reward import contact_motion, speeds
else:
    from go2_repair_reward import contact_motion, speeds


def intervals(u):
    starts = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(u, axis=0), axis=1))]
    return zip(starts, np.r_[starts[1:], len(u)])


def tracking_terms(u, x, rules, *, peak=False):
    """The signed, active-axis speed term and the separate inactive-axis cost."""
    active = u != 0.
    ratio = x.mean(0)[active]/u[active]
    error = np.minimum(2., abs(1.-ratio))
    leak = (abs(x[:, ~active]).mean(0)/np.array([.1,.1,.08])[~active]).max(initial=0.)
    worst = error.max()
    passed = worst <= .10
    if rules is not None:
        passed = (worst <= rules.tolerance/100.+1e-10
                  and (bool(u[2]) or abs(x[:,2]).mean() <= .08+1e-10))
    cost = 5.*(worst if peak else error.mean()) + 16.*max(0., worst-.075)
    return cost, .35*min(4., leak), passed


def walk(r, v, knee, slip, a, b, *, rules=None, switch=False, measured=None):
    """Measure each commanded component in body axes over its scoring window."""
    u = r[a, 56:59]
    active = u != 0.
    if measured is None:
        left, right = (a+150, a+350) if b-a >= 350 and not switch else (max(a, b-50), b)
        tracking, leak, passed = tracking_terms(u, v[left:right], rules)
    forward = (v[a:b] @ u).mean()/np.dot(u, u)
    loads = r[a+1:b+1, 10:14]
    support = (loads > 5.).sum(1)
    front = knee[a+1:b+1, :2]
    margin = max(0., .15-float(front.min()))/.03
    # With an explicit clock, the caller pays the window reward separately.
    cost = ((tracking + leak if measured is None else 0.)
            + 2.*max(0., .75-forward) + .3*min(5., margin)
            + .25*min(5., slip[a:b+1].max()/.01) + 3.*np.mean(support < 2))
    if not u[2] and active[:2].any():
        yaw = np.unwrap(np.deg2rad(r[a:b+1, 6]))
        heading = yaw[0]+np.arctan2(u[1], u[0])
        lateral = (r[a:b+1, 1:3]-r[a, 1:3]) @ [-np.sin(heading), np.cos(heading)]
        bias = abs(np.mean(yaw-yaw[0]))
        drift = abs(yaw[-1]-yaw[0])
        cost += (min(6., abs(lateral).max()/.1)
                 + min(5., (drift+bias)/np.deg2rad(4.)))
    if measured is not None:
        return -cost, all(item.passed for item in measured)
    return 2. - cost + (1.5 if passed else -1.5), passed


def stop(r, a, b, slip, require_full, *, rules=None):
    z = r[a+1:b+1]
    ready = z[:, 9] > 0.
    continuous = int(np.cumprod(ready[::-1]).sum())
    revoke = int((ready[:-1] & ~ready[1:]).sum())
    if rules is not None:
        # Keep the graded number of exits after the first confirmed Stand.
        streak = 0
        confirmed = False
        revoke = 0
        for flag in ready:
            revoke += int(confirmed and not flag and streak > 0)
            streak = streak+1 if flag else 0
            confirmed |= streak >= 5
    distance = np.linalg.norm(z[:, 1:3]-r[a, 1:3], axis=1).max()
    yaw = np.unwrap(np.deg2rad(r[a:b+1, 6]))
    net = abs(yaw[48:]-yaw[:-48]).max(initial=0.)
    speed = np.linalg.norm(z[:, 14:17], axis=1)
    turn = np.linalg.norm(z[:, 17:20], axis=1)
    end = z[-min(len(z), 50):]
    single = ((z[:, 10:14] > 5).sum(1) < 2).mean()
    left = np.minimum(4., speed[-len(end):]/.02 + turn[-len(end):]/.08).mean()
    motion = (distance/.15 + slip[a:b+1].max()/.01 + net/.25)
    cost = .14*min(20., motion) + 3.*single + .35*left
    ok = continuous >= (100 if require_full else 1) and not revoke
    if rules is not None:
        ok = len(z) == rules.tail and continuous >= rules.hold and not revoke
        # Equal settling times receive equal credit at both horizons.
        continuous = max(0, continuous-(rules.tail-220))
    return (continuous/25. - 3.*min(3, revoke) + (4. if ok else -4.) - cost), ok


def landing_cost(states, phases, *, rules=None, transfer_support=False):
    """Costs at the physical sample immediately following each brake write.

    Missing support during a planned placement and residual speed in the
    100-tick Stand window are different errors. Keep both before the return
    sum so an action cannot be blamed for motion before it was selected.
    """
    if phases.shape != (len(states),):
        raise ValueError("Missing placement phases")
    cost = np.zeros(len(states))
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        swing = phases == "place_"+name
        if not swing.any():
            continue
        support = states[swing, 10:14][:, np.arange(4) != leg]
        # Exclude the commanded swing foot. The smallest remaining load
        # is the one that limits how much support the tripod can provide.
        loss = np.clip(1.-support.min(axis=1)/5., 0., 1.)
        cost[swing] = .04*loss
    if transfer_support:
        # Preserve the v9 training worker's late-support cost. The ordinary
        # preload is five ticks, unless a placement has already overrun.
        ticks = np.arange(len(phases))
        changed = np.r_[False, phases[1:] != phases[:-1]]
        start = np.maximum.accumulate(np.where(changed, ticks, 0))
        age = ticks-start
        late = np.isin(phases, ("place_FL", "place_FR", "place_RL", "place_RR")) & (age >= 17)
        stalled = (start > 0) & late[np.maximum(0, start-1)]
        waiting = ((phases == "transfer") & ((age >= 5) | stalled)) | late
        weak = states[waiting, 10:14].min(axis=1)
        cost[waiting] = .04*np.clip(1.-weak/5., 0., 1.)
    # Always anchor at the planned release, including on a partial rollout.
    window = slice(120,220) if rules is None else slice(rules.tail-rules.hold,rules.tail)
    tail = states[window]
    velocity = np.linalg.norm(tail[:, 14:17], axis=1)/.02
    angular = np.linalg.norm(tail[:, 17:20], axis=1)/.08
    cost[window] += .02*np.minimum(2., np.maximum(velocity, angular))
    return cost


def reward(r, knees, targets, *, fault, horizon, truncated=False, placement_phases=None, rules=None,
           window_credit=None):
    """One reward per completed 10 ms physical transition, never a fake action."""
    steps = len(r)-1
    if (steps <= 0 or r.shape != (steps+1, 59) or targets.shape != (steps, 50)
            or (placement_phases is not None and placement_phases.shape != (steps,))
            or knees.shape != (steps+1, 4) or steps > horizon
            or (not fault and not truncated and steps != horizon)
            or (fault and truncated) or (truncated and steps >= horizon)
            or not all(np.isfinite(x).all() for x in (r, knees, targets))
            or not np.array_equal(r[:, 0], np.arange(steps+1))):
        raise ValueError("Missing or malformed motor reward data")
    if rules is not None:
        release = horizon-rules.tail
        if (placement_phases is None or release <= 0 or np.any(r[release:-1,56:59])
                or not np.all(np.any(r[:min(release,steps),56:59],axis=1))):
            raise ValueError("Requires continuous motion followed by a registered release")
        switch = np.any(np.diff(r[:min(release,steps),56:59],axis=0))
    roll_pitch = abs(r[1:, 4:6]).max(1)
    slip = contact_motion(r)
    v = speeds(r)
    delta = np.diff(targets[:, 14:26], axis=0, prepend=np.zeros((1, 12)))
    rt = -.002*np.mean(np.square(delta/.01), axis=1)
    rt -= .01*np.maximum(0., roll_pitch-6.)
    ok = True
    failed_at = None
    if window_credit is not None:
        if rules is None or window_credit.release != release:
            raise ValueError("different tracking and reward clocks")
        window_credit.verify(r)
    for a, b in intervals(r[:-1, 56:59]):
        if np.any(r[a, 56:59]):
            measured = None
            if window_credit is not None:
                measured = window_credit.payments(a, b, v, rules)
                for item in measured:
                    if item.tick is not None:
                        rt[item.tick] += item.reward
                        if not item.passed and failed_at is None:
                            failed_at = item.tick
            value, passed = walk(r, v, knees, slip, a, b, rules=rules,
                                 switch=rules is not None and switch, measured=measured)
        else:
            if placement_phases is not None:
                rt[a:b] -= landing_cost(r[a+1:b+1], placement_phases[a:b], rules=rules,
                                        transfer_support=window_credit is not None)
            if b == steps and truncated:
                continue
            if placement_phases is None:
                value, passed = stop(r, a, b, slip, b == steps or b-a >= 220)
            else:
                # The braking metric anchors each stance at release. Avoid
                # charging a walking excursion to a later brake decision.
                brake = r[a:b+1]
                value, passed = stop(brake, 0, b-a, contact_motion(brake), b == steps or b-a >= 220, rules=rules)
        rt[b-1] += value
        ok &= passed
    if fault:
        rt[-1] -= 35. + .06*(horizon-steps)
    elif not truncated:
        tilt_ok = (window_credit.tilt_ok(r, rules) if window_credit is not None
                   else roll_pitch.max() <= (10. if rules is None else rules.tilt))
        safe = (tilt_ok and not np.any(r[:, 7:9])
                and not r[-2, 56:59].any() and r[0, 9])
        rt[-1] += 5. if safe and ok else -5.
        if failed_at is not None:
            # Once tracking has failed, no later option can change that
            # episode verdict. Preserve the total on completed rollouts.
            rt[failed_at] -= 10.
            rt[-1] += 10.
    return rt


def labels(options, index, rows, ticks, *, fault, truncated=False, bootstrap=0.):
    """Monte Carlo option returns. Side-by-side channels may share a start.

    A fixed hold can receive reward after the final learned action. Sum
    through this hold, and through a restart, without inventing policy calls.
    Only a training budget cut bootstraps. The scheduled end is a terminal
    finite-horizon measurement. A release is just another command change.
    """
    if (len(ticks) != len(rows)-1 or index.shape[0] != (len(ticks)+1)//2
            or (fault and truncated) or (not truncated and bootstrap != 0.)
            or not np.isfinite(bootstrap) or not np.isfinite(ticks).all()):
        raise ValueError("Invalid motor horizon")
    start = options[:, 0].astype(int)
    channel = options[:, 1].astype(int)
    if (not len(start) or np.any(start % 2) or np.any(np.diff(start)<0)
            or np.any(start<0) or np.any(start >= len(ticks))
            or np.any(channel<0) or np.any(channel >= index.shape[1])
            or np.any(index < -1) or np.any(index >= len(start))
            or not np.array_equal(index[start//2, channel], np.arange(len(start)))):
        raise ValueError("Action without a 50 Hz effect")
    present = np.nonzero(index >= 0)
    used = index[present]
    if (np.any(start[used] > 2*present[0]) or np.any(channel[used] != present[1])):
        raise ValueError("Future action or wrong option")
    returns = np.cumsum(ticks[::-1])[::-1][start] + bootstrap
    final = start == start[-1]
    change = np.any(rows[start, 56:59] != rows[np.maximum(0,start-1), 56:59], axis=1)
    return dict(returns=returns, advantage=returns-options[:, 6], command_edge=change,
                terminal=final & (not truncated), failure=final & bool(fault),
                timeout=final & truncated, start=start)
