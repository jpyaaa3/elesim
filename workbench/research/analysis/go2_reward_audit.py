"""Rescore frozen Go2 baseline trajectories and explicitly constructed counterfactuals."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def k(error, width):
    return np.exp(-np.square(error/width))


def yaw(quat):
    w, x, y, z = quat.T
    return np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def rolling(values):
    cs = np.r_[0., np.cumsum(values)]
    ends = np.arange(1, len(cs))
    starts = np.maximum(0, ends-20)
    return (cs[ends]-cs[starts])/(ends-starts)


# Reward width and acceptance limit are independent.
FORWARD_HEADING_RAD = np.deg2rad(5.)
HEADING_LIMIT_RAD = np.deg2rad(2.5)  # +/-2.5 degrees about command onset.
FORWARD_SIDE_M_S = .020


def forward_alignment(state, axis=0):
    """Command onset through the last moving step. Velocity is already body-local."""
    heading = yaw(state[:, 3:7])
    heading_error = heading[1:] - heading[0]
    side_speed = rolling(state[1:, 8-axis])
    return heading_error, side_speed


def forward_alignment_metrics(state, axis=0):
    heading, side = forward_alignment(state, axis)
    peak_heading = np.max(np.abs(heading))
    peak_side = np.max(np.abs(side))
    return dict(max_heading_error_deg=float(np.rad2deg(peak_heading)),
                max_body_side_m_s=float(peak_side),
                forward_aligned=bool(peak_heading <= HEADING_LIMIT_RAD and peak_side <= FORWARD_SIDE_M_S))


def motion(t, start, end, cmd, *, walking_alignment=False):
    posts = t[start+1:end+1]
    heading = yaw(t[start:end+1, 3:7])
    axis = np.flatnonzero(cmd)[0]
    if axis == 2:
        center = np.linalg.norm(posts[:, :2]-t[start, :2], axis=1)
        return 6*k(rolling(posts[:, 12])-cmd[2], .05)+4*k(center, .020)
    width = max(.0125, .25*abs(cmd[axis]))
    if walking_alignment or (axis == 0 and cmd[0] > 0 and not np.any(cmd[1:])):
        heading_error, side_speed = forward_alignment(t[start:end+1], axis)
        heading_credit = k(heading_error, FORWARD_HEADING_RAD)
        side_credit = k(side_speed, FORWARD_SIDE_M_S)
        # Forward speed earns full credit only when both alignment terms hold.
        return (6*k(rolling(posts[:, 7+axis])-cmd[axis], width)*heading_credit*side_credit
                + 2*heading_credit + 2*side_credit)
    return (6*k(rolling(posts[:, 7+axis])-cmd[axis], width)
            + 2*k(rolling(posts[:, 8-axis]), .020)
            + 2*k(heading[1:]-heading[0], np.deg2rad(5)))


def signed_progress(t, start, end, axis, command):
    heading = yaw(t[start:end+1, 3:7])
    if axis == 2:
        displacement = heading[-1] - heading[0]
    else:
        frame = np.array([np.cos(heading[0]), np.sin(heading[0])])
        direction = frame if axis == 0 else np.array([-frame[1], frame[0]])
        displacement = (t[end, :2] - t[start, :2]) @ direction
    return displacement * np.sign(command)


def motion_segment_score(progress, target, quality):
    """Signed segment score; quality is the original 0..10 mean reward."""
    fraction = np.clip(progress / target, -1., 1.)
    if fraction < 0:
        return 10 * fraction
    return fraction * (5 + .5 * quality)


def planted_score(body, foot_error, touched):
    body_credit = k(np.maximum(foot_error - .004, 0.), .004)
    return touched * (body_credit * body + 3 * k(foot_error, .004))


def trim_quality(score, error, final_distance, hold_start):
    """During hold, scale quality by the fraction of endpoint error closed."""
    quality = score.copy()
    progress = np.clip(1 - error[hold_start:] / final_distance, 0., 1.)
    quality[hold_start:] *= progress
    return quality


def trim_interval_score(quality, contact_intact, interval):
    # One command-level debit. Carry the contact history across the phase boundary.
    last_tick = interval.stop if interval.stop is not None else len(quality)
    return quality[interval].mean() - 10. * (not contact_intact[last_tick - 1])


def walking(directory):
    rows, brakes = [], []
    for pose in ('home', 'capture'):
        with np.load(directory/f'cts-{pose}.npz') as f:
            trace = f['trace']
            assert trace.shape == (650, 13, 28) and np.isfinite(trace).all()
            assert np.isclose(float(f['dt']), .02)
        for case in range(13):
            t = trace[:, case]
            edges = np.r_[0, np.flatnonzero(np.any(np.diff(t[:, 13:16], axis=0), axis=1))+1, len(t)]
            for start, end in zip(edges[:-1], edges[1:]):
                cmd = t[start, 13:16]
                if not np.any(cmd):
                    continue
                axis = np.flatnonzero(cmd)[0]
                assert np.count_nonzero(cmd) == 1
                real = motion(t, start, end, cmd)
                stand = 4+6*k(cmd[axis], .05 if axis == 2 else max(.0125, .25*abs(cmd[axis])))
                idle = motion(trace[:, 11], start, end, cmd)
                along = signed_progress(t, start, end, axis, cmd[axis])
                idle_along = signed_progress(trace[:, 11], start, end, axis, cmd[axis])
                target = abs(cmd[axis]) * .02 * len(real)
                rows.append(dict(pose=pose, case=case, start=start,
                                 signed_progress_m_or_rad=along, axis='xyw'[axis],
                                 command=cmd[axis], actual=real.mean(), frozen=stand,
                                 measured_idle=idle.mean(), ticks=len(real),
                                 target_m_or_rad=target, idle_progress_m_or_rad=idle_along,
                                 actual_v2=motion_segment_score(along, target, real.mean()),
                                 frozen_v2=motion_segment_score(0., target, stand),
                                 measured_idle_v2=motion_segment_score(idle_along, target, idle.mean())))
            if case == 11:
                continue
            start = edges[-2]
            posts = t[start+1:start+151]
            drift = np.linalg.norm(posts[:, :2]-t[start, :2], axis=1)
            h = yaw(t[start:start+151, 3:7])
            score = (4*k(drift,.025) + 3*k(np.linalg.norm(posts[:, 7:9], axis=1),.025)
                     + 2*k(posts[:, 12],.05) + k(h[1:]-h[0],np.deg2rad(5)))
            brakes.append(dict(pose=pose,case=case,actual=score.mean(),peak_mm=drift.max()*1000))
    return rows, brakes


def trimming(directory, old, *, audit_ticks=None):
    rows = []
    for pose in ('home', 'capture'):
        with np.load(old/f'mpc-{pose}.npz') as f:
            original = f['trace']
        for case in (0, 1, 5, 6):
            with np.load(directory/f'{pose}-{case}.npz') as f:
                n = int(f['duration'])
                pos, quat, feet, loads, cmd = (f[name] for name in ('pos','quat','feet','loads','cmd'))
                assert np.isfinite(np.column_stack((pos,quat,feet.reshape(len(pos),-1),loads,cmd))).all()
                assert set(f['stage']) == {'stand'}
                assert len(pos) == n+101 and np.isclose(f['dt'],.01)
            orig = original[100:101+n//2, case]
            prefix_xy_error = np.linalg.norm(pos[:n+1:2,:2]-orig[:,:2],axis=1).max()
            np.testing.assert_allclose(cmd[:n:2],orig[:-1,13:16],rtol=0,atol=1e-8)
            a = yaw(quat)
            c,s = np.cos(a[0]), np.sin(a[0])
            goal = np.minimum(np.arange(len(pos)),n)[:,None]*.01*(cmd[0,:2] @ np.array([[c,s],[-s,c]]))
            xy = pos[:,:2]-pos[0,:2]
            # Start-foot xy in world, maximum over feet; use both physics samples per actor tick.
            foot_error = np.linalg.norm(feet[1:,:,:2]-feet[0,:,:2],axis=2).max(axis=1).reshape(-1,2).max(axis=1)
            touched = (loads[1:] > 1.).all(axis=1).reshape(-1,2).all(axis=1)
            g = goal[2::2]
            actual_error = np.linalg.norm(xy[2::2]-g,axis=1)
            goal_len = np.linalg.norm(g,axis=1)
            foot_term = 3*k(foot_error,.004)*touched
            body_term = 6*k(actual_error,.008)+k(a[2::2]-a[0],np.deg2rad(3))
            actual = body_term+foot_term
            # Controlled counterfactual: same real body and contact sequence, one foot
            # displaced by at least the commanded ramp distance.
            drag_error = np.maximum(foot_error, goal_len)
            matched_drag = body_term+3*k(drag_error,.004)*touched
            actual_v2 = planted_score(body_term, foot_error, touched)
            matched_v2 = planted_score(body_term, drag_error, touched)
            perfect_drag_v2 = planted_score(7., goal_len, True)
            frozen_v2 = planted_score(6*k(goal_len,.008)+1, 0., True)
            hold_start = n//2
            final_distance = goal_len[-1]
            perfect_error = np.zeros_like(goal_len)
            intact = np.logical_and.accumulate(touched)
            always_intact = np.ones_like(touched)
            actual_v3 = trim_quality(actual_v2, actual_error, final_distance, hold_start)
            matched_v3 = trim_quality(matched_v2, actual_error, final_distance, hold_start)
            frozen_v3 = trim_quality(frozen_v2, goal_len, final_distance, hold_start)
            perfect_drag_v3 = trim_quality(perfect_drag_v2, perfect_error, final_distance, hold_start)
            if audit_ticks is not None:
                audit_ticks(pose, case, hold_start, touched, actual_v3, matched_v3,
                            frozen_v3, perfect_drag_v3)
            # Pose in original archived prefix directly scored with replayed contact terms.
            old_xy = orig[1:,:2]-orig[0,:2]
            old_heading = yaw(orig[:,3:7])
            old_term = 6*k(np.linalg.norm(old_xy-g[:n//2],axis=1),.008)+k(old_heading[1:]-old_heading[0],np.deg2rad(3))
            for phase, sl in [('move',slice(0,n//2)), ('hold',slice(n//2,None)), ('both',slice(None))]:
                # V2 did not specify when the single lift occurred. Try every
                # placement within this interval, on the full command timeline.
                lift_scores = []
                for tick in np.arange(len(touched))[sl]:
                    lift_contact = always_intact.copy()
                    lift_contact[tick] = False
                    quality = planted_score(7., 0., lift_contact)
                    lift_scores.append(trim_interval_score(
                        quality, np.logical_and.accumulate(lift_contact), sl))
                rows.append(dict(pose=pose,case=case,phase=phase,target_mm=goal_len[-1]*1000,
                                 actual=actual[sl].mean(), frozen=(4+6*k(goal_len,.008))[sl].mean(),
                                 matched_drag=matched_drag[sl].mean(),
                                 perfect_body_drag=(7+3*k(goal_len,.004))[sl].mean(),
                                 one_tick_lift=10-3/len(actual[sl]),
                                 actual_v2=actual_v2[sl].mean(), frozen_v2=frozen_v2[sl].mean(),
                                 matched_drag_v2=matched_v2[sl].mean(),
                                 perfect_body_drag_v2=perfect_drag_v2[sl].mean(),
                                 one_tick_lift_v2=10-10/len(actual[sl]),
                                 actual_v3=trim_interval_score(actual_v3, intact, sl),
                                 matched_drag_v3=trim_interval_score(matched_v3, intact, sl),
                                 frozen_v3=trim_interval_score(frozen_v3, always_intact, sl),
                                 perfect_body_drag_v3=trim_interval_score(perfect_drag_v3, always_intact, sl),
                                 one_tick_lift_v3_min=min(lift_scores), one_tick_lift_v3_max=max(lift_scores),
                                 contact_pct=100*touched[sl].mean(), max_foot_mm=1000*foot_error[sl].max(),
                                 endpoint_error_mm=1000*actual_error[sl][-1],ticks=len(actual[sl]),
                                 original_body_replay_feet=(old_term+foot_term[:n//2]).mean() if phase=='move' else '',
                                 prefix_xy_diff_mm=1000*prefix_xy_error))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cts','mpc','trim','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    walks, brakes = walking(args.cts)
    results = [('walking',walks),('braking',brakes),('trim',trimming(args.trim,args.mpc))]
    for name, rows in results:
        with (args.out/f'{name}.csv').open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
