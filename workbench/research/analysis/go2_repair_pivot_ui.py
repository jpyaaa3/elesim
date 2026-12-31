"""Summarize real Pilot goals and sparse UI telemetry separately from motor traces."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .go2_repair_pivot import write_csv


def angle_deg(rad):
    return float(np.rad2deg(np.arctan2(np.sin(rad), np.cos(rad))))


def valid_hold(report):
    mobile = report.get('mobile') or {}
    evidence = mobile.get('hold_evaluation') or {}
    seconds = evidence.get('hold_s')
    return bool(report.get('accepted') is True and report.get('complete') is True
                and mobile.get('phase') == 'completed' and evidence.get('success') is True
                and type(seconds) in (float, int) and 5. <= seconds < float('inf'))


def observations(stream):
    """Skip acquisition moves and incomplete rows. No clock alignment by row count."""
    for line in stream:
        row = json.loads(line)
        mobile = row.get('mobile') or {}
        host = row.get('host') or {}
        goal = mobile.get('base_goal') or {}
        if goal.get('kind') != 'grasp' or not goal.get('path') or not goal.get('pose'):
            continue
        t = host.get('go2_base_sim_time_s')
        pos, rpy = host.get('go2_base_pos'), host.get('go2_base_rpy')
        if t is None or pos is None or rpy is None:
            continue
        start, target = goal['path'][0], goal['pose']
        if not np.isfinite([t, *pos, *rpy, *start, *target]).all():
            raise ValueError('invalid UI base or goal sample')
        motion = mobile.get('base_execution') or {}
        gait = motion.get('sim_home_gait') or {}
        key = (mobile.get('phase'), motion.get('stage'), motion.get('segment'),
               motion.get('home_gait_request'), gait.get('phase'), tuple(start), tuple(target))
        yield key, dict(time=t, pos=pos, rpy=rpy, reason=gait.get('reason'), output=gait.get('outputs'),
                        cmd=motion.get('pilot_command_body_vx_vy_yaw_rate'))


def windows(trial, stream):
    for key, group in groupby(observations(stream), key=lambda item: item[0]):
        phase, stage, segment, request, owner, start, goal = key
        items = [r for _, r in group]
        pos = np.asarray([r['pos'] for r in items])
        rpy = np.asarray([r['rpy'] for r in items])
        time = np.asarray([r['time'] for r in items])
        yield dict(trial=trial, phase=phase, stage=stage, segment=segment, request=request,
                   home_phase=owner, last_reason=items[-1]['reason'], outputs=items[-1]['output'],
                   first_cmd=items[0]['cmd'], last_cmd=items[-1]['cmd'], samples=len(time),
                   distinct_times=len(np.unique(time)), first_sim_s=time[0], last_sim_s=time[-1],
                   max_gap_s=np.diff(time).max(initial=0.), start_x_mm=start[0]*1000.,
                   start_y_mm=start[1]*1000., start_yaw_deg=angle_deg(start[2]),
                   goal_x_mm=goal[0]*1000., goal_y_mm=goal[1]*1000., goal_yaw_deg=angle_deg(goal[2]),
                   last_x_mm=pos[-1,0]*1000., last_y_mm=pos[-1,1]*1000., last_yaw_deg=angle_deg(rpy[-1,2]),
                   min_height_mm=pos[:,2].min()*1000., max_roll_deg=np.rad2deg(abs(rpy[:,0]).max()),
                   max_pitch_deg=np.rad2deg(abs(rpy[:,1]).max()),
                   from_plan_max_mm=1000.*np.linalg.norm(pos[:,:2]-start[:2],axis=1).max(),
                   from_plan_yaw_deg=angle_deg(rpy[-1,2]-start[2]),
                   remaining_mm=1000.*np.linalg.norm(pos[-1,:2]-goal[:2]),
                   yaw_error_deg=angle_deg(rpy[-1,2]-goal[2]))


def analyze(root):
    report_path, trace = root/'report.json', root/'telemetry.jsonl'
    report = json.loads(report_path.read_text())
    mobile, scan = report.get('mobile') or {}, report.get('scan') or {}
    hold = mobile.get('hold_evaluation') or {}
    trial = root.parent.parent.name if root.parent.name=='out' else root.parent.name
    with trace.open() as stream:
        phases = list(windows(trial,stream))
    park = next((p for p in phases if p['stage']=='capture_reached'
                 or (p['stage']=='completed' and p['phase'] in ('reacquire','hug'))),{})
    turn = [p for p in phases if p['stage']=='turn_before_translation']
    def peak(name):
        return max((p[name] for p in turn),default=None)
    summary = dict(trial=trial, ui_accepted=report.get('accepted'), complete=report.get('complete'),
                   phase=mobile.get('phase'), reason=mobile.get('reason') or report.get('error'),
                   views=scan.get('accepted_views'), observed=scan.get('observed_points'),
                   completion=scan.get('predicted_points'), arm_return_record=bool(mobile.get('arm_return')),
                   turn_rows=sum(p['samples'] for p in turn), turn_max_mm=peak('from_plan_max_mm'),
                   turn_max_roll_deg=peak('max_roll_deg'), turn_max_pitch_deg=peak('max_pitch_deg'),
                   turn_yaw_deg=turn[-1]['from_plan_yaw_deg'] if turn else None,
                   approach=any(p['stage'] in ('turn_and_approach','approach') for p in phases),
                   capture_reached=bool(park), park_stage=park.get('stage'), parked_mm=park.get('remaining_mm'),
                   parked_yaw_deg=park.get('yaw_error_deg'), hold_s=hold.get('hold_s'),
                   clearance_m=hold.get('clearance_m'), slip_m=hold.get('slip_m'),
                   measured_hold=valid_hold(report), report_sha256=sha256(report_path.read_bytes()).hexdigest(),
                   telemetry_sha256=sha256(trace.read_bytes()).hexdigest())
    return summary, phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ui', nargs='+', type=Path, help='task directory containing the UI report and telemetry')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows, phases = [], []
    for root in args.ui:
        summary, chunks = analyze(root)
        print(summary)
        rows.append(summary)
        phases.extend(chunks)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out/'ui_summary.csv',rows)
    write_csv(args.out/'ui_windows.csv',phases)


if __name__=='__main__':
    main()
