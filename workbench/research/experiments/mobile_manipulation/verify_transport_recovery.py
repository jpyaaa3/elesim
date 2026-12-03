"""Offline acceptance for one installed transport_fault_probe trial directory."""
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def single(rows, description):
    require(len(rows) == 1, f'{description}: expected one record, got {len(rows)}')
    return rows[0]


def verify(root):
    def records(role):
        rows = [json.loads(line) for line in (root / (role+'.jsonl')).read_text().splitlines()]
        require(rows and all(row.get('lost') is False for row in rows), f'{role}: missing or dropped trace')
        require(not any(row['event'] in ('signal_failed', 'pulse_rejected') for row in rows),
                f'{role}: fixture could not deliver disturbance')
        return rows

    pilot, sim = records('pilot'), records('sim')
    report = json.loads((root/'full/report.json').read_text())
    mobile = report['mobile']
    require(report['complete'] and report['accepted'] and mobile['phase'] == 'completed',
            'installed UI task did not complete')
    require(report['evaluation_mode'] == 'installed' and report['fixture_asset'] == 'cylinder_100mm.obj',
            'wrong fixture or UI mode')
    plan = report['plan']['plan_id']
    phases = [r for r in pilot if r['event'] == 'phase']
    require(plan and phases and all(r['plan'] == plan for r in phases), 'task identity changed')
    require(sum(r['phase'] == 'acquire' for r in phases) == 1, 'expected one initial acquisition')
    brake = single([r for r in pilot if r['event'] == 'coast_brake' and r['reason'] == 'coast_blocked'
                    and any(s['event'] == 'signal' and s['command'] == 'R' and s['tick'] == r['tick']
                            for s in pilot)], 'rail trigger at coast brake')
    signal = single([s for s in pilot if s['event'] == 'signal' and s['command'] == 'R'], 'rail signal')
    rail = [r for r in sim if r['event'] == 'forced_step' and r['command'] == 'R']
    prepared = single([r for r in sim if r['event'] == 'prepared'], 'wrench preparation')
    require(rail and prepared['ns'] < rail[0]['begin_ns'], 'rail used before preparation')
    require(1 <= len(rail) <= 16 and all(r['request_ns'] == signal['request_ns'] for r in rail),
            'missing matching completed rail physics step')
    stop = single([r for r in pilot if r['event'] == 'signal' and r['command'] == 'S'], 'stop signal')
    released = single([r for r in sim if r['event'] == 'force_stopped'], 'force release')
    require(released['request_ns'] == stop['request_ns'] and released['step'] >= rail[-1]['step'],
            'force release does not match this trial')
    require(single([r for r in pilot if r['event'] == 'transport_stop'], 'task stop')['reason'] == 'finished',
            'task was interrupted')
    entry = single([r for r in pilot if r['event'] == 'recovery_sample' and r['phase'] == 'entry'],
                   'measured recovery entry')
    require(stop['tick'] == entry['tick'], 'rail was not stopped on the entry command')
    require(entry['tick'] > brake['tick'] and rail[0]['sim_time'] <= entry['sim_time'],
            'recovery entry predates the physical rail pulse')
    error_mm = (entry['q'][0]-entry['home'][0])*1000
    require(abs(error_mm) > 1 and math.isclose(entry['home'][0], -.12, abs_tol=1e-8),
            'linear limit did not trip at canonical Home')
    commands = [r for r in pilot if r['event'] == 'motion_sent']
    require(all(r['go2_vel'] == [0, 0, 0] for r in commands), 'nonzero base command during recovery')
    entry_cmd = single([r for r in commands if r['tick'] == entry['tick']], 'same-tick brake')
    require(entry_cmd['q'] == entry['q'], 'entry brake did not hold measured arm')
    done = single([r for r in pilot if r['event'] == 'recovery_result' and r['replan']], 'restored Home')
    final = single([r for r in pilot if r['event'] == 'recovery_sample' and r['tick'] == done['tick']],
                   'settled Home sample')
    require(final['stage'] == 'stand' and all(abs(x-y) <= limit for x,y,limit in
            zip(final['q'], entry['home'], (.001,.015,.015,.015), strict=True)), 'outside settled Home')
    samples = [r for r in pilot if r['event'] == 'recovery_sample']
    returning = {r['tick'] for r in pilot if r['event'] == 'recovery_result' and r['phase'] == 'returning'}
    require(returning and min(returning) > entry['tick'], 'missing transition to stationary return')
    settled_stance = []
    settled_home = []
    for row in samples:
        quiet = (row['stage'] == 'stand' and row['speed'] < .01 and row['angular_speed'] < .05
                 and row['tilt'] <= row['tilt_limit'])
        if row['tick'] <= min(returning) and row['phase'] != 'entry':
            if not quiet:
                settled_stance.clear()
            else:
                settled_stance.append(row)
        if row['tick'] in returning:
            require(quiet, 'body moved during certified return')
            if all(abs(q-h) <= tol for q,h,tol in zip(row['q'], row['home'], (.001,.015,.015,.015), strict=True)):
                settled_home.append(row)
            else:
                settled_home.clear()
    for span in (settled_stance, settled_home):
        require(span and all(span[-1][key]-span[0][key] >= final['settle_s']
                             for key in ('arm_received', 'base_received')), 'insufficient fresh settling samples')
    require({c['tick'] for c in commands} == {s['tick'] for s in samples}
            and len(commands) == len(samples), 'missing or duplicate recovery command')
    certified = {(r['tick'], r['event']): r['ns'] for r in pilot
                 if r['event'] in ('footprint', 'segment') and r['accepted']}
    for cmd in commands:
        if cmd['tick'] in returning:
            require(cmd['q'] == entry['home'], 'unexpected return target')
            for check in ('footprint', 'segment'):
                when = certified.get((cmd['tick'], check))
                require(when is not None and when <= cmd['ns'], f'missing {check} for Home command')
    require(any(c['tick'] == done['tick'] and c['q'] == entry['home'] for c in commands),
            'no final certified Home command')
    subsequent = iter(r['phase'] for r in phases if r['ns'] > done['ns'])
    for phase in ('post_scan_acquire', 'plan_grasp', 'hug', 'verify'):
        require(phase in subsequent, f'missing subsequent phase {phase}')
    hold = mobile['hold_evaluation']
    require(hold['success'] and hold['hold_s'] >= 5 and not hold['physical_fault'], 'physical hold failed')
    return dict(plan=plan, brake_distance_mm=brake['distance_m']*1000,
                entry_linear_error_mm=error_mm, rail_ticks=len(rail), hold_s=hold['hold_s'])


if __name__ == '__main__':
    try:
        print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
    except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f'Transport recovery not established: {exc}')
