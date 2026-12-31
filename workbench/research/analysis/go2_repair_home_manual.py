"""Score manual Home segments from packet receipt and from actual gait entry."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_compound_regression import SHIFTS, _slip, _stand_start
from ..experiments.go2_repair_home_manual import INTENT
from .go2_repair_home import _motion
from .go2_repair_home_cost import stats


def _stand(rows):
    # Runtime checks are measured at 100 Hz. Require a closed one-second hold.
    for i in range(min(121, len(rows)-100)):
        interval = rows[i:i+101]
        if interval[:, 9].all() and np.linalg.norm(interval[:, 1:3]-interval[0, 1:3], axis=1).max() <= .01:
            return i
    return None


def _maximum_drift(rows):
    feet = rows[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
    return 1000*np.linalg.norm(feet-feet[0], axis=2).max()


def transition_stats(z, begin, end, final):
    """Use issued motor owners, not UI mode or standing flags, for transitions."""
    source = z['source'][begin:final]
    timing = z['timing_ms'][begin:final]
    writes = z['write']
    if not len(source):
        return {}
    owner = source[:,0]
    changes = np.flatnonzero(np.diff(owner)) + 1
    first = writes[begin-1,2:7] if begin else np.zeros(5)
    counts = writes[final-1,2:7]-first
    if (counts < 0).any() or not np.isfinite(timing).all():
        raise ValueError('non-monotone solver counts or invalid timing')
    result = dict(owner_changes=len(changes), home_ticks=int((owner == 2).sum()),
                  release_ticks=int((owner == 3).sum()),
                  motor_owner_valid=bool(np.isin(owner,(1,2,3)).all()),
                  previous_solution_ticks=int(((source[:,4] >= 0) &
                                               (source[:,4] < np.arange(begin,final))).sum()))
    for name, value in zip(('solve','dispatch','prepare','submit','receive'),counts,strict=True):
        result[name+'_count'] = int(value)
    for label, ticks in (
        ('entry', changes[(owner[changes] == 2) & (begin+changes < end)]),
        ('return', changes[(owner[changes] == 1) & (begin+changes >= end)]),
    ):
        if not len(ticks):
            continue
        tick = int(ticks[0])
        result[label+'_motor_tick'] = int(begin+tick)
        result[label+'_motor_s'] = .01*(tick if label == 'entry' else begin+tick-end)
        result[label+'_ctrl_ms'] = float(timing[tick,:2].sum())
        result[label+'_step_ms'] = float(timing[tick,:3].sum())
    if end < final:
        for label, count in (('ctrl',2), ('step',3)):
            result['brake_'+label+'_ms'] = float(timing[end-begin,:count].sum())
    return result


def inspect(z):
    case = json.loads(str(z['case']))
    rows = z['rows']
    trace = json.loads(str(z['requests']))
    reasons = json.loads(str(z['reasons']))
    phase, mode, stage = (z[a] for a in ('phase', 'mode', 'stage'))
    owner = z['source']
    keys = ('rpy', 'feet', 'body', 'joints')
    ref = {k:z['r_ref_'+k] for k in keys} if 'r_ref_body' in z else None
    for i, (key, duration) in enumerate(case['segments']):
        result = dict(profile=case['profile'], path=case['path'], key=key, novel=case['novel'],
                      fault=str(z['fault']), commanded_s=.01*duration, entry_s=None, stand_s=None,
                      runtime_stand_s=None, adopted=False, reached=False, complete=False)
        if len(trace) <= 2*i:
            result.update(first_failure_tick=len(rows)-1, first_failure='no request after prior leg')
            yield result
            continue
        begin, actual = trace[2*i]
        if actual != key:
            raise ValueError(f'wrong requested direction {actual} expected {key}')
        end = begin + duration
        final = trace[2*i+2][0] if len(trace) > 2*i+2 else len(rows)-1
        if len(trace) > 2*i+1 and trace[2*i+1] != [end, 'Stand']:
            raise ValueError('missing release')
        section = rows[begin:final+1]
        if not i and 'prepare_ms' in z:
            result.update({'prepare_'+k+'_ms':v for k,v in json.loads(str(z['prepare_ms'])).items()})
        if 'timing_ms' in z:
            timings = z['timing_ms'][begin:final]
            if len(timings):
                result.update(transition_stats(z, begin, end, final))
                for scope, count in (('controller',2),('step',3)):
                    values = stats([timings[:, :count].sum(1)])
                    result.update({scope+'_'+k:v for k,v in values.items()})
        if 'measured_spread' in z:
            result['spread_max_mm'] = 1000*abs(z['measured_spread']).max()
        if 'measured_capture' in z:
            result['capture_max_mm'] = 1000*abs(z['measured_capture']).max()
        if len(section) <= 1:
            yield result
            continue
        t = slice(begin+1, min(end, final)+1)
        # A row is the result of the preceding physics tick, not its input.
        entered = np.flatnonzero((phase[t] == 'travel') & (mode[t] == INTENT[key][0]))
        xy, yaw = _motion(section, np.deg2rad(section[0, 6]))
        result.update(begin=begin, end=end, final=final,
                      reasons=' | '.join(f'{k-begin} {reason}' for k, reason in reasons
                                         if begin <= k <= final and reason),
                      max_tilt_deg=abs(section[:, 4:6]).max(),
                      recovery_ticks=int(section[:, 7].sum()),
                      stage_end=stage[final], phase_end=phase[final],
                      mpc_ticks=int((owner[begin:final, 0] == 1).sum()),
                      ctrl_writes_ok=bool((z['write'][begin:final, 0] == 1).all()),
                      min_load_n=section[:, 10:14].min(),
                      handoff=bool(stage[final] == 'stand' and phase[final] in ('mpc', 'idle')),
                      adopted=bool(stage[final] == 'stand' and phase[final] in ('mpc', 'idle')
                                   and len(section) >= 101 and section[-101:, 9].all()))
        if len(entered):
            a = int(entered[0])
            result.update(entry_s=.01*a, travel_ticks=len(entered),
                          reached=len(entered) == duration-a)
        else:
            a = 0
        if end > final:
            yield result
            continue
        stop = section[duration:duration+221]
        result.update(request_x_m=xy[duration, 0], request_y_m=xy[duration, 1],
                      yaw_at_release_deg=yaw[duration], speed_at_release_m_s=np.linalg.norm(stop[0, 14:16]))
        if len(stop) == 221:
            runtime = _stand(stop)
            stand_owner = None
            if 'sample' in z:
                # A 10 mm forward shift can remain inside the geometry
                # tolerance at release. Wait for actual native-Stand ownership.
                handover = np.r_[False,z['sample'][:,4].astype(bool)]
                handover |= (stage == 'stand') & np.isin(phase, ('mpc','idle'))
                stand_owner = handover[end:end+221]
            geometry = _stand_start(stop,ref,body_speed=key in ('WA','WD')) if ref is not None else None
            stand = _stand_start(stop,ref,owner=stand_owner,body_speed=key in ('WA','WD')) if ref is not None else None
            result['geometry_stand_s'] = None if geometry is None else .01*geometry
            drift = np.linalg.norm(stop[:, 1:3]-stop[0, 1:3], axis=1)
            result.update(runtime_stand_s=None if runtime is None else .01*runtime,
                          stand_s=None if stand is None else .01*stand,
                          slip_mm=1000*_slip(stop), max_brake_m=drift.max(), stop_m=drift[-1],
                          observed_final_slip_mm=1000*_slip(section[duration:]),
                          cycle_net_deg=abs(np.diff(yaw[duration:duration+221:48])).max(),
                          front_pair_air_ms=10*int((stop[:, 10:12] <= 1.).all(1).sum()),
                          speed_after_brake_m_s=np.linalg.norm(stop[-1,14:16]),
                          complete=bool(result['reached'] and result['adopted'] and stand is not None
                                        and result['ctrl_writes_ok'] and not any(
                                            reason and reason != 'stand' for k, reason in reasons
                                            if begin <= k <= final)))
        if key in SHIFTS:
            goal = np.array(SHIFTS[key])
            progress = (xy[duration]-xy[a]) @ (goal/np.linalg.norm(goal))
            hold = xy[max(a, duration-100):duration+1]
            result.update(target_mm=1000*np.linalg.norm(goal),
                          from_entry_mm=1000*progress if len(entered) else None,
                          from_request_mm=1000*(xy[duration]@goal)/np.linalg.norm(goal),
                          error_mm=1000*np.linalg.norm(xy[duration]-xy[a]-goal) if len(entered) else None,
                          last_second_drift_mm=1000*np.linalg.norm(hold-hold[0], axis=1).max(),
                          lost_from_request=int((section[1:, 10:14] <= 1.).any(1).sum()),
                          lost_from_entry=int((section[a+1:, 10:14] <= 1.).any(1).sum()),
                          anchored_request_mm=_maximum_drift(section),
                          anchored_entry_mm=_maximum_drift(section[a:]),
                          return_mm=1000*np.linalg.norm(xy[-1]))
            result['complete'] &= bool(not result['lost_from_request'] and result['anchored_request_mm'] <= 10)
        elif len(entered):
            direction = np.asarray(INTENT[key][1][:2])
            heading = direction/np.linalg.norm(direction)
            displacement = xy[a:duration+1]-xy[a]
            result.update(travel_m=displacement[-1]@heading,
                          path_m=abs(displacement@[-heading[1], heading[0]]).max(),
                          mean_m_s=(displacement[-1]@heading)/(.01*(duration-a)),
                          cruise_m_s=None if duration-a <= 96 else
                          ((displacement[-1]-displacement[96])@heading)/(.01*(duration-a-96)),
                          max_yaw_deg=abs(yaw[a:duration+1]-yaw[a]).max())
        if not result['complete']:
            events = [(k, reason) for k, reason in reasons
                      if begin <= k <= final and reason and reason != 'stand']
            if not len(entered):
                events.append((end, 'no commanded motion'))
            if str(z['fault']) and final == len(rows)-1:
                events.append((final, str(z['fault'])))
            if end+220 <= final and result['stand_s'] is None:
                events.append((end+220, 'Stand deadline'))
            if key in SHIFTS:
                lost = np.flatnonzero((section[:, 10:14] <= 1.).any(1))
                if len(lost):
                    events.append((begin+int(lost[0]),'unsupported shift'))
                feet = section[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
                slipped = np.flatnonzero((np.linalg.norm(feet-feet[0],axis=2) > .01).any(1))
                if len(slipped):
                    events.append((begin+int(slipped[0]),'anchor'))
            if events:
                result['first_failure_tick'],result['first_failure'] = min(events)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows = []
    for p in sorted(args.source.glob('manual-*.npz')):
        with np.load(p, allow_pickle=False) as z:
            rows.extend({'run':p.stem, **row} for row in inspect(z))
    if not rows:
        raise FileNotFoundError(args.source)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['run'], row['key'], 'entry', row['entry_s'], 'Stand', row['stand_s'],
              'adopted', row['adopted'], 'complete', row['complete'], row['fault'], row.get('reasons',''))


if __name__ == '__main__':
    main()
