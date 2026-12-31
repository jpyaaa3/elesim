"""Installed Sim/Pilot/UI evidence. A successful MPC-only run cannot clear G."""
from __future__ import annotations

import json

import numpy as np

from .go2_repair_pivot_task import load_trace, owner, solved_contacts
from .go2_repair_pivot_ui import observations, valid_hold
from .go2_robust_acceptance_registry import Evidence, checked_path, digest, read, require
from . import go2_robust_live_capture as capture
from ..experiments.go2_compound_domains import HOME, TRACKING


def _first(rows, predicate, start=0):
    return next((i for i in range(start,len(rows)) if predicate(rows[i])),None)


def _clockwise(cmd):
    return np.shape(cmd)==(3,) and np.allclose(cmd,[0.,0.,-.15],atol=1.e-6,rtol=0.)


def _parked(p):
    return p['stage']=='capture_reached' or (
        p['stage']=='completed' and p['phase'] in ('reacquire','hug'))


def _pilot_samples(stream, scan):
    """Use individual Sim timestamps. A gap between two UI reports is not a sample."""
    for line in stream:
        for key, sample in observations((line,)):
            observed = json.loads(line).get('scan') or {}
            require(all(scan[k] and scan[k]==observed.get(k)
                        for k in ('sim_boot_id','sim_id','job_id')), 'UI sample from another scan or boot')
            phase, stage, segment, request, *_ = key
            yield dict(phase=phase, stage=stage, segment=segment, request=request, cmd=sample['cmd'],
                       first_sim_s=sample['time'], last_sim_s=sample['time'])


def _pilot_order(phases, rows, info, enabled):
    """Join the installed Pilot evidence on Sim time, never wall time or row count."""
    if not enabled:
        require(not any(p['request']=='cw' for p in phases),'disabled UI requested Home pivot')
        return
    i = info['pivot_request']
    start, end = rows[i]['sim_time_s'], rows[info['request_last']]['sim_time_s']
    turn = _first(phases,lambda p: p['phase']=='move_grasp' and p['stage']=='turn_before_translation'
                  and p['request']=='cw' and p['segment']==rows[i]['segment']
                  and start<=p['first_sim_s']<=end and _clockwise(p['cmd']))
    require(turn is not None, 'missing simultaneous Pilot command and Sim pivot request')
    info['pilot_pivot_s'] = phases[turn]['first_sim_s']
    if info.get('approach') is None or not info['parked']:
        return
    # The Pilot can start translating while completing its residual turn.
    # A previous parking or camera approach cannot close this command.
    approach = rows[info['approach']]['sim_time_s']
    park = _first(phases,lambda p: _parked(p) and approach<p['first_sim_s']<=rows[-1]['sim_time_s'],turn+1)
    require(park is not None,'no parking after the measured MPC approach')
    info['pilot_park_s'] = phases[park]['first_sim_s']


def mpc_commands(rows, start):
    """Locate real MPC commands without assuming a stop between turn and translation."""
    def yaw(r):
        return (r['request']!='cw' and np.isfinite(r['target']) and abs(r['target'])>1.e-6
                and abs(r['cmd'][2])>1.e-6 and r['target']*r['cmd'][2]>0.)

    def xy(r):
        return np.linalg.norm(r['cmd'][:2])>1.e-6

    def first(test):
        return _first(rows,lambda r: owner(r)=='MPC' and test(r),start)

    return dict(residual=first(yaw), approach=first(xy), combined=first(lambda r: xy(r) and yaw(r)),
                mpc_zero=first(lambda r: np.linalg.norm(r['cmd'])<=1.e-6))


def pivot_response(rows):
    """Only an actual clockwise request followed by travel is a policy call."""
    i = _first(rows,lambda r:r['request']=='cw')
    require(i is not None,'no actual clockwise request from Pilot')
    row = rows[i]
    require(isinstance(row['segment'],str) and row['segment'] and not row['segment'].startswith('teleop-')
            and row['arm_home'] and _clockwise(row['cmd']), 'wrong pivot request')
    s = row['snapshot']
    support = solved_contacts(s,i)
    require(len(support)==3 and np.all(support[:,:,2]>5.) and
            s['last_mode']=='position' and not s['pending'], 'unsupported pivot entry')
    q = np.asarray(row['arm'])
    require(q.shape==(4,) and (abs(q-HOME)<=TRACKING).all(), 'arm not Home at pivot')
    entry = _first(rows, lambda r: r['segment']==row['segment'] and owner(r)=='Home'
                   and r['phase']=='travel' and r['output']>0, i)
    change = _first(rows,lambda r: r['request']!='cw' or r['segment']!=row['segment'],i)
    last = len(rows)-1 if change is None else change-1
    info = dict(pivot_request=i,request_last=last,entry=entry,entry_min_n=float(support[:,:,2].min()))
    if entry is None:
        return info, [(i,'rejected_or_no_output')]
    errors = []
    if entry>=i+1000:
        errors.append((i+1000,'late_entry'))
    stop = _first(rows, lambda r: owner(r)!='Home' or r['phase']!='travel',entry)
    if stop is None or stop<=entry+100:
        return info, errors+[(entry,'short_or_unfinished_turn')]
    if last<stop-1:
        errors.append((last+1,'request_not_continuous'))
    invalid = next((k for k in range(i,stop)
                    if not rows[k]['arm_home'] or not _clockwise(rows[k]['cmd'])),None)
    if invalid is not None:
        errors.append((invalid,'invalid_pivot_command_or_arm'))
    stalled = np.flatnonzero(np.diff([r['output'] for r in rows[entry:stop]])!=1)
    if len(stalled):
        errors.append((entry+int(stalled[0])+1,'discontinuous_home_output'))
    measured = np.unwrap([r['base_yaw_rad'] for r in rows[entry:stop+1]])
    rate = (measured[-1]-measured[100])/(.01*(stop-entry-100))
    targets = np.stack([r['leg_target'] for r in rows[entry:stop]])
    if not np.any(np.diff(targets,axis=0)) or not .9<=rate/-.15<=1.1:
        errors.append((stop,'missing_motor_or_turn_response'))
    info.update(turn_stop=stop,rate_rad_s=float(rate),**mpc_commands(rows,stop))
    residual, approach = info['residual'], info['approach']
    if approach is None or residual is None:
        errors.append((stop,'missing_residual_or_approach'))
    elif residual>approach:
        errors.append((approach,'approach_before_residual'))
    return info, errors


def installed(report, phases, rows, condition, *, enabled):
    """Reconcile sparse grasp decisions with the complete one-writer physics log."""
    require(all(report[k]==condition[k] for k in ('fixture_asset','fixture_sim_placement_only','system_id'))
            and report['evaluation_mode']=='installed' and report['check_kind']=='full_mobile',
            'different fixture or non-installed task')
    resets = report['reset_requests']
    require(len(resets)==1 and resets[0]['before_epoch']==0 and resets[0]['after_epoch']==1,
            'unexpected scene reset')
    m = report['mobile']
    views, home = m['scan_handoff'],m['arm_return']
    require(report['scan']['accepted_views']==2==views['accepted_views']==views['mapped_views']
            and views['fresh'] is True and views['quality_ok'] is True and home['strategy']=='continuous_home'
            and home['duration_s']>0 and np.allclose(home['goal_q'],HOME,atol=1.e-8,rtol=0.),
            'unverified two-view acquisition or arm return')
    require(rows and all(row['writes']==1 and row['calls'] in (0,1)
                         and owner(row) in ('MPC','Home')
                         and not (row['calls'] and row['phase']=='travel') for row in rows),
            'unknown or missing writer')
    time = np.asarray([r['sim_time_s'] for r in rows])
    motor = np.asarray([r['leg_target'] for r in rows])
    # The installed UI makes its single 0 -> 1 launch reset after Sim has
    # already been holding still. Keep every row, including the initial hold.
    resets_at = np.flatnonzero([r.get('scene_reset',False) for r in rows])
    require(len(resets_at)<=1,'multiple Sim clock resets')
    delta=np.diff(time)
    if len(resets_at):
        at=int(resets_at[0])
        require(at>0 and time[at]==0. and all(
            not r['request'] and not r['output'] and not np.any(r['cmd']) and owner(r)=='MPC'
            for r in rows[:at]),'clock reset during motion or active task')
        delta=np.delete(delta,at-1)
    require(motor.shape==(len(rows),12) and np.isfinite(motor).all()
            and np.isfinite([r['base_yaw_rad'] for r in rows]).all()
            and np.isfinite(time).all() and np.allclose(delta,.01,atol=1.e-6,rtol=0.),
            'missing physics ticks or motor outputs')
    faults = [(r['tick'],'controller_fault') for r in rows if r['recovery'] or r['fault']]
    info = {}
    if enabled:
        info, events = pivot_response(rows)
        faults.extend(events)
        request = rows[info['pivot_request']]
        matching = [p for p in phases if p['request']=='cw' and p['segment']==request['segment']
                    and p['stage']=='turn_before_translation']
        require(any(p['first_sim_s']<=time[info['request_last']] and
                    p['last_sim_s']>=time[info['pivot_request']] for p in matching),
                'UI did not report the requested pivot segment')
    else:
        require(all(owner(r)=='MPC' and not r['request'] and not r['output'] for r in rows),
                'disabled control ran Home')
    hold = m.get('hold_evaluation') or {}
    admission = m.get('grasp_admission') or {}
    physical = valid_hold(report) and hold['tick']==m.get('verified_hold_tick') and all(
        hold[k] is False for k in ('forbidden','wrong_face','joint_bounds_fault','physical_fault'))
    parked = (admission.get('reason')=='accepted' and admission.get('stage')=='stand'
              and admission.get('capture_margin_mm',-1.)>=0.
              and any(_parked(p) for p in phases))
    sequence = [e['phase'] for e in m.get('events',[])]
    order = iter(sequence)
    complete = all(phase in order for phase in ('scan','plan_grasp','move_grasp','hug','verify'))
    if not (parked and complete and physical):
        faults.append((len(rows)-1,'incomplete_parking_hug_or_lift_hold'))
    return dict(info, parked=parked, hold_s=hold.get('hold_s'), hold=bool(physical),
                motion_ticks=len(rows), views=2), sorted(faults)


def trial(ctx, case, record, path):
    role = record['role']
    require(role in ('candidate','off'),'unknown task owner')
    condition = case['condition']
    files = read(path)
    paths = {k:checked_path(ctx.root,files[k]['path'],files[k]['sha256'])
             for k in ('trace',*capture.INPUTS)}
    require(len(set(paths.values()))==len(paths),'reused installed input')
    capture.placement(paths['placement'],condition)
    report = read(paths['report'])
    setup, rows = load_trace(paths['trace'])
    policy = ctx.freeze['policies'][role]
    checkpoint = ctx.freeze['files'][policy['checkpoint']]
    evidence = capture.tag(ctx.freeze,ctx.plan_hash,role)
    require(case['id']==evidence['case_id'] and read(paths['evidence'])==evidence,
            'unbound installed inputs')
    capture.validate(setup,evidence,capture.expected_sources(ctx.freeze,role),files['evidence']['sha256'])
    pins = dict(enabled=role=='candidate',seed=condition['seed'],
                sim_boot_id=report['scan']['sim_boot_id'],gpu_uuid=condition['gpu_uuid'])
    require(all(setup[k]==v for k,v in pins.items()) and setup['sim_boot_id'],
            'unbound policy, boot, host or live task')
    with paths['telemetry'].open() as stream:
        phases = list(_pilot_samples(stream,report['scan']))
    summary, errors = installed(report,phases,rows,condition,enabled=role=='candidate')
    _pilot_order(phases,rows,summary,role=='candidate')
    first, reason = min(errors,default=(None,''))
    # The two independent scans need a common scene. Their measured foot
    # placements after grasp planning are observations, not a shared reset.
    return dict(status='FAIL' if errors else 'PASS',first_violation=first,reason=reason,violations=errors,
                bundle=policy['id'],policy_sha256=checkpoint,execution='finished',ticks=len(rows),
                initial_hash=digest([condition['fixture_asset'],condition['fixture_sim_placement_only']]),
                command_hash=digest([case['id'],report['check_kind']]),
                environment_hash=digest(condition),boot_id=setup['sim_boot_id'],sources=files,**summary)


def live_task(ctx):
    files, results = {}, {}
    for case in ctx.plan['cases']:
        if case['split']!='G' or case['group']!='auto':
            continue
        clips = set()
        for role in ('candidate','off'):
            x = ctx.scores[case['id'],role]
            require(x['status'] in ('PASS','FAIL'), 'no verified installed task')
            for key, src in x['sources'].items():
                if key!='placement':
                    require(src['sha256'] not in clips, 'reused installed task evidence')
                    clips.add(src['sha256'])
                files[src['path']] = src['sha256']
            results[role] = {k:x[k] for k in ('boot_id','parked','hold_s','hold','status')}
    require(len(results)==2 and results['candidate']['boot_id']!=results['off']['boot_id'],
            'missing paired installed runs')
    return Evidence(results['candidate']['status']=='PASS',files,results)
