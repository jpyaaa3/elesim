"""Physical arm evidence for C/D regressions and instrumented E conditions.

The arm actuator is sampled after the step. Arm array index i therefore belongs
to leg state i+1. Sensor stamps index the state history including state zero.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .go2_compound_audit import measured_stop
from .go2_compound_score import commanded
from . import go2_compound_variation as variation
from .go2_repair_sensing import arm_metrics
from .go2_robust_acceptance_registry import Evidence, checked_path, digest, parse, require
from .go2_robust_acceptance_trials import REFERENCE, check_condition, reference, stand_window
from .go2_robust_domain import _agree
from ..experiments import go2_compound_domains as model
from ..experiments.go2_robust_domain import timestamps
from ..experiments.go2_robust_reserve_cases import ARM_CERTIFICATE

# Public denominators, from the C/D archive and the E1/E2/E4 roster. This
# includes static Home loaded by H3/H4, and the instrumented Home controls.
_COUNTS = {
    'C_old': (16, 16, 16), 'C_new': (4, 4, 4), 'C_blind': (8, 8, 16),
    'D': (44, 44, 80), 'E1': (4, 4, 16), 'E2': (24, 48, 120), 'E4': (0, 0, 24),
}
_MODES = ('capture', 'roundtrip', 'home')
_HINGES = ('j_plate_housing', 'j_housing_wedge', 'j_wedge_node0',
           *(f'j_node{i}_node{i+1}' for i in range(9)))
_CLAWS = {'j_gripper_base_claw_left', 'j_gripper_base_claw_right'}
_TOL = np.repeat(model.TRACKING, [1,1,5,5])


def _tests(cases):
    slots, counts, families = {}, Counter(), Counter()
    for item in cases:
        split, c = item['split'], item['condition']
        if split not in _COUNTS:
            continue
        domain = c.get('domain')
        if split == 'E1' and item['group'] not in ('H','P','X'):
            continue
        if split not in ('E1','E2','E4') and domain not in ('H1','H2','H3','H4','X1','X2'):
            require(not c.get('dynamic') and c.get('pose') != 'capture', 'unmapped arm exposure')
            continue
        if split in ('E1','E2','E4'):
            require(c.get('suite') == split and c.get('group') == item['group'], 'wrong arm assay')
        if split == 'E2':
            require(str(c['family'])==item['group'], 'E2 arm family')
            families[c['family']] += 1
            mode = {1:'capture', 2:'roundtrip', 5:'roundtrip'}.get(c['family'], 'home')
        else:
            mode = {'H1':'capture', 'X1':'capture', 'H2':'roundtrip', 'X2':'roundtrip'}.get(domain, 'home')
        require(c['dynamic'] is (mode=='roundtrip') and c['pose']==('capture' if mode=='capture' else 'home'),
                'wrong arm posture or round trip')
        require('candidate' in item['roles'] and item['id'] not in slots, 'missing or repeated arm candidate')
        slots[item['id']] = item, mode
        counts[split,mode] += 1
    require(counts == Counter({(s,m):n for s,values in _COUNTS.items()
                               for m,n in zip(_MODES,values,strict=True) if n}), 'arm coverage')
    require(families == dict.fromkeys(range(1,9),24), 'incomplete E2 arm families')
    return slots


def _observations(z, c, rows, indices, full):
    """Check timing against the current and preceding physical samples."""
    k = len(rows)-1
    actor = c.get('robust',{}).get('mode')=='actor' or 'rl_checkpoint' in z
    if full:
        clock = z['sensor_timestamp']
        require(clock.dtype.kind in 'iu' and np.array_equal(clock, timestamps(c)[:len(rows)])
                and np.array_equal(clock[:,0],clock[:,2]), 'arm acquisition timestamps')
        stamps = clock[:-1,2]
        truth = z['e2_arm_truth']
        require(truth.shape==(k+1,24) and np.isfinite(truth).all(), 'arm state history')
        _agree(truth[0,:12], z['arm0'][indices], 'arm start')
        _agree(truth[1:,:12], z['arm_measured'], 'physics-boundary arm position')
        if z['arm_log'].size:
            _agree(truth[1:,12:], z['arm_log'][:,0,indices], 'physics-boundary arm velocity')
        if z['arm_dq0'].size:
            _agree(truth[0,12:], z['arm_dq0'], 'initial arm velocity')
        _agree(z['e2_arm_sensed'], truth[clock[:,2]], 'delayed arm measurements')
    else:
        delay = c['delay']
        require(type(delay) is int and delay >= 0, 'legacy delay')
        stamps = np.maximum(0,np.arange(k)-delay)
        truth = None
    if actor or 'rl_sensors' in z:
        samples = z['rl_sensors']
        require(samples.shape==(k,26) and np.isfinite(samples).all()
                and np.array_equal(samples[:,:2],np.c_[np.arange(k),stamps]),
                'arm actor clock')
        dq0 = z['arm_dq0']
        require(dq0.shape==(12,) and np.isfinite(dq0).all(), 'initial arm velocity')
        initial = np.r_[z['arm0'][indices],dq0]
        if c['dynamic'] and not full:
            truth = np.vstack([initial,np.c_[z['arm_measured'],z['arm_log'][:,0,indices]]])
        if truth is not None:
            _agree(samples[:,2:],truth[stamps],'delayed arm delivery')
        else:
            # In the legacy fixed case the mover sets the ideal pose before
            # sampling the actor. The separate post-step truth is not that read.
            _agree(samples[0,2:],initial,'initial arm feedback')
            require(np.all(abs(samples[:,2:14]-np.repeat(model.arm_target(c,0),[1,1,5,5]))<=_TOL),
                    'wrong fixed-pose feedback')
            repeated = np.flatnonzero(np.diff(stamps)==0)
            _agree(samples[repeated+1,2:],samples[repeated,2:],'reused arm feedback')
    return dict(max_age_ticks=int(np.max(np.arange(k)-stamps)),
                repeated_samples=int(np.count_nonzero(np.diff(stamps)==0)),
                actor_samples=k if 'rl_sensors' in z else 0)


def _motion(z,c,indices,n):
    """Measure joint speeds and generalized forces at the physics boundary."""
    require(c.get('arm_diagnostics') and c.get('release_arm_servo'), 'arm diagnostics or servo release')
    stats = arm_metrics(z,c)
    require(stats['arm_hinges_servo_nm'] < 1.e-8 and stats['arm_slide_servo_n'] < 1.e-8,
            'moving arm servo interference')
    moving = z['arm_log'][:n][:,:,indices[1:]]
    require(len(moving)>0 and np.max(abs(moving[:,0])) > 0. and np.max(abs(moving[:,2])) > 0.,
            'no measured arm velocity or generalized force during motion')
    stats.update(moving_speed_rad_s=float(abs(moving[:,0]).max()),
                 moving_generalized_nm=float(abs(moving[:,2]).max()))
    return stats


def _returned(measured, ready, n, tail=220):
    """Observe a 100-sample Home hold after measured return, inside both recordings."""
    reached = np.flatnonzero((abs(measured-np.repeat(model.CAPTURE,[1,1,5,5]))<=_TOL).all(1))
    returned = (abs(measured-np.repeat(model.HOME,[1,1,5,5]))<=_TOL).all(1)
    capture = int(reached[0])+1 if reached.size else None
    home = None
    if capture is not None:
        hits = np.flatnonzero(returned[capture:])
        if hits.size:
            home = capture+int(hits[0])+1
    issues = []
    last = len(measured)
    hold = None
    if capture is None or capture>n:
        issues.append((min(last,n),'missing_measured_capture'))
    if home is None:
        issues.append((last,'missing_measured_home_return'))
    else:
        # The last 100 post-release samples are checked separately even if
        # the arm entered its Home tolerance before the gait was released.
        end = min(home+220,last)
        active = ready[home+1:end+1] & returned[home:end]
        if len(active)>=100:
            starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(active,100).all(1))
            if starts.size:
                hold = home+1+int(starts[0])
        if hold is None:
            issues.append((end,'no_home100_after_arm_return'))
    if last>=n+tail:
        lost = np.flatnonzero(~returned[n+tail-100:n+tail])
        if lost.size:
            issues.append((n+tail-99+int(lost[0]),'arm_left_home'))
    return dict(capture_state=capture, home_state=home, post_return_hold_start=hold),issues


def inspect_arm(z, condition, stand, *, rules=None):
    """Return evidence from one NPZ. Unverifiable inputs raise, physical misses fail."""
    c = parse(str(z['case']))
    tail = rules.tail if rules else 220
    check_condition(condition,c,tail=tail)
    full = condition.get('suite') in ('E1','E2','E4')
    rows = z['rows']
    n, k = c['n'], len(rows)-1
    fault = str(z['fault'])
    require(rows.shape==(k+1,59) and k>0 and np.isfinite(rows).all()
            and np.array_equal(rows[:,0],np.arange(k+1)) and z['domain_ticks'].shape==()
            and z['domain_ticks']==k+1
            and (k==n+tail or k<n+tail and fault), 'arm time coverage')
    _agree(rows[:,56:], commanded(c,k), 'arm trial command and release', 1.e-10)
    names = z['arm_joint_names'].tolist()
    indices = [j for j,name in enumerate(names) if 'claw' not in name]
    require(len(names)==14 and tuple(names[i] for i in indices)==_HINGES
            and set(names)-set(_HINGES)==_CLAWS, 'wrong arm joint order')
    q0, target, measured, contacts = (z[name] for name in
                                      ('arm0','arm_target','arm_measured','domain_contacts'))
    require(q0.shape==(14,) and measured.shape==(k,12) and target.shape==(k,4)
            and all(np.isfinite(a).all() for a in (q0,target,measured)), 'missing arm telemetry')
    require(contacts.shape==(len(contacts),3) and contacts.dtype.kind in 'iu'
            and np.all((0<=contacts[:,0]) & (contacts[:,0]<k))
            and np.all(np.diff(contacts[:,0])>=0), 'invalid arm contact history')
    require(c['pose'] in ('home','capture') and type(c['dynamic']) is bool
            and not (c['dynamic'] and c['pose']=='capture'), 'arm posture')
    if c.get('arm_diagnostics') or ('arm_log' in z and z['arm_log'].size):
        require(z['arm_log'].shape==(k,3,14) and np.isfinite(z['arm_log']).all(),
                'incomplete arm boundary log')
    if full:
        require(c['suite']==condition['suite'] and c['group']==condition['group'], 'arm suite mismatch')
        path = [e for e in c['events'] if e['type']=='arm']
        require(path==([dict(type='arm',tick=0,end=n,path='home_capture_home')] if c['dynamic'] else []),
                'arm event clock or path')
    if c['pose']=='capture' or c['dynamic']:
        require(digest(c['arm_certificate'])==ARM_CERTIFICATE
                and c['arm_certificate']==model.certify_arm(), 'uncertified arm path or tolerance')
    info, issues = {}, []
    if c['dynamic']:
        info.update(_motion(z,c,indices,n))
    # The common variation scorer exposes the command index of the first
    # miss. Report its resulting physical state tick independently below.
    ok = variation._arm(z,c,rows,info)
    require(ok is not None and info['arm_command_ok'] and info['arm_certificate_ok'] is not False,
            'unverified arm command or certificate')
    info.update(_observations(z,c,rows,indices,full))
    if c['pose']=='capture':
        require('capture_loads' in z and variation._capture(z,c,rows,info),
                'missing measured capture reference')
    ref = reference(z,c,stand)
    ready = measured_stop(rows,ref)
    require(np.array_equal(rows[:,9],ready), 'wrong Stand reference or flags')
    if not ready[0]:
        issues.append((0,'unsettled_arm_start'))
    if (abs(q0[indices]-np.repeat(model.arm_target(c,0),[1,1,5,5])) > _TOL).any():
        issues.append((0,'initial_arm_tracking'))
    for label in ('arm_violation_tick','arm_contact_tick'):
        if info.get(label) is not None:
            issues.append((int(info[label])+1,label))
    if k==n+tail:
        hold,bad = rules.stand(ready[n+1:].tolist(),n) if rules else stand_window(ready[n+1:],n)
        info.update(hold)
        issues.extend(bad)
    if c['dynamic']:
        returned,bad = _returned(measured,ready,n,tail)
        info.update(returned)
        issues.extend(bad)
    if fault:
        issues.append((k,fault))
    if not info['arm_path_ok']:
        issues.append((k,'arm_path'))
    issues = sorted(set(issues))
    at,why = issues[0] if issues else (None,'')
    return dict(passed=not issues, first_violation=at, reason=why, issues=issues,
                release=n, measured_ticks=k, reference=c['pose'], **info)


def arm_motion(ctx):
    """The acceptance dispatcher turns unavailable evidence into INCOMPLETE."""
    slots = _tests(ctx.plan['cases'])
    path = ctx.freeze['stand']
    ref_path = checked_path(ctx.root,path,ctx.freeze['files'][path])
    with np.load(ref_path,allow_pickle=False) as z:
        stand = {key:z[key] for key in REFERENCE}
    files = {path:ctx.freeze['files'][path]}
    counts, passed, records = Counter(), Counter(), {}
    for name,(item,mode) in sorted(slots.items()):
        slot = name,'candidate'
        score = ctx.scores[slot]
        require(score['status'] in ('PASS','FAIL') and score['path'] not in files,
                'missing or duplicate arm history '+name)
        source = checked_path(ctx.root,score['path'],score['sha256'])
        require(Path(ctx.paths[slot])==source, 'substituted arm history '+name)
        with np.load(source,allow_pickle=False) as z:
            policy = ctx.freeze['policies']['candidate']
            require(str(z['case_id'])==name and str(z['role'])=='candidate'
                    and str(z['plan_hash'])==ctx.plan_hash and str(z['freeze'])==policy['id']
                    and str(z['policy_sha256'])==ctx.freeze['files'][policy['checkpoint']],
                    'wrong arm evidence '+name)
            try:
                from ..support.go2_gen2_criteria import frozen_rules
                result = inspect_arm(z,item['condition'],stand,rules=frozen_rules(ctx.freeze,item))
            except (KeyError,ValueError,AssertionError) as exc:
                raise ValueError(f'{name} arm evidence {exc}') from exc
        counts[mode]+=1
        passed[mode]+=result['passed']
        records[name]=dict(mode=mode,split=item['split'],**result)
        files[score['path']]=score['sha256']
    return Evidence(counts==passed,files,dict(registered=dict(counts),passed=dict(passed),
                    certificate=ARM_CERTIFICATE,tracking=list(model.TRACKING),cases=records))
