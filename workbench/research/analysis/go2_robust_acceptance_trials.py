"""Rescore Go2 motor, contact and body histories. No stored verdict is authoritative."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .go2_compound_audit import check_force, measured_stop
from .go2_compound_score import commanded, history, solver_audit, stance_excursion, velocity
from .go2_robust_acceptance_registry import PHASES, digest, parse, require


LEG = np.arange(12).reshape(3, 4).T.ravel()
SHIFT = ('PW', 'PS', 'PA', 'PD')
REFERENCE = ('body', 'joints', 'feet', 'rpy')
PHYSICS_FIELDS = (
    'key', 'seed', 'noise_seed', 'settle', 'pose', 'mu', 'gain', 'delay',
    'gyro_sigma', 'push', 'dynamic', 'domain', 'heading', 'source', 'wait', 'half',
    'phase', 'displacement', 'arm_certificate', 'release_arm_servo', 'limits_cm',
    'r_research_arm', 'r_research_samples', 'walk20', 'physical', 'events', 'train_fraction',
)


def check_condition(condition, actual, *, tail=220):
    """Keep the entire input schedule. A 900-tick stretch also needs a return now."""
    n = condition.get('n', 350)
    require(type(n) is int and n > 0 and actual.get('n', 350) == n, 'release tick')
    require(actual.get('tail', 220) == tail, 'missing required return window')
    fixed = condition.copy()
    if condition.get('suite') in ('E1','E2','E4') and 'physical' in condition:
        # The common controller enables release when it builds a moving-arm
        # trial, after the physical condition itself has been registered.
        if condition.get('dynamic'):
            fixed['release_arm_servo'] = True
        elif 'release_arm_servo' not in fixed and actual.get('release_arm_servo') is False:
            fixed['release_arm_servo'] = False
    fields = PHYSICS_FIELDS
    for key in ("gen2_surface", "gen2_impacts", "gen2_stage_four"):
        if key in fixed or key in actual:
            require(key in fixed and key in actual, "different physical condition")
            fields += (key,)
    require(all(actual.get(k) == fixed.get(k) for k in fields),
            'different physical condition')
    a, b = commanded(condition, n), commanded(actual, n)
    require(np.array_equal(a, b), 'changed command')
    return digest(a.tolist()), digest({k: condition.get(k) for k in fields})


def reference(z, case, stand):
    if case.get('pose') == 'capture':
        ref = {k: z['capture_'+k] for k in REFERENCE}
    else:
        ref = stand
    for k, shape in zip(REFERENCE, ((3,), (12,), (4, 3), (3,))):
        require(ref[k].shape == shape and np.isfinite(ref[k]).all(), 'invalid Stand '+k)
        if case.get('suite') == 'R':
            require(np.array_equal(ref[k], z['r_ref_'+k]), 'changed loaded Stand '+k)
    return ref


def masked_requests(raw, writes, release, role, phases=None):
    """Reconstruct the external ablation at the even 50 Hz decision ticks.

    The actor never sees the release horizon. Odd ticks hold the prior
    request and any remaining motion after masking must follow the same slew.
    """
    size = len(writes)
    require(raw.shape == (size, 12) and np.isfinite(raw).all(), 'missing raw policy proposals')
    k = np.arange(0, size, 2)
    pos = writes[k, 1] == 1
    if role == 'off_walk':
        mask = k < release-48
    elif role == 'off_prebrake':
        mask = (release-48 <= k) & (k < release)
    elif role == 'off_decel':
        mask = (k >= release) & ~pos
    elif role == 'off_land':
        mask = (k >= release) & pos
    elif role in ('off_last_place','off_settle','off_last_both'):
        require(np.shape(phases)==(size,), 'missing placement history')
        active=(np.arange(size)>=release)&(writes[:,1]==1)
        legs=('place_FL','place_FR','place_RL','place_RR')
        appeared=np.stack([np.maximum.accumulate(active & (phases==leg)) for leg in legs])
        last=appeared.all(axis=0)&np.isin(phases,legs)
        mask=active[k]&(((role!='off_settle')&last[k]) |
                        ((role!='off_last_place')&(phases[k]=='settle')))
    else:
        mask = np.full(len(k), role == 'off')
    unmasked = raw[k].copy()
    require(np.array_equal(raw[1::2],raw[:size-1:2]),'policy changed at odd tick')
    affected = k[mask & unmasked.any(1)]
    unmasked[mask] = 0.
    return np.repeat(unmasked, 2, axis=0)[:size], affected


def audit_targets(z, case, role):
    """Check applied bounded offsets against the signal actually written to the legs."""
    from .go2_robust_motor import validate_output
    r, w, t = z['rows'], z['write'], z['robust_targets']
    phases, obs = z['robust_phase'], z['robust_feedback']
    k = len(w)
    require(t.shape == (k, 50) and obs.shape == (k, 52) and phases.shape == (k,)
            and np.isfinite(t).all() and np.isfinite(obs).all()
            and np.array_equal(t[:, 0], np.arange(k)) and np.array_equal(t[:, 1], w[:, 1]),
            'residual timeline')
    request, delta = t[:, 2:14], t[:, 14:26]
    base, target = t[:, 26:38], t[:, 38:50]
    masked = np.array([], dtype=int)
    if ('robust_policy_raw' in z or role in PHASES or
            case.get('robust', {}).get('mode') in ('actor', 'binary', 'context')):
        raw = z['robust_policy_raw']
        expected, masked = masked_requests(raw, w, case.get('n',350), role, phases)
        require(np.array_equal(request,expected), 'masked at wrong phase or unlogged intervention')
    even = delta[::2]
    prev = np.vstack((np.zeros((1, 12)), even[:-1])) if len(even) else even
    expected = np.clip(np.clip(request[::2], -.04, .04), prev-.01, prev+.01)
    require(np.allclose(even, expected, rtol=0, atol=1e-12)
            and np.array_equal(t[1::2, 2:26], t[:k-1:2, 2:26]), 'residual slew or held tick')
    if role == 'off':
        require(not delta.any(), 'off applied a residual')
    pos = w[:, 1] == 1
    applied = delta.copy()
    applied[pos] = delta[pos][:, LEG]
    require(np.allclose(base + applied, target, rtol=0, atol=1e-12), 'final joint order')
    q, dq = r[:-1, 20:32], r[:-1, 32:44]
    gain = case.get('gain', 1.)
    if 'physical' in case:
        gain = np.tile(case['physical']['leg_gain'], 3)
    validate_output(z, dict(case, gain=gain))
    demand = (20*(target-q)-.5*dq)*gain
    lo, hi = np.clip(23.5*(-1-dq/30), -23.5, 0), np.clip(23.5*(1-dq/30), 0, 23.5)
    torque = np.clip(demand, lo, hi)
    actual = torque[:, LEG]
    actual[pos] = target[pos]
    # Compare to a zero correction at the same pre-write state to see clipping.
    zero = np.clip((20*(base-q)-.5*dq)*gain, lo, hi)[:, LEG]
    zero[pos] = base[pos]
    changed = (actual != zero).any(1)
    return dict(nonzero_proposals=int(request.any(1).sum()), active_ticks=int(delta.any(1).sum()),
                masked_updates=len(masked), first_masked=int(masked[0]) if masked.size else None,
                effective_ticks=int(changed.sum()), clipped_ticks=int((~pos & (demand != torque).any(1)).sum()),
                peak_rad=float(abs(delta).max(initial=0.)), phases=sorted(set(phases.tolist())))


def stand_window(ready, n):
    """Evaluate from the next measured tick through the original deadline."""
    require(len(ready) == 220, 'missing last sample')
    hits = np.flatnonzero(ready)
    remaining = np.flatnonzero(~ready)
    start = int(remaining[-1])+2 if remaining.size else 1
    revoked = np.flatnonzero(np.maximum.accumulate(ready) & ~ready)
    issues = []
    if revoked.size:
        issues.append((n+1+int(revoked[0]), 'stand_revoked'))
    for count, reason in ((100, 'home100'), (50, 'stand50')):
        lost = np.flatnonzero(~ready[-count:])
        if lost.size:
            issues.append((n+221-count+int(lost[0]), reason))
    return dict(first_stand=int(hits[0])+1 if hits.size else None,
                stable_tick=start if start <= 220 else None, final_hold=221-start), issues


def movement(rows, case, ready, windows=None, *, rules=None, pulse=None):
    """Compute signed body-axis tracking over each precommitted interval."""
    n = case.get('n', 350)
    k = len(rows)-1
    u = commanded(case, n)
    v = velocity(rows)
    events, stats = [], {}
    if case.get('suite') == 'R' or case.get('group') == 'R':
        return stats, events
    if not ready[0]:
        events.append((0, 'preparation'))
    if windows is None:
        if case.get('switch'):
            ends = [tick for tick, _ in case['switch']] + [n]
            windows = [(end-50, end) for end in ends]
        else:
            windows = [(150, 350)]
    require(windows, 'empty tracking windows')
    tolerance = rules.tolerance if rules else 10
    if rules:
        from .go2_gen2_disturbance import tracking_windows
        windows = tracking_windows(windows, u, pulse)
        require(windows and all(b-a >= 50 for a,b in windows), "short tracking window")
    tracking = []
    for start, end in windows:
        require(0 <= start < end <= n and (u[start:end] == u[start]).all(),
                'invalid or straddled tracking window')
        if end > k:
            continue
        mean = v[start:end].mean(0)
        cmd = u[start]
        active = cmd != 0.
        ratio = 100*mean[active]/cmd[active]
        yaw_leak = float(abs(v[start:end, 2]).mean())
        if np.any(abs(ratio - 100) > tolerance+1e-8):
            events.append((end, 'tracking'))
        if not cmd[2] and yaw_leak > .08+1e-10:
            events.append((end, 'yaw_leak'))
        tracking.append(dict(start=start, end=end, mean=mean.tolist(), command=cmd.tolist(),
                             ratios=ratio.tolist(), mean_abs_yaw=yaw_leak))
    stats['windows'] = tracking
    errors = [abs(x-100) for s in tracking for x in s['ratios']]
    stats['tracking_error'] = max(errors, default=None)
    if k >= n:
        stats.update(distance_xy_m=(v[:n, :2].sum(0)*.01).tolist(),
                     turn_deg=float(np.rad2deg(v[:n, 2].sum()*.01)))
    # Held-axis switches may not stop the ongoing translation. A sign flip
    # itself is allowed to cross zero.
    for tick, _ in case.get('switch', []):
        require(type(tick) is int and 0 < tick < n, 'invalid switch')
        held = np.flatnonzero((u[tick] == u[tick-1]) & (u[tick] != 0))
        for axis in held:
            lo = max(0, tick-10)
            stopped = np.flatnonzero(v[lo:tick+30, axis]*np.sign(u[tick, axis]) <= 0.)
            if stopped.size:
                events.append((lo+1+int(stopped[0]), 'interruption'))
    for start, end in zip([0]+[t for t, _ in case.get('switch', [])],
                          [t for t, _ in case.get('switch', [])]+[n]):
        if not u[start].any() and end <= k:
            if rules and end-start==220:
                pause,issues=rules.restart(ready[start+1:end+1].tolist(),start)
                stats.setdefault("intermediate_stops",[]).append(dict(pause,release=start,restart=end))
                events.extend(issues)
                continue
            # The two historical 140-tick restart schedules report the last
            # 50 as a diagnostic only. New 220-tick stops use the full gate.
            if not ready[start+1:end+1].any():
                events.append((end, 'restart_without_stand'))
            mask = ready[start+1:end+1]
            revoked = np.flatnonzero(np.maximum.accumulate(mask) & ~mask)
            if revoked.size:
                events.append((start+1+int(revoked[0]), 'intermediate_stand_revoked'))
            if end-start == 220:
                _, intermediate = stand_window(mask, start)
                events.extend(intermediate)
    # Check continuous motion sections, excluding explicit neutral requests.
    indices = np.flatnonzero(np.diff(np.r_[False, u[:min(n, k+1)].any(1), False]))
    for start, end in indices.reshape(-1, 2):
        state = ready[start:end]
        mid = np.flatnonzero(state & np.maximum.accumulate(~state))
        if mid.size:
            events.append((int(start+mid[0]), 'midstand'))
    return stats, events


def home_score(path, case, n):
    from .go2_repair_home import inspect
    from .go2_robust_acceptance_directional import additional_home
    info = inspect(path)
    key = case['key']
    with np.load(path, allow_pickle=False) as z:
        if not info['completed']:
            # A physical abort is a measured failure. Missing telemetry with
            # no fault is incomplete evidence, never an inferred final pose.
            end, fault = len(z['rows'])-1, str(z['fault'])
            require(0 <= end < n+220 and fault and not info['primary_pass'],
                    'incomplete directional history without an observed abort')
            failures = {(end, fault)}
            if info.get('first_breach_tick') is not None:
                require(0 <= info['first_breach_tick'] <= end and info['first_breach'],
                        'invalid first breach in aborted trial')
                failures.add((info['first_breach_tick'],info['first_breach']))
            return info, sorted(failures)
        bad = additional_home(z, case, n, info)
    require(info['primary_pass'] is not None, 'unmeasured R distance or hold')
    if not info['primary_pass']:
        bad.append((info.get('first_breach_tick', n+220), info.get('first_breach', 'home_task')))
    if key == 'S':
        if info['front_unloaded_after_transfer_ms'] or not info.get('front_bearing_before_lift'):
            bad.append((n+220, 'forefoot_handoff'))
    if key == 'W' and case.get('walk20') and not info.get('walk_mirror_pass'):
        bad.append((1440, 'walk20'))
    if key in SHIFT:
        require(n == 900, 'wrong fixed-foot duration')
        if info['held_lost_ticks'] or info['held_max_foot_mm'] > 10 or not info['return_stand']:
            bad.append((n+220, 'fixed_foot'))
    return info, bad


def prior_domain(z, case):
    """Retain original H/P/X audits, reconstructing PD *after* the learned offsets.

    The old gain check reconstructed the demand from the CTS action, before
    the new correction was applied. Using that equality for a nonzero policy
    would incorrectly mark an applied residual as a mismatched experiment.
    """
    from . import go2_compound_variation as measured
    from .go2_repair_sensing import arm_metrics
    rows = z['rows']
    require(len(rows) == int(z['domain_ticks']), 'domain clock')
    info = {}
    if case['dynamic'] or case['pose'] == 'capture' or case['domain'] in ('H3', 'H4'):
        arm = measured._arm(z, case, rows, info)
        require(arm is not None, 'unobserved arm motion')
        if case['dynamic']:
            info.update(arm_metrics(z, case))
        if not arm:
            events = [(info[k], k) for k in ('arm_violation_tick', 'arm_contact_tick')
                      if info.get(k) is not None]
            return info, [min(events, default=(len(rows)-1, 'arm_motion'))]
    if case['pose'] == 'capture':
        require(measured._capture(z, case, rows, info), 'capture reference')
    if case['domain'] in ('H3', 'H4'):
        require(measured._mass(z, case, info), 'mass or inertia')
    if case['delay'] or case['gyro_sigma']:
        require(measured._sensor(z, case, rows, info), 'sensor timestamps or samples')
    if case['gain'] != 1.:
        if 'robust_targets' in z:
            gain = z['servo_gain']
            require(gain.shape == (4, 12) and np.isfinite(gain).all() and gain[:2].any()
                    and np.allclose(gain[2:], case['gain']*gain[:2], rtol=1e-6), 'servo gain')
            require((z['write'][:case['n'], 1] == 0).any(), 'no force delivery')
        else:
            require(measured._gain(z, case, rows, info), 'gain not applied')
    if case['push']:
        require(measured._push(z, case, rows, info), 'body impulse')
    else:
        require(not len(z['domain_force']), 'extra force')
    return info, []


def training_stop(rules, ready, release):
    """The nominal pair may only lose credit during the 80 unscored guard ticks."""
    expected = rules.tail
    mask = ready[release+1:]
    require(len(mask)==expected or (rules.name=="flat" and len(mask)==300),
            "missing or extended training observation")
    result, issues = rules.stand(mask[:expected].tolist(), release)
    guard = mask[expected:]
    bad = np.flatnonzero(~guard)
    if len(bad):
        issues.append((release+expected+1+int(bad[0]),"extra_hold_loss"))
    result.update(scored_tail=expected,guard_ticks=len(guard),training_only=True)
    return result, issues


def rescore(path, condition, stand, role, *, windows=None, v2=False, training_clock=False):
    """Run the common F gates on an original compound_trial-format NPZ.

    condition is the pre-registered physical projection, not the runner's own
    self-description. New sensor, terrain, intervention and arm effects are
    additional gates. A physically valid motion alone cannot verify those.
    """
    with np.load(path, allow_pickle=False) as z:
        case = parse(str(z['case']))
        rules = None
        if v2:
            from ..support.go2_gen2_criteria import criteria
            rules = criteria(condition)
        tail = rules.tail if rules else 220
        if training_clock:
            from ..experiments.go2_gen2_credit_clock import contract
            require(v2 and role=="candidate" and contract(condition)==rules and contract(case)==rules,
                    "paired training only")
            require(all(condition[key]==case[key] for key in
                        ("n","tail","stratum","branch","train_block","name","train_parent")),
                    "different training clock")
            tail = condition["tail"]
        command, environment = check_condition(condition, case, tail=tail)
        home = condition.get('suite') == 'R' or condition.get('group') == 'R'
        require((case.get('suite') == 'R') == home, 'missing or substituted Home trial')
        if home:
            require(case.get('r_home') and case['r_mode']==condition['r_mode']
                    and (role not in ('RHome','RFixed') or case['path']==role), 'wrong Home replay')
        require(Path(path).stem == case['name'], 'trial name')
        rows, writes, times = z['rows'], z['write'], z['ms']
        fault = str(z['fault'])
        k, n = len(rows)-1, case.get('n', 350)
        check = case
        if 'physical' in condition:
            check = dict(case, mu=np.asarray(condition['physical']['foot_friction'])/.8)
        history(z, check, rows, writes, times, fault)
        require(np.isin(writes[:, 1], [0, 1]).all() and z['boot'].shape == ()
                and z['boot'].dtype.kind == 'b' and np.isfinite(z['prep']).all(),
                'invalid ownership audit')
        ref = reference(z, case, stand)
        ready = measured_stop(rows, ref)
        require(np.array_equal(ready, rows[:, 9]), 'reported Stand disagrees with measured state')
        single, audited, solo, independent = solver_audit(z, case, writes)
        require(audited, 'missing solver evidence')
        mppi = role == 'MPPI'
        require((case['path'] == 'A') == mppi, 'wrong solver branch')
        events = []
        if fault:
            events.append((k, fault))
        if k != n+tail:
            events.append((k, 'early_termination'))
        if not single:
            bad = np.flatnonzero(writes[:, 0] != 1)
            events.append((int(bad[0]) if bad.size else 0, 'writer'))
        if not mppi:
            if not solo:
                events.append((0, 'solver_dependence'))
            if (condition.get('group') == 'boot' or condition.get('boot')) and not independent:
                events.append((0, 'solver_boot'))
        if single and (solo or mppi):
            check_force(z, case, dict(audited=audited, ticks=k, fault=fault, solo=solo,
                                     submits=int(writes[-1, 5])))
        src = z['source']
        pulse = None
        limits = np.full(len(rows), rules.tilt if rules else 10)
        if rules:
            from .go2_gen2_disturbance import impact, intervals
            pulse = impact(condition, z, k)
            for onset, deadline in intervals(pulse):
                # At the deadline measured roll and pitch must already be back in bounds.
                limits[onset+1:deadline] = 20
        for mask, label in ((abs(rows[:, 4:6]).max(1) > limits, 'tilt'),
                            (rows[:, 7] != 0, 'recovery'), (rows[:, 8] != 0, 'reposition'),
                            (rows[:, 3] < .20, 'body_height')):
            indices = np.flatnonzero(mask)
            if indices.size:
                events.append((int(indices[0]), label))
        if k >= 9:
            loss = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(
                rows[:, 10:14].sum(1) < 1., 10).all(1))
            if loss.size:
                events.append((int(loss[0]+9), 'support_loss'))
        if windows is None and 'windows' in condition:
            windows = [(p['start'], p['end']) for p in condition['windows']
                       if p['kind'] in ('terrain', 'track')]
        stats, motion_events = movement(rows, condition, ready, windows, rules=rules, pulse=pulse)
        if rules:
            stats.update(criteria_version=2, profile=rules.name, impact_window=pulse)
            if "gen2_impacts" in condition:
                observed = intervals(pulse)
                stats["impact_delivery"] = dict(
                    planned=len(condition["gen2_impacts"]["events"]), reached=len(observed),
                    completed=sum(b-50 <= k for _, b in observed),
                    recovery_observed=sum(b <= k for _, b in observed))
        events.extend(motion_events)
        if k == n+tail:
            if training_clock:
                stop, issues = training_stop(rules,ready,n)
            else:
                stop, issues = (rules.stand(ready[n+1:].tolist(), n) if rules
                                else stand_window(ready[n+1:], n))
            stats.update(stop)
            events.extend(issues)
            if case.get('suite') == 'R':
                info, issues = home_score(path, case, n)
                stats['directional'] = info
                events.extend(issues)
            brake = rows[n:n+rules.tail+1] if training_clock else rows[n:]
            stats.update(brake_peak_mm=float(1000*np.max(np.linalg.norm(
                brake[:, 1:3]-brake[0, 1:3], axis=1))), brake_slip_mm=float(stance_excursion(brake).max()),
                brake_net_deg=float(abs(np.diff(np.rad2deg(np.unwrap(np.deg2rad(brake[::48, 6]))))).max()))
        if 'robust_targets' in z and k:
            stats['residual'] = audit_targets(z, case, role)
        elif k and (role in ('candidate', 'off', *PHASES) or role.startswith(('nominal-', 'dr-'))) and case.get('suite') != 'R':
            raise ValueError('missing applied actions')
        for name, shape in [('stand', (12,)), ('arm0', (14,)), ('mu', (4,)), ('history0', (237,))]:
            require(z[name].shape == shape and np.isfinite(z[name]).all(), 'missing initial '+name)
        initial = digest([rows[0, 1:56].tolist()] +
                         [z[name].tolist() for name in ('arm0', 'stand', 'mu', 'history0')])
        first, cause = min(events, default=(None, ''))
        return dict(execution='aborted' if fault else 'finished', status='FAIL' if events else 'PASS',
                    ticks=k, release=n, owners=sorted(set(src[:, 0].tolist())), fault=fault,
                    first_violation=first, reason=cause, violations=sorted(events),
                    roll=float(abs(rows[:, 4]).max()), pitch=float(abs(rows[:, 5]).max()),
                    solver_free=bool(solo), independent=bool(independent), command_hash=command,
                    environment_hash=environment, initial_hash=initial, **stats)
