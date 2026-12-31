"""Follow registered D2 observations through frozen inference and the physical PD."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .go2_compound_score import commanded
from .go2_robust_acceptance_arm import _CLAWS, _HINGES
from .go2_robust_acceptance_registry import Evidence, PHASES, checked_path, digest, parse, require
from .go2_robust_acceptance_trials import check_condition
from .go2_robust_domain import _agree, _sensors
from .go2_robust_motor import validate_output
from .go2_robust_training_audit import replay
from ..experiments.go2_compound_trial import instrumented_domain
from ..experiments.go2_robust_heading import ContactDatum


def _terrain_feet(z, rows, stand):
    # Safety uses the collision-map height. The actor gets only the running
    # contact estimate, retaining the previous estimate during flight.
    world = z['terrain_world']
    require(world.shape == (len(rows), 5, 3) and np.isfinite(world).all(), 'terrain source')
    neutral = ContactDatum(stand).standing
    _agree(z['terrain_neutral'], neutral, 'terrain Stand', 1.e-7)
    feet = world[:, 1:].copy()
    _agree(world[:, 0, :2], rows[:, 1:3], 'terrain body xy')
    _agree(feet - world[:, :1], rows[:, 44:56].reshape(-1, 4, 3) - rows[:, None, 1:4],
           'terrain body to foot offsets', 1.e-7)
    levels = np.zeros(len(rows))
    for i, loaded in enumerate(rows[:, 10:14] > 5.):
        if loaded.any():
            height = float(np.median((feet[i, :, 2] - neutral)[loaded]))
            levels[i] = 0. if abs(height) <= .01 else height
        elif i:
            levels[i] = levels[i-1]
    _agree(z['terrain_estimate'], levels, 'contact height', 1.e-7)
    feet[:, :, 2] -= levels[:, None]
    return feet.reshape(-1, 12)


def _common_clock(z, c, rows, stand):
    delay = c.get('delay', 0)
    sigma = c.get('gyro_sigma', 0.)
    require(type(delay) is int and delay in (0, 1, 2) and sigma >= 0.
            and 'sensor_timestamp' not in z, 'sensor delay or noise')
    ticks = np.arange(len(rows))
    stamps = np.maximum(0, ticks-delay)
    # A new noise sample is drawn on delivery, including repeated acquisitions.
    data = np.c_[rows[:, 1:4], np.deg2rad(rows[:, 4:7]), rows[:, 10:56]][stamps]
    if c.get('suite') == 'E3':
        require(not delay and not sigma, 'unexpected terrain delay')
        data[:, 40:] = _terrain_feet(z, rows, stand)
    if sigma:
        noise = np.random.default_rng(c['noise_seed']).normal(0., sigma, (len(rows), 3))
        _agree(z['domain_gyro_noise'], noise, 'gyro source')
        data[:, 13:16] += noise
    if delay or sigma:
        require(int(z['domain_ticks']) == len(rows), 'domain clock')
        _agree(z['domain_sensed'], data, 'delayed sensor source', 1.e-7)
    feedback = np.c_[rows[:, 56:], data[:, 3:6], data[:, 10:16], data[:, 6:10], data[:, 16:]]
    _agree(z['robust_feedback'], feedback[:-1], 'delivered body and leg samples', 1.e-7)
    return np.repeat(stamps[:-1, None], 4, axis=1)


def _arm(z, c, clocks):
    k = len(clocks)
    names = z['arm_joint_names'].tolist()
    columns = [i for i, name in enumerate(names) if 'claw' not in name]
    require(len(names) == 14 and tuple(names[i] for i in columns) == _HINGES
            and set(names) - set(_HINGES) == _CLAWS, 'arm joint order')
    require(z['arm0'].shape == (14,) and z['arm_dq0'].shape == (12,), 'initial arm state')
    first = np.r_[z['arm0'][columns], z['arm_dq0']]
    if instrumented_domain(c):
        source = z['e2_arm_truth'][:-1]
        _agree(z['e2_arm_truth'][1:, :12], z['arm_measured'], 'measured arm positions')
        if c['dynamic']:
            _agree(z['e2_arm_truth'][1:, 12:], z['arm_log'][:, 0, columns], 'measured arm speeds')
    elif c.get('dynamic'):
        # Every post-step arm measurement belongs to the following motor tick.
        require(z['arm_log'].shape == (k, 3, 14) and z['arm_measured'].shape == (k, 12),
                'incomplete moving arm history')
        source = np.vstack((first, np.c_[z['arm_measured'], z['arm_log'][:, 0, columns]]))[:-1]
    else:
        # A fixed ideal mover writes again between the physics step and sampling.
        source = z['rl_arm_source']
    require(source.shape == (k, 24) and np.isfinite(source).all(), 'arm acquisition history')
    _agree(source[0], first, 'initial arm sample')
    _agree(z['rl_sensors'], np.c_[np.arange(k), clocks[:, 0], source[clocks[:, 2]]],
           'arm timestamps or delivered measurements')


def _delivery(z, c, stand):
    rows = z['rows']
    k = len(rows)-1
    require(k > 0 and rows.shape == (k+1, 59) and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(k+1)), 'physical sample clock')
    _agree(rows[:, 56:], commanded(c, k), 'operator request', 1.e-10)
    if instrumented_domain(c):
        _sensors(z, c, rows)
        clocks = z['sensor_timestamp'][:k]
    else:
        clocks = _common_clock(z, c, rows, stand)
    _arm(z, c, clocks)
    if c['robust']['mode'] == 'context' or 'rl_clock' in z:
        observed = z['rl_clock']
        require(observed.dtype.kind in 'iu' and np.array_equal(observed, clocks),
                'policy acquisition clocks')
    return clocks


def _support(z, c, item, role, ctx):
    """Bind all options to the original input and replay routing including the final sample."""
    from ..experiments.go2_lead_admission import admission
    from ..experiments.go2_robust_inventory import context_input
    from ..experiments.go2_robust_routes import CommandHistory

    expected = context_input(item, role, ctx.freeze, ctx.plan_hash, c['robust']['path'])
    del expected['evidence']  # registration() keeps these tags out of the worker case.
    require(digest(c) == digest(expected), 'changed fixed controller or intervention')
    rows = z['rows']
    if instrumented_domain(c):
        stamps = z['sensor_timestamp'][:, 0]
    else:
        stamps = np.maximum(0, np.arange(len(rows))-c.get('delay', 0))
    history = CommandHistory(admission(z['arm0'])[0])
    for k, (request, stamp) in enumerate(zip(rows[:, 56:], stamps, strict=True)):
        history.update(k, request, int(stamp))
    require(np.array_equal(z['route_log'], history.log), 'changed command history or routing')


def _trial(z, item, role, ctx, path, updates, stand):
    from .go2_robust_acceptance import verify_record
    c = parse(str(z['case']))
    require(c['path'] == 'D2' and c['name'] == item['id']+'--'+role
            and 'robust_targets' in z and 'robust_policy_raw' in z, 'missing D2 actor trace')
    verify_record(z, dict(role=role, case=c), item, ctx)
    require(z['rl_updates'].shape == () and z['rl_updates'].dtype.kind in 'iu'
            and int(z['rl_updates']) == updates, 'policy update count')
    condition = item['condition']
    if item['split'] == 'G':
        from ..experiments.go2_robust_integration import trial_input
        condition = trial_input(item, role)
    from ..support.go2_gen2_criteria import frozen_tail
    tail = frozen_tail(ctx.freeze, item)
    check_condition(condition, c, tail=tail)
    require(instrumented_domain(condition) == instrumented_domain(c)
            and condition.get('suite') == c.get('suite'), 'changed observation source')
    clocks = _delivery(z, c, stand)
    if c['robust']['mode'] == 'context':
        _support(z, c, item, role, ctx)
    k = len(clocks)
    writes, stages = z['write'], z['stages']
    require(k == ctx.scores[item['id'], role]['ticks'] and writes.shape == (k, 19)
            and np.isfinite(writes).all() and np.isin(writes[:, 1], (0, 1)).all()
            and stages.shape == (k+1,), 'motor trace length or mode')
    force_phase = np.where(z['rows'][:k, 56:].any(axis=1), 'walk', 'decel')
    require(np.array_equal(z['robust_phase'], np.where(writes[:, 1], stages[:k], force_phase)),
            'policy phase differs from actuator stage')
    gain = np.tile(c['physical']['leg_gain'], 3) if 'physical' in c else c.get('gain', 1.)
    motor_error = validate_output(z, dict(c, gain=gain))
    policy_error = replay(z, c, path, stand['feet'])
    ages = np.arange(k)[:, None] - clocks
    return dict(mode=c['robust']['mode'], ticks=k, max_age_ticks=ages.max(axis=0).tolist(),
                repeats=(np.diff(clocks, axis=0) == 0).sum(axis=0).tolist(),
                motor_error=motor_error, replay_error=policy_error)


def _scope(item, role):
    if item['group'] == 'R' or item['condition'].get('suite') == 'R':
        return 'directional'
    if item['split'] == 'D' and item['group'].startswith('manual_'):
        return 'manual_replay24'
    if item['split'] == 'G' and not item['group'].startswith('transfer'):
        return 'live_task' if item['group'] == 'auto' else 'pivot_replay10'
    if role not in ('candidate', 'off', *PHASES) and not role.startswith(('nominal-', 'dr-')):
        return 'comparator'
    return None


def sensor_replay(ctx):
    """Check all registered learned D2 roles. Missing evidence raises for INCOMPLETE."""
    frozen, files, checkpoints = ctx.freeze['files'], {}, {}
    ref = ctx.freeze['stand']
    with np.load(checked_path(ctx.root, ref, frozen[ref]), allow_pickle=False) as z:
        stand = {field: z[field] for field in ('body', 'rpy', 'feet')}
    require(stand['feet'].shape == (4, 3) and stand['body'].shape == stand['rpy'].shape == (3,)
            and all(np.isfinite(a).all() for a in stand.values()), 'Stand reference')
    files[ref] = frozen[ref]
    separate, counts, trials = Counter(), Counter(), []
    for item in ctx.plan['cases']:
        for role in item['roles']:
            owner = _scope(item, role)
            if owner:
                separate[owner] += 1
                continue
            slot = item['id'], role
            score = ctx.scores[slot]
            require(score['status'] in ('PASS', 'FAIL') and score['path'] not in files,
                    'missing or reused sensor trace '+str(slot))
            source = checked_path(ctx.root, score['path'], score['sha256'])
            require(source == ctx.paths[slot], 'substituted sensor trace '+str(slot))
            key = ctx.freeze['policies'][role]['checkpoint']
            if key not in checkpoints:
                model = checked_path(ctx.root, key, frozen[key])
                with np.load(model, allow_pickle=False) as z:
                    checkpoints[key] = model, int(z['updates'].item())
                files[key] = frozen[key]
            model, updates = checkpoints[key]
            with np.load(source, allow_pickle=False) as z:
                result = _trial(z, item, role, ctx, model, updates, stand)
            files[score['path']] = score['sha256']
            counts[item['split']] += 1
            trials.append(dict(id=slot[0], role=role, checkpoint=key, path=score['path'], **result))
    require(trials, 'no registered D2 actor logs')
    return Evidence(True, files, dict(stand=ref, recorded=dict(counts), separate=dict(separate),
                                     streams=['joints', 'loads', 'arm', 'imu'], trials=trials))
