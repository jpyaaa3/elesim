"""Synthetic sensor packets and a hand-specified launch correction, without a plant."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance as gate
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.research.analysis import go2_robust_acceptance_sensors as audit
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_repair_evaluation import controller
from workbench.research.experiments.go2_robust_routes import fixed_support
from workbench.tests.research.analysis.test_go2_robust_acceptance_domain import sensor_stream


def _arm_record():
    return dict(arm_joint_names=np.array([*audit._HINGES, *sorted(audit._CLAWS)]),
                arm0=np.zeros(14), arm_dq0=np.zeros(12))


def _fixture(root, change=lambda z: None, *, role='candidate'):
    # A four-tick prefix with an early stop. Motion failure still needs a
    # complete observation and motor audit for every tick actually written.
    k = 4
    stand = root/'stand.npz'
    np.savez(stand, feet=np.zeros((4, 3)), body=np.array([0., 0., .3]), rpy=np.zeros(3))
    model = root/'policy.npz'
    w = np.zeros(context.SHAPE)
    w[0, 0] = 1.
    sha = context.save(model, w, np.zeros_like(w), updates=1)
    pins = {model.name: sha, stand.name: reg.fingerprint(stand)}
    policy = dict(checkpoint=model.name, files=[model.name], id=reg.policy_id(pins, [model.name]))
    condition = dict(key='WQ', n=350, delay=2, domain='P4', gyro_sigma=0.)
    item = dict(id='prefix', split='select' if role != 'candidate' else 'C_old', group='P',
                condition=condition, roles=[role])
    frozen = dict(files=pins, stand=stand.name, policies={role: policy})
    ctx = gate.Context(root, dict(cases=[item]), frozen, 'a'*64, 'b'*64)
    spec = dict(mode='context', path='/trial/plans/policy.npz', sha256=sha)
    c = fixed_support(controller(dict(condition, name='prefix--'+role, boot=True, tail=220), 'D2'))
    c['robust'] = spec
    if role == 'off':
        c['ablate'] = role
    rows = np.zeros((k+1, 59))
    rows[:, 0] = np.arange(k+1)
    rows[:, 56:] = [.8, 0., .8]
    stamps = np.maximum(0, np.arange(k)-2)
    writes = np.zeros((k, 19))
    writes[:, 0] = 1.
    targets = np.zeros((k, 50))
    targets[:, 0] = np.arange(k)
    raw = np.zeros((k, 12))
    raw[2:, 9] = -.01
    if role != 'off':
        targets[2:, [11, 23, 47]] = -.01
        writes[2:, 12] = -.2
    choices = np.full((2, 7), -1, int)
    choices[1, 0] = 0
    features = np.zeros(len(context.FEATURES))
    features[[0, 1, 4, 17, 22, 23, 24]] = 1.
    features[[8, 9]] = -1.
    # Non-Home initial arm, fresh two-tick delay first detected at tick 2.
    routes = np.array([[i, max(0, i-2), 1, 0, int(i >= 2), 1.1, 1.1, 1.0552419142088323]
                       for i in range(k+1)])
    z = dict(**_arm_record(), case=json.dumps(c), case_id=item['id'], role=role,
             landing_log=np.empty((0, 11)), route_log=routes,
             plan_hash=ctx.plan_hash, freeze=policy['id'], policy_sha256=sha,
             rl_checkpoint=sha, rl_updates=1, rows=rows, fault='fixture', write=writes,
             rl_index=choices, rl_options=np.r_[2, 0, 1., 1., 1., 0., 0., features][None],
             stages=np.full(k+1, 'cts'), robust_phase=np.full(k, 'walk'),
             robust_feedback=np.c_[rows[:-1, 56:], np.zeros((k, 49))],
             robust_targets=targets, robust_policy_raw=raw, domain_ticks=k+1,
             domain_sensed=np.zeros((k+1, 52)), rl_arm_source=np.zeros((k, 24)),
             rl_sensors=np.c_[np.arange(k), stamps, np.zeros((k, 24))],
             rl_clock=np.repeat(stamps[:, None], 4, axis=1))
    change(z)
    file = root/(c['name']+'.npz')
    np.savez(file, **z)
    ctx.paths[item['id'], role] = file
    ctx.scores[item['id'], role] = dict(status='FAIL', ticks=k, path=file.name,
                                         sha256=reg.fingerprint(file))
    return ctx


@pytest.mark.parametrize('role', ['candidate', 'nominal-1216201', 'dr-1216202', 'off'])
def test_replay_and_motor_pd_are_independent_of_motion_verdict(tmp_path, role):
    ctx = _fixture(tmp_path, role=role)
    result = audit.sensor_replay(ctx)
    assert result.passed and result.files == {**ctx.freeze['files'],
        **{s['path']: s['sha256'] for s in ctx.scores.values()}}
    trial, = result.measurements['trials']
    assert trial['role'] == role and trial['ticks'] == 4
    assert trial['replay_error'] == trial['motor_error'] == 0.
    assert trial['max_age_ticks'] == [2, 2, 2, 2]
    reg.digest(result.measurements)


@pytest.mark.parametrize('change', [
    lambda z: z.pop('rl_arm_source'),
    lambda z: z.pop('rl_clock'),
    lambda z: z.update(rl_clock=z['rl_clock'].astype(float)),
    lambda z: z.update(rl_updates=2),
    lambda z: z.update(rl_checkpoint='0'*64),
    lambda z: z.update(robust_phase=np.full(4, 'decel')),
    lambda z: z['rl_clock'].__setitem__((3, 1), 2),
    lambda z: z['rl_sensors'].__setitem__((3, 1), 3),
    lambda z: z['rl_arm_source'].__setitem__((1, 14), 1.),
    lambda z: z['rl_options'].__setitem__((0, 3), 1.1),
    lambda z: z['rows'].__setitem__((1, 14), .01),
    lambda z: z['robust_policy_raw'].__setitem__((2, 9), 0.),
    lambda z: z['write'].__setitem__((3, 12), 0.),
    lambda z: z['route_log'].__setitem__((4, 4), 0.),
    lambda z: z.pop('landing_log'),
    lambda z: z.update(case=json.dumps(dict(json.loads(z['case']), mirror_slow=False))),
    lambda z: z.update(case=json.dumps(dict(json.loads(z['case']), reverse_stop={'power': 3.}))),
    lambda z: z.update(case=json.dumps(dict(json.loads(z['case']), joint_response={}))),
    lambda z: z.update(case=json.dumps(dict(json.loads(z['case']), event_stop={}))),
    lambda z: z.update(case=json.dumps(dict(json.loads(z['case']), observation_lead='admit'))),
])
def test_incomplete_sensor_or_motor_proof(tmp_path, change):
    ctx = _fixture(tmp_path, change)
    assert gate._attempt(audit.sensor_replay, ctx)['status'] == 'INCOMPLETE'


@pytest.mark.parametrize('missing', ['policy.npz', 'stand.npz', 'prefix--candidate.npz', 'role'])
def test_cannot_skip_registered_log_or_substitute_artifact(tmp_path, missing):
    ctx = _fixture(tmp_path)
    if missing == 'role':
        ctx.plan['cases'][0]['roles'].append('off')
    else:
        (tmp_path/missing).write_bytes(b'changed fixture')
    assert gate._attempt(audit.sensor_replay, ctx)['status'] == 'INCOMPLETE'


def test_independent_imu_and_joint_clocks_are_reconstructed_from_raw_samples():
    z, c, rows = sensor_stream()
    c.update(key='WQ', dynamic=False, robust=dict(mode='context'))
    rows[:, 56:] = [.8, 0., .8]
    z['robust_feedback'][:, :3] = rows[:-1, 56:]
    truth = z['e2_arm_truth']
    z.update(**_arm_record(), rows=rows, arm_measured=truth[1:, :12],
             rl_clock=z['sensor_timestamp'][:-1].copy())
    z['arm0'][:12] = truth[0, :12]
    z['arm_dq0'][:] = truth[0, 12:]
    clocks = audit._delivery(z, c, {})
    assert (clocks[:, 0] != clocks[:, 3]).any()
    z['rl_clock'][:, 3] = clocks[:, 0]
    with pytest.raises(ValueError, match='policy acquisition'):
        audit._delivery(z, c, {})
    z['sensor_timestamp'][:-1] = z['rl_clock']
    with pytest.raises(ValueError, match='capture timestamp'):
        audit._delivery(z, c, {})


def test_moving_arm_uses_post_step_measurements_at_the_delayed_tick():
    data, _, rows = sensor_stream()
    rows[:, 56:] = [.8, 0., .8]
    c = dict(key='WQ', delay=2, dynamic=True, gyro_sigma=.006, noise_seed=123,
             domain='X2', robust=dict(mode='context'))
    ticks = np.arange(len(rows))
    stamp = np.maximum(0, ticks-2)
    source = data['e2_arm_truth']
    sensed = np.c_[rows[:, 1:4], np.deg2rad(rows[:, 4:7]), rows[:, 10:56]][stamp]
    sensed[:, 13:16] += data['domain_gyro_noise']
    feedback = np.c_[rows[:, 56:], sensed[:, 3:6], sensed[:, 10:16], sensed[:, 6:10], sensed[:, 16:]]
    z = dict(**_arm_record(), rows=rows, arm_measured=source[1:, :12],
             arm_log=np.zeros((len(rows)-1, 3, 14)), rl_clock=np.repeat(stamp[:-1, None], 4, 1),
             domain_sensed=sensed, domain_gyro_noise=data['domain_gyro_noise'], domain_ticks=len(rows),
             rl_sensors=np.c_[ticks, stamp, source[stamp]][:-1], robust_feedback=feedback[:-1])
    z['arm0'][:12] = source[0, :12]
    z['arm_dq0'][:] = source[0, 12:]
    z['arm_log'][:, 0, :12] = source[1:, 12:]
    audit._delivery(z, c, {})
    z['arm_log'][0, 0, 2] += 1.
    with pytest.raises(ValueError, match='arm timestamps'):
        audit._delivery(z, c, {})


def test_terrain_reconstructs_contact_height_instead_of_using_safety_height():
    stand = dict(body=np.array([0., 0., .3]), rpy=np.zeros(3),
                 feet=np.tile([0., 0., -.278], (4, 1)))
    rows = np.zeros((3, 59))
    rows[:, 3] = .3
    rows[:, 46:56:3] = .022
    rows[:2, 10:14] = 40.
    world = np.concatenate((rows[:, None, 1:4], rows[:, 44:56].reshape(-1, 4, 3)), axis=1)
    world[:, :, 2] += np.array([0., .03, .05])[:, None]
    z = dict(terrain_world=world, terrain_neutral=np.full(4, .022),
             terrain_estimate=np.array([0., .03, .03]))
    feet = audit._terrain_feet(z, rows, stand)
    np.testing.assert_allclose(feet[:, 2], [.022, .022, .042])
    z['terrain_estimate'][2] = .05
    with pytest.raises(ValueError, match='contact height'):
        audit._terrain_feet(z, rows, stand)


def test_only_compound_policy_slots_participate_in_sensor_replay(tmp_path):
    ctx = _fixture(tmp_path)
    for split, group in [('C_old', 'R'), ('D', 'manual_old'), ('G', 'pivot_new'), ('G', 'auto')]:
        ctx.plan['cases'].append(dict(id=group, split=split, group=group, condition={}, roles=['candidate']))
    result = audit.sensor_replay(ctx)
    assert result.measurements['separate'] == dict(directional=1, manual_replay24=1,
                                                    pivot_replay10=1, live_task=1)
    ctx.plan['cases'].append(dict(id='transfer', split='G', group='transfer', condition={},
                                  roles=['candidate']))
    assert gate._attempt(audit.sensor_replay, ctx)['status'] == 'INCOMPLETE'
