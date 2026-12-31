"""Handover analysis cannot hide short, retained, indirect or mismatched runs."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_repair_transfer import aggregate, analyze, compare, load, pool, segments, stats, streak
from workbench.research.analysis.go2_repair_transfer_compare import changed, historical, profile_rows
from workbench.research.analysis.go2_repair_transfer_replay import first_output
from workbench.research.experiments.go2_repair_transfer import TIMES, schedule


def record(tmp_path, variant='repair', fault=False, indirect=False, corrupt=False):
    meta = dict(name='transfer-two-WQ-42-'+variant, profile='two', edges=[210, 310], n=410,
                seed=42, key='WQ', path=variant, tail=220)
    cmd = schedule(meta)[0]
    k = 435 if fault else 630
    rows = np.zeros((k+1, 59))
    rows[:, 0] = np.arange(k+1)
    rows[:, 56:59] = cmd[:k+1]
    heading = np.r_[0., np.cumsum(cmd[:k, 2]*.01)]
    rows[:, 6] = np.degrees(heading)
    mid = .5*(heading[:-1]+heading[1:])
    rows[1:, 1:3] = np.cumsum(np.column_stack((np.cos(mid), np.sin(mid)))*cmd[:k, :1]*.01, axis=0)
    rows[500:, 9] = 1
    rows[:, 10:14] = [10., 90., 100., 10.]
    phase = np.full(k+1, 'mpc', dtype='<U8')
    source = np.zeros((k, 7), dtype=int)
    source[:, 0] = 1
    if variant not in ('retained', 'mpc'):
        source[221:315, 0] = 2
        phase[222:316] = 'travel'
    if variant in ('retained', 'repair'):
        source[410:499, 0] = 3
    source[:, 1] = np.cumsum(source[:, 0] == 1)
    write = np.zeros((k, 19))
    write[:, 0] = 1
    write[315, 1] = int(indirect)
    write[315, 8] = 3.5
    if corrupt:
        write[315, 0] = 2
    times = np.zeros((k, len(TIMES)))
    times[:, :3] = [5., 1., 4.]
    times[315, 0] = 10.
    path = tmp_path/(meta['name']+'.npz')
    np.savez(path, case=json.dumps(meta), rows=rows, source=source, write=write,
             timing_names=TIMES, timing_ms=times, stage=np.where(np.arange(k+1) < 500, 'walk', 'stand'),
             phase=phase, infer=np.zeros(k), wait=np.zeros(k), fault='stop' if fault else '',
             reasons='[]', pins='test', arm0=[0.], extra_ms=np.full((k, 3), .5))
    return path


def test_control_deadline_wait_response_and_release_scored_separately(tmp_path):
    result, events, metrics = analyze(load(record(tmp_path)))
    assert result['motion_ok'] and result['tracking'] and not result['passed']
    assert result['first_mppi'] == result['first_over10'] == 1
    assert result['release_ticks'] == 89
    assert events[0]['wait_ms'] == 110 and events[1]['wait_ms'] == 50
    assert events[1]['response_ms'] == 50 and events[1]['jump_nm'] == 3.5
    assert events[1]['first_ms'] == 11. and events[1]['first_with_physics_ms'] == 15.
    assert events[1]['first_with_observer_ms'] == 16.5
    assert events[1]['control_overrun_streak'] == events[1]['physics_included_streak'] == 1
    assert events[1]['observer_included_streak'] == 630
    for row in metrics:
        if row['group'] == 'warm' and row['timer'] != 'instrumented':
            assert row['over10'] == 1


def test_fault_and_mismatched_state_are_never_compared_as_full_cases(tmp_path):
    a = load(record(tmp_path, 'mpc'))
    b = load(record(tmp_path, fault=True))
    result, _, _ = analyze(b)
    assert not result['complete'] and not result['home100'] and not result['passed']
    comparison = compare(a, b)
    assert comparison['comparable_motion'] and comparison['total_delta_ms'] is None
    b['rows'][133, 10] += 1.
    assert not compare(a, b)['comparable_motion']
    b['arm0'][0] = 1.
    assert not compare(a, b)['same_start']


def test_retained_is_separate_and_reentry_needs_two_torque_ticks(tmp_path):
    result, events, _ = analyze(load(record(tmp_path, 'retained')))
    assert result['switches'] == result['live'] == 0
    assert all(e['status'] == 'retained' for e in events)
    result, events, _ = analyze(load(record(tmp_path, indirect=True)))
    assert result['live'] == 1 and not result['motion_ok']
    assert events[1]['status'] == 'indirect' and events[1]['jump_nm'] is None
    with pytest.raises(ValueError):
        load(record(tmp_path, corrupt=True))


def test_disjoint_windows_cannot_make_a_false_streak():
    values = np.array([10., 10.01, 13., 12., 12., 11., 9.])
    selected = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    result = stats(values, selected)
    assert result['over10'] == 4 and result['longest_over10'] == 2
    assert streak(values, 2) == 5 and streak(values, 0) == 0


def independent(path):
    with np.load(path) as f:
        meta = json.loads(str(f['case']))
        values = {key: f[key] for key in ('source', 'rows', 'write', 'arm0', 'fault')}
    meta.update(boot=True, switch=[[210, [.8, 0., 0.]], [310, [.8, 0., .8]]])
    k = len(values['write'])
    values['rows'][140, 10] += .01
    values['source'][:] = [2, 0, -1, -1, -1, 0, 0]
    values['write'][465:, 1] = 1
    stages = np.full(k+1, 'cts', '<U12')
    stages[410:465] = 'zero'
    stages[465:489] = 'settle'
    stages[489:k] = 'hold'
    stages[k] = 'zero'
    return dict(values, case=json.dumps(meta), stages=stages, boot=True, attempts=[], solver_meta='{}',
            boundary=np.zeros(3), prep=np.zeros(5), ms=np.tile([1., 2., 4., 0., .5], (k, 1)),
            elapsed_ms=np.full(k, 3.1), timing=np.tile([.5, 0., .2, 2.], (k, 1)))


def test_whole_route_d2_is_released_without_a_spurious_initial_transfer(tmp_path):
    base = load(record(tmp_path, 'mixed'))
    path = record(tmp_path, 'D2')
    values = independent(path)
    np.savez(path, **values)
    a = load(path)
    assert a['control'][0] == 3.6 and a['tick'][0] == 7.6 and 'instrumented' not in a
    status, events, _ = analyze(a)
    assert status['independent_boot'] and status['home100'] and status['passed']
    assert status['switches'] == status['first_mppi'] == status['live'] == 0
    assert status['catch_tick'] == 55 and status['first_stand'] == status['first_ready'] == 90
    assert status['hold_effective_tick'] == 80
    assert all(e['status'] == 'solo' for e in events)
    pair = compare(base, a)
    assert pair['same_start'] and not pair['same_approach']
    assert pair['comparable'] and pair['scope'] == 'from_start'
    values['rows'][485, 9] = 1
    np.savez(path, **values)
    status = analyze(load(path))[0]
    assert status['revoked'] and not status['passed']


@pytest.mark.parametrize('field', ['source', 'boot', 'prep', 'attempts', 'boundary', 'timing',
                                   'elapsed_ms', 'solver_meta'])
def test_no_solverless_claim_without_clean_boot_and_timing(tmp_path, field):
    path = record(tmp_path, 'D2')
    values = independent(path)
    if field == 'boot':
        values[field] = False
    elif field == 'attempts':
        values[field] = ['solve']
    elif field == 'solver_meta':
        values[field] = '{"solver":true}'
    elif field == 'timing':
        values[field][0, 1] = 1.
    else:
        values[field][0] = 1
    np.savez(path, **values)
    with pytest.raises(ValueError):
        load(path)


def test_earlier_force_lookahead_is_not_a_measured_handover(tmp_path):
    a = load(record(tmp_path))
    a['source'][315:, 3] = 5
    a['source'][315:, 4] = 314
    a['write'][315:, 5] = 1
    result, _, _ = analyze(a)
    assert result['lookahead'] == 1 and result['return_without_fresh_solve'] == 1
    a['source'][315:, 4] = 315
    result, _, _ = analyze(a)
    assert result['return_without_fresh_solve'] == 0
    rows = pool({('two', 'WQ', 42, 'repair'): a})
    first = next(row for row in rows if row['timer'] == 'control' and row['group'] == 'first_mppi')
    assert first['ticks'] == first['over10'] == 1 and first['p50_ms'] == 11.


def test_physics_deadline_and_interrupted_motion_are_preserved_in_tables(tmp_path):
    a = load(record(tmp_path))
    a['control'][315] = 8.
    a['tick'][315] = 12.
    a['source'][315:, 3] = 5
    a['source'][315:, 4] = 315
    a['write'][315:, 5] = 1
    result, edges, _ = analyze(a)
    assert result['motion_ok'] and result['tracking'] and not result['passed']
    assert result['first_over10'] == 0 and result['first_deadline_tick'] == 315
    item = next(aggregate({('two', 'WQ', 42, 'repair'): a}, [result], edges))
    assert item['first_tick_over10'] == 1 and item['control_overrun_streak'] == 0
    assert item['MPPI_response_ms_count'] == 1 and item['MPPI_wait_ms_median'] == 50
    assert item['unique_records'] == item['cases'] == 1
    a['k'] = 290
    windows = list(segments(a))
    assert [s['complete'] for s in windows] == [True, False, False]
    assert windows[-1]['tracked'] is False


def test_historical_replay_requires_physical_and_policy_equivalence(tmp_path):
    a, b = load(record(tmp_path, 'mixed')), load(record(tmp_path, 'catch'))
    pins = {'/opt/config.yaml': 'cfg', '/trial/robot.physics.urdf': 'rig', '/trial/diagonal_cts.pt': 'cts'}
    a['pins'] = b['pins'] = json.dumps(pins)
    assert historical(a, b)['exact']
    b['rows'][531, 9] = 0.
    assert not historical(a, b)['exact'] and 'home100' in changed(a, b)['lost']
    b['pins'] = json.dumps(dict(pins, **{'/trial/diagonal_cts.pt': 'other'}))
    assert not historical(a, b)['config_model_actor']


def test_paired_profile_rejects_faster_but_different_actuation(tmp_path):
    trials = {}
    messages = []
    for path in ('catch', 'prepared'):
        a = load(record(tmp_path, path))
        a.update(stand=np.ones(12), mu=np.ones(4), history=np.zeros((630, 9)),
                 packet_error=np.zeros((630, 8)), finish=np.full(630, ''))
        name = a['case']['name']
        trials[name] = a
        messages.append('TRANSFER_PROFILE '+json.dumps(dict(name=name,
            solver_resets=[315] if path == 'prepared' else [], static_reuse=[], sample_reuse=[],
            first={315: {'_sample': 1.}})))
    log = tmp_path/'profile.log'
    log.write_text('\n'.join(messages))
    pairs = profile_rows(trials, log)
    assert len(pairs) == 2 and sum(e['reset_reuse'] for e in pairs) == 1
    a['write'][315, 7] += 1.e-8
    with pytest.raises(ValueError, match='diverge'):
        profile_rows(trials, log)


@pytest.mark.parametrize('scenario', ['cancel', 'expiry', 'failure'])
def test_stress_protocol_is_separate_from_the_original_regression(tmp_path, scenario):
    a = load(record(tmp_path))
    a['case']['profile'] = scenario
    a['injected'] = -1
    if scenario == 'cancel':
        a['case']['edges'] = [210, 215, 225, 310]
        a['owner'][221:234] = 1
        a['change'] = np.diff(a['owner'], prepend=1) != 0
    elif scenario == 'expiry':
        a['case'].update(n=264, edges=[210])
        a['k'] = 484
        a['owner'][264:395] = 3
        a['owner'][395:] = 1
        a['stage'][395:] = 'stand'
        a['rows'][366:, 9] = 1
    else:
        a['k'] = 316
        a['complete'] = False
        a['injected'] = 315
        a['fault'] = 'injected nonfinite trajectory'
        a['write'][315, [1, 5]] = 1
        a['source'][315, 4] = -1
        a['source'][315, 6] = 1
        a['stage'][316] = 'fault'
    k = a['k']
    for key in ('change', 'source', 'write', 'owner', 'infer', 'v', 'tick', 'control', 'instrumented', 'wait'):
        a[key] = a[key][:k]
    a['t'] = {key: val[:k] for key, val in a['t'].items()}
    a['rows'] = a['rows'][:k+1]
    a['stage'] = a['stage'][:k+1]
    a['u'] = schedule(a['case'])[0]
    a['history'] = np.zeros((k, 9))
    a['packet_error'] = np.zeros((k, 8))
    if scenario == 'expiry':
        a['history'][264:, 6] = 1
        a['history'][264, 5] = 51
    if scenario == 'failure':
        a['history'][315, 4] = 1
    result = analyze(a)[0]
    assert result['protocol_ok'] and result['diagnostic_ok'] and not result['passed']
    if scenario == 'cancel':
        a['wait'][219] = 9
    elif scenario == 'expiry':
        a['owner'][265] = 2
    else:
        a['source'][315, 4] = 312
    assert not analyze(a)[0]['diagnostic_ok']


@pytest.mark.parametrize('priming, expected', [(9, 5), (10, 6)])
def test_replay_distinguishes_priming_from_first_issued_action(tmp_path, priming, expected):
    from elesim_sim.robot.go2.home_gait.transfer import MovingTransfer
    a = load(record(tmp_path))
    a['wait'][221-priming:221] = np.arange(1, priming+1)
    commands = []

    def predict(gait, sample, command, right):
        assert not right and sample.dq.dtype == np.float32
        commands.append(command[0, 0])
        gait.cts = sample.q

    result = first_output(a, predict, None, MovingTransfer, np.arange(12), np.float32)
    assert result == (221, 0.)
    assert commands == [.8]*expected + [.8*1.09]


def test_auxiliary_reach_wrapper_can_only_add_known_dependency_pins(tmp_path):
    a = load(record(tmp_path, 'mixed'))
    b = load(record(tmp_path, 'reach'))
    pins = {f'/trial/{name}': 'same' for name in ('robot.physics.urdf', 'go2_repair_transfer.py',
        'go2_repair_transfer_control.py', 'config.yaml', 'diagonal_cts.pt', 'pympc_controller.py')}
    a['pins'] = json.dumps(pins)
    pins['/trial/go2_repair_transfer_reach.py'] = 'new'
    b['pins'] = json.dumps(pins)
    assert compare(a, b)['same_start']
    pins['/trial/unknown.py'] = 'changed'
    b['pins'] = json.dumps(pins)
    assert not compare(a, b)['same_start']
    del pins['/trial/unknown.py']
    pins['/trial/config.yaml'] = 'other'
    b['pins'] = json.dumps(pins)
    assert not compare(a, b)['same_start']


def test_loss_and_missing_home_are_absolute_ticks(tmp_path):
    a = load(record(tmp_path))
    assert analyze(a)[0]['first_stand_loss_tick'] is None
    a['rows'][525, 9] = 0.
    a['rows'][535, 9] = 0.
    row = analyze(a)[0]
    assert row['first_stand_loss_tick'] == 525
    assert row['first_home_miss_tick'] == 535


def test_packet_profiles_bind_single_control_read_to_actual_return(tmp_path):
    trials, messages = {}, []
    for path in ('prepared', 'packet'):
        a = load(record(tmp_path, path))
        a.update(stand=np.ones(12), mu=np.ones(4), history=np.zeros((630, 9)),
                 packet_error=np.zeros((630, 8)), finish=np.full(630, ''))
        name = a['case']['name']
        trials[name] = a
        messages.append('TRANSFER_PROFILE '+json.dumps(dict(name=name, solver_resets=[315],
            static_reuse=[315], sample_reuse=[315], first={315: {'prediction_actual': .2}})))
        messages.append('TRANSFER_PACKET '+json.dumps(dict(name=name, ready_ms=2.,
            hits=[315] if path == 'packet' else [], first={315: [1, 1, 2]})))
    log = tmp_path/'profile.log'
    log.write_text('\n'.join(messages))
    rows = profile_rows(trials, log)
    assert [row['command_preview_reused'] for row in rows] == [1, 0]
    assert all(row['packet_reads'] == 1 for row in rows)
    messages[-1] = messages[-1].replace('[1, 1, 2]', '[2, 1, 2]')
    log.write_text('\n'.join(messages))
    with pytest.raises(ValueError, match='one control snapshot'):
        profile_rows(trials, log)


def test_paired_cost_omits_faulted_release_from_the_wall_time_comparison(tmp_path):
    from workbench.research.analysis.go2_repair_transfer_compare import paired_windows
    trials = {}
    for path in ('mixed', 'catch'):
        for seed in (42, 43):
            trial = load(record(tmp_path, path, fault=path == 'mixed' and seed == 42))
            trial['case']['seed'] = seed
            trial['wall'] = 7.2
            trials[path, seed] = trial
    rows = list(paired_windows(trials))
    assert len(rows) == 2*3*5
    for row in rows:
        assert row['same_schedules'] == 2
        assert row['paired'] == (1 if row['phase'] in ('release', 'total') else 2)
        assert row['ticks'] == dict(cold=2, warm=818, moving=820, release=220, total=630)[row['phase']]
        if row['phase'] == 'total':
            assert row['wall_s'] == 7.2


def test_solverless_command_rows_cover_each_physical_window_and_no_fake_transition(tmp_path):
    path = record(tmp_path, 'D2')
    values = independent(path)
    values['timing'][1::2, 0] = 0.
    values['cycle_ms'] = np.full(630, 8.3)
    np.savez(path, **values)
    a = load(path)
    status, events, _ = analyze(a)
    assert status['passed'] and not status['switches']
    assert all(e['response_ms'] == 50 and e['request_tick_ms'] == 7.6
               and e['first_active_actor_delay_ms'] == 0 for e in events)
    assert events[0]['yaw_at_100ms'] == 0.
    assert events[1]['yaw_at_250ms'] == pytest.approx(.8)
    assert events[1]['angle_500ms_deg'] == pytest.approx(np.rad2deg(.4))
    assert events[1]['vx_at_50ms'] == pytest.approx(.8)
    values['cycle_ms'][300] = 7.5
    np.savez(path, **values)
    with pytest.raises(ValueError, match='cycle clock'):
        load(path)


def test_declared_d2_handover_schedule_preserves_all_commands():
    from workbench.research.analysis.go2_compound_score import commanded
    from workbench.research.experiments.go2_repair_evaluation import handover
    inputs = list(handover())
    assert len(inputs) == 12 and sum(len(s['edges']) for s in inputs) == 32
    for case in inputs:
        cmd, _ = schedule(case)
        assert case['film'] and case['path'] == 'D2' and case['tail'] == 220
        np.testing.assert_array_equal(cmd, commanded(case, case['n']+case['tail']))


def test_audit_equivalence_requires_the_pinned_text_and_identical_dependencies(tmp_path):
    from hashlib import sha256
    from workbench.research.analysis.go2_repair_transfer import audit_source
    records = []
    for i, (global_value, body, trial) in enumerate(((1, 'x', 0), (1, 'x', 1), (2, 'x', 1), (1, 'y', 1))):
        file = tmp_path/f'stage{i}/src/go2_compound_trial.py'
        file.parent.mkdir(parents=True)
        file.write_text(f'from time import time\nx={global_value}\n'
                        f'class Audit:\n    def record(self): return {body}\n'
                        f'def run(): return {trial}\nraise RuntimeError("never run")\n')
        records.append(audit_source(tmp_path, sha256(file.read_bytes()).hexdigest()))
    assert records[0] == records[1] and len(set(records)) == 3
    assert audit_source(tmp_path, 'unmatched') is None


def test_recovery_forecast_is_diagnostic_and_uses_previous_swing_clock(tmp_path):
    from workbench.research.analysis.go2_repair_transfer_compare import first_impulse
    trial = load(record(tmp_path))
    trial['rows'][318, [5, 18]] = [2.61, np.deg2rad(45.5)]
    trial['rows'][319, 7] = 1.
    rows = list(first_impulse(trial))
    assert rows[0]['return_tick'] == 315 and rows[0]['nominal_pitch_deg'] is None
    assert rows[3]['nominal_pitch_deg'] == pytest.approx(14.52, abs=.02) and rows[3]['recovery_next']
    assert all(r['nominal_pitch_deg'] is None for r in rows[4:])
