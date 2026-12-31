"""Regression entry checks for the repaired Home research path."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_repair_home as home
from workbench.research.experiments.go2_repair_home_landing import (
    DiagonalTransfer, LoadTransfer, capture_horizon, close_footprint, footprint_angle,
    leg_jacobians, pressure_reactions,
)
from workbench.research.experiments.go2_repair_home_plan import HomeDesign, paired_plans
from workbench.research.analysis.go2_repair_home import _first_breach, _shift, primary_pass
from workbench.research.analysis.go2_repair_home_report import _comparable


def test_primary_score_keeps_planted_and_brake_distinct_from_composite_pass():
    result = {"pass": None, "completed": True, "support_ok": True, "brake_pass": False}
    assert primary_pass(dict(result, key="PA"))
    assert not primary_pass(dict(result, key="W"))
    assert primary_pass(dict(result, key="WA")) is None
    assert not primary_pass(dict(result, key="PD", completed=False))


def test_translation_cannot_undo_reversed_template_preferences():
    from workbench.research.experiments.go2_repair_home_offset import translation_bound
    reference = np.array([[0.],[1.],[2.],[3.]])
    observed = np.array([[2.],[1.],[0.],[3.]])
    bound,edges = translation_bound(observed,reference)
    assert bound == 2 and len(edges) == 3
    assert translation_bound(reference+5.,reference) == (4,{})


def test_removing_an_observed_offset_direction_is_pair_order_invariant():
    from workbench.research.experiments.go2_repair_home_offset import dominant_offset, nearest
    reference = np.array([[0.,0.],[1.,9.],[2.,4.]],dtype=np.float32)
    observed = reference+np.array([[0.,9.],[0.,-7.],[0.,-1.]],dtype=np.float32)
    axis, fraction = dominant_offset(observed,reference)
    assert fraction == pytest.approx(1.)
    other,_ = dominant_offset(observed[::-1],reference[::-1])
    np.testing.assert_allclose(axis,other)
    assert not np.array_equal(nearest(observed,reference),np.arange(3))
    np.testing.assert_array_equal(nearest(observed,reference,axis),np.arange(3))
    with pytest.raises(ValueError):
        nearest(observed,reference,axis*2.)


def test_shared_landing_translates_the_free_pair_without_diluting_its_angle():
    from workbench.research.experiments.go2_repair_home_landing import share_landing
    rotation = np.array([[0.,0.],[.006,.008],[-.006,-.008],[0.,0.]])
    free = np.array([False,True,True,False])
    direction = np.array([.8,.6])
    actual = share_landing(rotation,direction,.040,free)
    np.testing.assert_array_equal(actual[~free],0.)
    assert np.linalg.norm(actual,axis=1).max() == pytest.approx(.016)
    np.testing.assert_allclose(actual[1]-actual[2],rotation[1]-rotation[2])
    np.testing.assert_allclose(share_landing(rotation,direction,-.040,free),rotation)


def test_repair_home_summary_keeps_missing_trials_visible(tmp_path):
    from workbench.research.analysis.go2_repair_home_report import pair_records, _write
    cases = [dict(key='W',suite='R',path=p,r_group='brake140',name=f'full-R-{p}-W-000')
             for p in ('RHome','RFixed')]
    pairs, runs, retry, mirror = pair_records(cases,tmp_path,tmp_path)
    assert pairs[0]['decision'] == 'unknown'
    _write(tmp_path,pairs,runs,retry,mirror,candidate_root=tmp_path)
    quality = (tmp_path/'quality.csv').read_text().splitlines()
    assert len(quality) == 3 and quality[2].startswith('brake140,W,candidate,1,0,0,0,1,')


def test_novel_friction_effect_requires_measured_response_and_same_control(tmp_path):
    from workbench.research.analysis.go2_repair_home_report import domain_effect
    original = dict(name="full-R-RFixed-Q-003",path="RFixed",key="Q",r_home=True)
    new = dict(original,name="novel-R-RFixed-Q-000",condition="N-R-Q",mu=.983)
    data = np.zeros((3,59))
    mu = np.full(4,.8)
    for case in (original,new):
        np.savez(tmp_path/case["name"],mu=mu*case.get("mu",1.),rows=data)
    def compare():
        return domain_effect([new],[original],tmp_path,tmp_path)[0]
    assert compare()["friction_applied"] and not compare()["observed"]
    data[2,13] += 8.
    np.savez(tmp_path/new["name"],mu=mu*new["mu"],rows=data)
    row = compare()
    assert row["observed"] and row["first_difference"] == 2 and row["peak_delta_load_n"] == 8.
    new.update(r_home=False)
    with pytest.raises(ValueError):
        compare()


def test_manual_transition_cost_begins_on_motor_transfer_and_resets_solver_counts():
    from workbench.research.analysis.go2_repair_home_manual import transition_stats
    z = dict(source=np.zeros((11,7)),timing_ms=np.zeros((11,9)),write=np.zeros((11,19)))
    z['source'][:,0] = [1,2,2,1,1,1,2,2,2,1,1]
    z['source'][:,4] = -1
    z['source'][10,4] = 7
    z['timing_ms'][:,0] = np.arange(11)
    z['timing_ms'][:,1:3] = [1,2]
    z['write'][:,5] = np.arange(1,12)
    result = transition_stats(z,4,8,11)
    assert result['submit_count'] == 7 and result['previous_solution_ticks'] == 1
    assert result['entry_motor_tick'] == 6 and result['entry_motor_s'] == .02
    assert result['return_motor_tick'] == 9 and result['return_motor_s'] == .01
    assert result['entry_ctrl_ms'] == 7 and result['return_step_ms'] == 12
    assert result['owner_changes'] == 2 and result['brake_ctrl_ms'] == 9


def test_manual_comparison_charges_preparation_and_checks_both_handover_requests():
    from workbench.research.analysis.go2_repair_home_manual_report import _compare, costs
    trial = dict(case=dict(profile='chain',seed=1,segments=[['WD',350],['WA',350]],
                           novel=True,film=True,mu=1.),
                 rows=np.ones((4,59)),write=np.ones((3,19)),source=np.ones((3,7)),fault='',
                 requests='[[0,"WD"]]',timing_ms=np.ones((3,9)),wall=.1,prepare_ms='{"total":30}')
    for key in ('phase','stage','mode','arm0','stand','mu','r_ref_body','r_ref_rpy',
                'r_ref_joints','r_ref_feet'):
        trial[key] = np.zeros(4)
    assert costs(trial)['first_with_prepare_ms'] == 33.
    assert costs(trial)['total_with_prepare_ms'] == 39.
    assert _compare(trial,trial)['identical']
    new = dict(trial, requests='[[0,"WD"],[350,"Stand"]]')
    assert not _compare(trial,new)['timed']
    assert not _compare(trial,dict(trial,fault='halt'))['timed']
    assert not _compare(trial,dict(trial,arm0=np.ones(4)))['same_start']
    command = trial['write'].copy()
    command[1,-1] *= 2
    delta = _compare(trial,dict(trial,write=command))
    assert not delta['identical'] and delta['write_first_change'] == 1


def test_rear_receipt_is_mirrored_and_does_not_lower_a_loaded_foot():
    from workbench.research.experiments.go2_repair_home_receive import RearReceipt
    q = np.repeat([[0.]*4+[.8]*4+[-1.6]*4], 3, axis=0)
    load = np.array([[90.,0.,0.,90.], [0.,90.,90.,0.], [0.,0.,90.,90.]])
    feet = np.zeros((3,4,3))
    feet[[0,1,2],[2,3,2],2] = .16
    body = np.zeros((3,7))
    body[:,3] = 1.
    control = RearReceipt(80.,3)
    previous = control.adjust(np.full(3,.20), q, feet, load, body)
    assert not previous.any()
    for t in range(28,48):
        delta = control.adjust(np.full(3,.01*t), q, feet, load, body)
        assert abs(delta-previous).max() <= .03300001
        previous = delta
    assert abs(delta[0,2::4]).max() > .1
    assert not np.delete(delta[0], [2,6,10]).any()
    np.testing.assert_allclose(delta[0,2::4]*[-1,1,1],delta[1,3::4])
    assert not delta[2].any()
    load[:,:] = 80.
    for t in range(48,58):
        delta = control.adjust(np.full(3,.01*t), q, feet, load, body)
    assert not delta.any()
    load[0,2] = 0.
    assert not control.adjust(np.full(3,.59), q, feet, load, body).any()


def test_batch_stance_feedback_keeps_the_native_contact_mask_separate(monkeypatch, tmp_path):
    import sys
    from workbench.research.experiments import go2_repair_home_support_batch as batch

    class NativeStance:
        direction = 1.
        ref = {"kp":50.}

        def goals(self, age, q, dq, demand, feet, load, body):
            self.contact = load > 1.
            return q,np.ones(len(q),bool),np.zeros(len(q),bool)

    def replay(plant,trials,cls):
        stance = cls()
        q = np.zeros((1,12))
        body = np.array([[0.,0.,.35,1.,0.,0.,0.]])
        for t in range(40,50):
            stance.goals(np.array([.01*t]),q,q,q,np.zeros((1,4,3)),np.array([[20.,0.,0.,0.]]),body)
            np.testing.assert_array_equal(stance.contact,[[True,False,False,False]])
        return np.zeros((8,221,59)),np.zeros((8,220,12))

    # No Genesis or robot imports are needed to reproduce a field collision.
    go = SimpleNamespace(__path__=[])
    robot = SimpleNamespace(go2=go)
    fake = {
        'elesim_sim':SimpleNamespace(robot=robot), 'elesim_sim.robot':robot, 'elesim_sim.robot.go2':go,
        'elesim_sim.robot.go2.home_gait.diagonal':SimpleNamespace(predict=None),
        'elesim_sim.robot.go2.home_gait.straight_stand':SimpleNamespace(StandTrajectory=NativeStance),
        'go2_flat_ab':SimpleNamespace(load_app_config=lambda *a,**kw:None),
        'go2_compound_batch':SimpleNamespace(Plant=lambda *a:SimpleNamespace(attempts=0)),
    }
    for name,value in fake.items():
        monkeypatch.setitem(sys.modules,name,value)
    monkeypatch.setattr(batch,'_read', lambda root,key: dict(name=key,begin=20,rows=np.zeros((221,59)),
                                                           targets=np.zeros((200,12))))
    monkeypatch.setattr(batch,'replay',replay)
    batch.run(tmp_path)
    batch.run(tmp_path,assist=True)
    assert len(list(tmp_path.glob('*.npz'))) == 5


def test_rear_receipt_veto_uses_time_to_unwind_ik_before_hard_attitude_limit():
    from scipy.spatial.transform import Rotation
    from workbench.research.experiments.go2_repair_home_receive import RearReceipt
    c = RearReceipt(40,3,predict_tilt=True)
    state = np.zeros((3,10))
    state[:,3:7] = Rotation.from_euler('x',[.10,.10,-.10]).as_quat()[:,[3,0,1,2]]
    c.check_tilt(state)
    assert not c.veto.any()
    c.offset[[0,2],10] = .22
    state[:,3:7] = Rotation.from_euler('x',[.123,.123,-.123]).as_quat()[:,[3,0,1,2]]
    c.check_tilt(state)
    # All measured angles were below 0.22. Only the active extensions need
    # four more correction ticks and one observation before the leg recovers.
    np.testing.assert_array_equal(c.veto,[True,False,True])


def test_previous_action_handles_half_ticks_and_does_not_alias_source():
    actions = np.arange(3*2*12).reshape(3, 2, 12)
    for i, source, half in ((0, 1, 1), (1, 1, 0), (1, 2, 1), (3, 2, 0)):
        last = home.previous_action(actions, source, i, half)
        np.testing.assert_array_equal(last, actions[i - 1 + half, source - 1])
        assert not np.shares_memory(last, actions)
    for i, source, half in ((0, 1, 0), (1, 3, 0), (1, 2, 2), (3, 1, 1)):
        with pytest.raises(ValueError):
            home.previous_action(actions, source, i, half)


def test_handover_preserves_cts_demand_when_feasible():
    q = np.linspace(-1, 1, 12)[None, :]
    dq = np.linspace(1, -2, 12)[None, :]
    goal = q + np.sin(3*q)*.15
    bounds = np.array([[-2]*12, [2]*12])
    entry = home.inherited_pose(q, dq, goal[0], bounds)
    np.testing.assert_allclose(50*(entry - q)-.79*dq, 20*(goal-q)-.5*dq, atol=1e-12)
    np.testing.assert_array_equal(home.inherited_pose(q, dq, goal+20, bounds), bounds[1:])
    with pytest.raises(ValueError):
        home.inherited_pose(q, dq, goal*np.nan, bounds)


def test_candidates_preserve_archived_protocol_and_keep_original_separate():
    if not (Path(__file__).parents[3]/"evidence/generated/stand-return/forward-gold-test/scores.csv").is_file():
        pytest.skip("archived evidence is optional in a clean worktree")
    original = home.regression_cases("RHome", "full")
    repaired = home.candidates()
    assert len(repaired) == len({r["name"] for r in repaired}) == 287
    assert Counter(c["r_group"] for c in repaired) == Counter(c["r_group"] for c in original)
    for before, after in zip(original, repaired, strict=True):
        assert after["name"] != before["name"]
        assert after["path"] != before["path"] and before["path"] == "RHome"
        assert after["r_home"] and after["boot"] and not after["r_research_arm"]
        assert all(before[k] == after[k] for k in before if k not in ("path", "name"))
        assert "repair_home" not in before
    with pytest.raises(ValueError):
        home.configure_case(original[0], "RHome")


def test_feedback_waits_for_first_physics_sample():
    class Regulator:
        base = SimpleNamespace(feed=np.array([[2.]]))
        extra = np.array([[.25]])
        called = 0

        def set_target(self, tick, *_):
            self.tick = tick

        def __call__(self, *_):
            self.called += 1
            return self.called

    base = Regulator()
    actuator = home._LoadedServo(base)
    actuator.set_target(0, None, True)
    assert actuator(0, None).item() == 2.25
    assert actuator(1, None) == 1
    actuator.set_target(1, None, True)
    assert actuator(0, None) == 2


def test_foot_jacobians_match_finite_difference():
    q = np.array([.1, -.15, .13, -.12, .8, .85, 1., 1.1, -1.4, -1.5, -1.65, -1.45])

    def local_feet(a):
        hip, thigh, calf = a.reshape(3, 4)
        depth = .213*(np.cos(thigh) + np.cos(thigh+calf))
        width = .0955*np.array([1., -1., 1., -1.])
        return np.column_stack((-.213*(np.sin(thigh) + np.sin(thigh+calf)),
                                width*np.cos(hip) + depth*np.sin(hip),
                                width*np.sin(hip) - depth*np.cos(hip)))

    jac = leg_jacobians(q)
    for axis in range(3):
        delta = np.repeat(np.eye(3)[axis], 4)*1e-5
        measured = (local_feet(q+delta)-local_feet(q-delta))/2e-5
        np.testing.assert_allclose(jac[:, :, axis], measured, atol=1e-8)


def test_stance_reaction_uses_only_loaded_feet_and_is_bounded():
    feet = np.array([[.19, .14], [.19, -.14], [-.19, .14], [-.19, -.14]])
    load = np.array([100., 0., 1., 60.])
    force = pressure_reactions(feet, load, .7, np.zeros(2))
    np.testing.assert_array_equal(force[1:3], 0)
    np.testing.assert_allclose(force.sum(0), 0, atol=1e-8)
    moment = (feet[:, 0]*force[:, 1]-feet[:, 1]*force[:, 0]).sum()
    assert moment == pytest.approx(.7)
    saturated = pressure_reactions(feet, load, 40., np.ones(2)*100)
    assert (np.linalg.norm(saturated, axis=1) <= .20*np.maximum(0, load-1)+1e-8).all()
    np.testing.assert_array_equal(pressure_reactions(feet, load*0, 3., np.ones(2)), 0)


@pytest.mark.parametrize("signature_error", [1e-5, .2])
@pytest.mark.parametrize("gain", [[.5, 140., 45.], [.65, 0., 100., .9]])
def test_landing_correction_does_not_mutate_stand_or_exceed_limits(signature_error, gain):
    q = np.array([[.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5]])
    feet = np.array([[[.2, .15, .02], [.2, -.15, .02], [-.2, .15, .02], [-.2, -.15, .02]]])
    ref = dict(feet=feet[0], kp=np.full(12, 90.), rpy=np.zeros(3))
    base = SimpleNamespace(start=.45, native_age=.60, ref=ref, endpoint=np.array([[.2, 0]]), direction=1)
    base.goals = lambda t, *_: (q, [True], [t[0] >= 1.05])
    adjust = LoadTransfer(base, gain, signature_error)
    body = np.array([[0, 0, .31, 1., 0., 0., 0., .25, .1, 0.]])
    load = np.array([[0., 90., 70., 0.]])
    output = []
    for tick in range(45, 115):
        goal, _, hold = adjust.goals([tick/100], q, q*0, None, feet, load, body, [0.], load)
        assert hold[0] == (tick >= 105)
        output.append(goal[0]-q[0])
    delta = np.asarray(output)
    assert abs(delta).max() <= .0400001
    assert abs(np.diff(delta, axis=0)).max() <= .0050001
    np.testing.assert_array_equal(delta[60:], 0)
    assert bool(delta.any()) == (signature_error > .001)


def test_capture_changes_only_for_excess_speed_and_respects_horizon():
    assert capture_horizon(.075, [.35, 0], np.ones(4), True, 1.5) == .075
    assert capture_horizon(.075, [.95, 0], np.ones(4), True, 1.5) == .015
    assert capture_horizon(.055, [-.68, 0], np.full(4, 50.), False, 1.5) == .055
    legs = np.array([0., 0., 60., 70.])
    shorter = capture_horizon(.055, [-.68, 0], legs, False, 1.5)
    assert .015 < shorter < .055
    assert shorter == capture_horizon(.055, [-.68, 0], legs[[1, 0, 3, 2]], False, 1.5)


@pytest.mark.parametrize("sign", [-1, 1])
def test_diagonal_transfer_is_mirrored_and_waits_for_four_loaded_feet(sign):
    brake = SimpleNamespace(goal=np.array([[-.8, sign*.35]]),
                            params=np.array([[.06, .055, 0., 4.5]]),
                            load_params=np.array([[.055, .63, 1400., .78]]),
                            first=np.zeros((1, 4), bool))
    control = DiagonalTransfer(brake, [1.5, .4])
    sample = SimpleNamespace(world_velocity=np.array([[-.6, sign*.15, 0.]]))
    for tick in range(100):
        load = np.array([90., 0., 0., 100.])
        if tick == 5:
            load = np.array([0., 80., 110., 0.])
        if tick == 6 or tick >= 90:
            load = np.array([50., 11., 88., 69.])
        sample.loads = (load if sign > 0 else load[[1, 0, 3, 2]])[None]
        control.before(tick, sample)
        control.after(tick)
        if tick < 90:
            assert brake.load_params[0, 2] == 1400.
    np.testing.assert_array_equal(brake.first[0], [True, False, False, True])
    assert brake.load_params[0, 2] == pytest.approx(560.)


def test_last_flying_pair_can_close_yaw_of_the_loaded_footprint():
    ref = np.array([[.2, .15], [.2, -.15], [-.2, .15], [-.2, -.15]])
    theta = np.deg2rad(2.)
    c, s = np.cos(theta), np.sin(theta)
    measured = ref @ [[c, s], [-s, c]] + np.array([5., -.1])
    assert footprint_angle(ref, measured) == pytest.approx(theta)
    fixed = np.array([True, False, False, True])
    center, delta = close_footprint(ref, measured, np.array([5., -.1]), fixed, ~fixed)
    np.testing.assert_array_equal(delta[fixed], 0.)
    landed = measured.copy()
    landed[~fixed] = center + ref[~fixed] + delta[~fixed]
    assert footprint_angle(ref, landed) == pytest.approx(0., abs=1.e-9)


def test_new_evaluation_preserves_registration_and_does_not_override_controller():
    generated = Path(__file__).parents[3]/"evidence/generated"
    old_file = generated/"go2-compound-rl-1215g1/sealed/plan.json"
    registry = generated/"go2-repair-1215g1/checks/novel.json"
    if not old_file.is_file() or not registry.is_file():
        pytest.skip("run-specific evidence not installed")
    original = json.loads(old_file.read_text())
    registered = json.loads(registry.read_text())
    design = HomeDesign(False, .95, -.08, None, None, [1.45, .42])
    plan = paired_plans(original, registered, design)
    assert len(plan["full"]) == 574
    assert len(plan["novel"]) == 28
    registered_r = {c["key"]: c for c in registered["conditions"] if c.get("suite") == "R"}
    for item in plan["novel"]:
        assert all(item[field] == value for field, value in registered_r[item["key"]].items())
    for subset in plan.values():
        assert len({c["name"] for c in subset}) == len(subset)
        for original, modified in zip(subset[::2], subset[1::2], strict=True):
            assert original["path"] == "RHome"
            assert modified == design.candidate(original)


def test_planted_geometry_bound_and_first_loss_are_independent():
    rows = np.zeros((4, 59))
    ref = np.array([[.2, .14, .02], [.2, -.14, .02], [-.2, .14, .02], [-.2, -.14, .02]])
    initial = ref.copy()
    initial[0, 1] += .016
    initial[1, 1] -= .016
    rows[:, 44:56] = initial.ravel()
    rows[:, 10:14] = 40
    rows[2, 11] = .5
    rows[3, 44] += .011
    trace = dict(r_ref_feet=ref, r_ref_joints=np.zeros(12), r_ref_body=np.zeros(3))
    case = dict(key="PW", n=900)
    xy = np.zeros((4, 2))
    assert _shift(trace, case, rows, xy)["exact_pose_motion_lower_mm"] == pytest.approx(16.)
    reason = _first_breach(trace, case, rows, dict(completed=True, support_ok=False), xy, np.zeros(4))
    assert reason["first_breach"] == "support" and reason["first_breach_tick"] == 2


def test_pairing_rejects_changed_arm_or_action_history(tmp_path):
    state = dict(rows=np.zeros((1, 59)), stand=np.zeros(12), boot=True, mu=.8, history0=np.zeros(4),
                 arm0=np.ones(4), r_heading=0., r_ref_feet=np.zeros((4, 3)), r_ref_body=np.zeros(3),
                 r_ref_rpy=np.zeros(3), r_ref_joints=np.zeros(12))
    old, new = tmp_path/"old.npz", tmp_path/"new.npz"
    np.savez(old, **state)
    case = {"key": "S"}
    assert not _comparable(case, case, old, old)[0]
    assert "arm_control" in _comparable(case, dict(case, r_research_arm=True), old, old)[0]
    np.savez(new, **dict(state, history0=np.ones(4)))
    assert _comparable(case, case, old, new)[0] == ["history0"]


def test_manual_schedule_holds_back_registered_commands_and_has_one_brake_packet():
    from workbench.research.experiments import go2_repair_home_manual as manual
    request = manual.Request()
    sent = [request.receive('PW', k) for k in range(12)]
    assert [s[0] for s in sent] == [1]*5+[2]*5+[3]*2
    assert all(mode == 'shift_forward' and not u.any() for _, mode, u in sent)
    assert all(request.receive('Stand', k)[0] == 4 for k in range(220))
    assert request.receive('W', 0)[0] == 5
    assert request.receive('W', 1)[1] == 'forward'
    dev = manual.profiles()
    novel = manual.profiles(manual.RESERVED)
    assert len(dev) == len(novel) == 9
    assert all(value != novel[k] for k, value in dev.items())
    assert novel['W-short'] == [('W', 75)]
    assert novel['S-long'] == [('S', 1600)]
    assert novel['PS'] == [('PS', 500)]
    with pytest.raises(ValueError):
        manual.profiles(manual.DEV)


def test_manual_chain_requires_measured_hold_and_adoption_without_reset():
    from workbench.research.experiments.go2_repair_home_manual import MeasuredSequence
    chain = MeasuredSequence([('WD', 45), ('WA', 10)])
    for tick in range(320):
        mode, age = chain.next(tick, tick != 166, tick > 270)
        if tick < 45:
            assert mode == 'WD' and age == tick
        elif tick < 271:
            assert mode == 'Stand'
        elif tick < 281:
            assert mode == 'WA' and age == tick-271
    assert chain.trace == [(0, 'WD'), (45, 'Stand'), (271, 'WA'), (281, 'Stand')]
    refused = MeasuredSequence([('WD', 45), ('WA', 10)])
    for tick in range(366):
        mode, _ = refused.next(tick, tick % 80 != 0, True)
        assert mode != 'WA'
    assert mode is None and refused.fault


def test_standing_still_or_stale_entry_cannot_count_as_a_shift():
    from workbench.research.analysis.go2_repair_home_manual import inspect
    n = 401
    rows = np.zeros((n, 59))
    rows[:, 9:14] = [1., 40., 40., 40., 40.]
    z = dict(rows=rows, phase=np.full(n, 'idle', dtype='<U8'), mode=np.full(n, '', dtype='<U16'),
             stage=np.full(n, 'stand'), cases=None, source=np.ones((n-1, 7)), write=np.ones((n-1, 19)),
             case=json.dumps(dict(profile='PW', path='mixed', novel=False, segments=[['PW', 100]])),
             requests=json.dumps([[0, 'PW'], [100, 'Stand']]), fault='', reasons='[]',
             r_ref_rpy=np.zeros(3), r_ref_body=np.zeros(3), r_ref_joints=np.zeros(12),
             r_ref_feet=np.zeros((4, 3)))
    idle, = inspect(z)
    assert idle['stand_s'] == 0 and not idle['complete'] and not idle['reached']
    z['phase'][26:101] = 'travel'
    z['mode'][26:101] = 'shift_forward'
    rows[26:101, 1] = np.linspace(.0001, .010, 75)
    z['reasons'] = '[[180, "stand"]]'
    held, = inspect(z)
    assert held['entry_s'] == .25 and held['complete'] and held['error_mm'] == 0
    z['reasons'] = '[[160, "brake timeout"]]'
    timeout, = inspect(z)
    assert not timeout['complete']
    z['reasons'] = '[]'
    rows[8, 10] = 0.
    lost, = inspect(z)
    assert not lost['complete'] and lost['lost_from_request'] == 1 and not lost['lost_from_entry']


def test_projected_shear_keeps_original_wrench_limits_and_yaw():
    from workbench.research.experiments.go2_repair_home_landing import projected_shear
    rel = np.array([[.2, .1], [.2, -.1], [-.2, .1], [-.2, -.1]])
    displacement = np.array([[0., 0.], [-.008, .002], [-.006, 0.], [0., 0.]])
    velocity = np.array([[0., 0.], [-.07, .01], [-.03, 0.], [0., 0.]])
    load = np.array([.3, 72., 115., 0.])
    force = projected_shear(displacement, velocity, rel, load, 2000.)
    assert force[1, 0] > 0.
    assert np.all(np.linalg.norm(force, axis=1) <= .12*np.maximum(load-1., 0.)+1e-9)
    assert np.linalg.norm(force.sum(0)) <= 7.000001
    assert abs(((rel[:, ::-1]*[-1, 1])*force).sum()) < 1e-8
    np.testing.assert_array_equal(projected_shear(displacement*.1, velocity, rel, load, 2000.),
                                  np.zeros_like(force))
    np.testing.assert_array_equal(projected_shear(displacement, velocity, rel, load*[1., 1., 0., 0.], 2000.),
                                  np.zeros_like(force))


def test_brake_shear_resets_anchor_and_skips_after_position_handover():
    from workbench.research.experiments.go2_repair_home_landing import BrakeShear
    stop = SimpleNamespace(support_xy=np.zeros((1, 4, 2)), update=lambda tick: tick)
    correction = BrakeShear(SimpleNamespace(stop=stop), 2000.)
    feet = np.array([[[.2, .1, 0.], [.2, -.1, 0.], [-.2, .1, 0.], [-.2, -.1, 0.]]])
    s = SimpleNamespace(feet=feet.copy(), pos=np.zeros((1, 3)), loads=np.full((1, 4), 50.),
                        rot=SimpleNamespace(as_matrix=lambda: np.eye(3)[None]))
    correction.observe(0, s)
    assert stop.update(0) == 0
    assert not stop.support_xy.any()
    s.feet[0, 0, 0] -= .007
    correction.observe(2, s)
    stop.update(1)
    assert stop.support_xy[0, 0, 0] > 0.
    s.loads[0, 0] = 0.
    correction.observe(3, s)
    s.loads[0, 0] = 32.
    s.feet[0, 0, 0] -= .09
    correction.observe(4, s)
    np.testing.assert_array_equal(s.feet[0, :, :2], correction.anchor)
    correction.observe(45, s)
    stop.update(23)
    assert len(correction.history) == 2


def test_actual_force_feedback_is_distinct_from_mirrored_table():
    from workbench.research.analysis.go2_repair_home import _feedback
    n = 100
    rows = np.zeros((n+1, 59))
    z = dict(write=np.zeros((n, 19)), r_base_table=np.zeros((24, 12)),
             r_target=np.zeros((n,12)), r_knee=np.full(n+1, .23))
    z["write"][98, 9] = 5.
    a = _feedback(z, dict(n=n,key="W",r_home=True), rows)
    assert a["target_mirror_max_rad"] == a["policy_delta_rad"] == 0.
    assert a["equivalent_mirror_max_rad"] == pytest.approx(.1)
    assert a["effort_mirror_max_nm"] == 5.
    assert a["target_mirror_exact"] == 4 and a["equivalent_mirror_exact"] == 3


def test_front_handoff_needs_two_solved_ticks_before_other_foot_unloads():
    from workbench.research.analysis.go2_repair_home import _front_handoff
    stop = np.zeros((80, 59))
    stop[:, 10:12] = 50.
    stop[45:56, 10] = 0.
    stop[58:67, 11] = 0.
    assert _front_handoff(stop)["front_bearing_before_lift"]
    stop[56, 10] = 9.
    assert not _front_handoff(stop)["front_bearing_before_lift"]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_forward_axle_delay_requires_missing_hind_support(sign):
    for normal in (0., 55.):
        brake = SimpleNamespace(goal=np.array([[.8, sign*.35]]),
                                params=np.array([[.06,.075,0.,4.5]]),
                                load_params=np.array([[.075,.63,2600.,.9]]))
        control = DiagonalTransfer(brake, [1.15,.335,True,.02])
        sample = SimpleNamespace(world_velocity=np.array([[.54,sign*.08,0.]]),
                                 loads=np.array([[130.,130.,normal,normal]]))
        for tick in range(7):
            control.before(tick, sample)
        assert bool(control.fore_only) == (not normal)
        assert brake.params[0,1] == pytest.approx(.015 if normal else 0.)


def test_last_contact_press_live_single_toe_until_receiving_foot_is_loaded():
    from workbench.research.experiments.go2_repair_home_support import LastContact
    control = LastContact(16., 2)
    q = np.tile(np.repeat([.08, .9, -1.6], 4), (2, 1))
    xyz = np.zeros((2, 4, 3))
    pressure = np.array([[0., 25., 0., 0.], [100., 0., 0., 50.]])
    body = np.zeros((2, 10))
    body[:, 3] = 1.
    for i in range(4):
        tau = control.effort(np.full(2, .48+.01*i), q, xyz, pressure, body)
        assert not tau[1].any()
        if i == 0:
            assert not tau[0].any()
    assert (abs(tau[0]) > 0.).sum() == 3
    assert not np.delete(tau[0], [1,5,9]).any()
    assert control.force[0] == 16.
    pressure[0, 2] = 50.
    for i in range(5):
        control.effort(np.full(2, .52+.01*i), q, xyz, pressure, body)
        if i == 0:
            assert control.active[0]
    assert not control.force.any() and control.done[0]


def test_brake_lead_is_taken_before_position_feedback():
    from workbench.research.experiments.go2_repair_home_parity import lead_input
    step = np.zeros((2, 59))
    bank = dict(start=.2, lead_begin=.07, lead_records=np.zeros((2,14,36)),
                coeff=np.zeros((2,17,4,3)))
    bank["lead_records"][1,-1,24:] = 2.
    bank["coeff"][0,2] = .01
    step[0, 20:32] = .02
    expected = lead_input(bank, [1,0], step)
    np.testing.assert_allclose(expected[0], 1.1)
    np.testing.assert_allclose(expected[1], .6)


def test_home_cost_does_not_bridge_two_trials_or_count_truncations():
    from workbench.research.analysis.go2_repair_home_cost import intervals, stats
    a = np.array([9., 10., 11., 12.])
    b = np.array([13., 9., 7.])
    result = stats([a,b])
    assert result['longest_over_10'] == 2 and result['over_10'] == 3
    z = dict(case='{"n":2, "tail":1}', ms=np.ones((3,5)), elapsed_ms=np.full(3, 6.),
             rows=np.zeros((4,59)), fault='')
    np.testing.assert_array_equal(intervals(z), np.tile([3.,9.], (3,1)))
    z['fault'] = 'unsafe'
    with pytest.raises(ValueError):
        intervals(z)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_final_diagonal_adjustment_only_moves_free_feet_after_two_solves(sign):
    nominal = np.array([[.2,.1,0.], [.2,-.1,0.], [-.2,.1,0.], [-.2,-.1,0.]])
    first = np.array([True,False,False,True])
    goal = np.array([[.8,sign*.35]])
    brake = SimpleNamespace(goal=goal, params=np.array([[.06,.075,0.,4.5]]), first=first[None],
                            endpoint=np.zeros((1,3)), heading_at_stop=np.zeros(1),
                            ref=dict(feet=nominal), load_params=np.array([[.075,.63,2600.,.9]]),
                            impulse=SimpleNamespace(geometry=np.zeros((1,4,3))))
    adapter = DiagonalTransfer(brake, [1.15,.335,True,.02,.5])
    adapter.rollout = .035
    physical = first if sign > 0 else first[[1,0,3,2]]
    pressure = physical[None].astype(float)*80.
    sample = SimpleNamespace(loads=pressure, feet=(nominal+[.08,sign*.04,0.])[None])
    adapter.align(30,sample)
    assert not brake.impulse.geometry.any()
    for tick in range(31,39):
        adapter.align(tick,sample)
    assert not brake.impulse.geometry[0,first].any()
    offset = brake.impulse.geometry[0,~first,:2]*.008
    assert (offset < 0).all() and np.linalg.norm(offset,axis=1).max() <= .01600001
    np.testing.assert_allclose(offset[0], offset[1])


def test_first_pair_capture_accounts_for_measured_longitudinal_room():
    from scipy.spatial.transform import Rotation
    from workbench.research.experiments.go2_repair_home_manual import catch_first_pair
    feet = np.zeros((1,4,3))
    feet[0,0,0] = .03
    sample = SimpleNamespace(feet=feet,pos=np.zeros((1,3)),rot=Rotation.from_euler('z',[0.]),
                             world_velocity=np.array([[.60,0.,0.]]))
    brake = SimpleNamespace(first=np.array([[True,False,False,True]]),ref=dict(feet=np.zeros((4,3))),
                            impulse=SimpleNamespace(geometry=np.zeros((1,4,3))))
    delta = catch_first_pair(brake,sample,.15)
    assert delta[0] == pytest.approx(.15*(.6**2/(.8*9.81)-.03))
    assert delta[3] == -delta[0] and not delta[1:3].any()
    sample.world_velocity[0,0] = .40
    assert not catch_first_pair(brake,sample,.15).any()


def test_loaded_manual_span_keeps_the_center_and_changes_the_first_pair_only():
    from scipy.spatial.transform import Rotation
    from workbench.research.experiments.go2_repair_home_manual import widen_first_pair
    nominal = np.array([[.2,.18,0.], [.2,-.18,0.], [-.2,.18,0.], [-.2,-.18,0.]])
    physical = nominal.copy()
    physical[:,1] *= 2./3.
    sample = SimpleNamespace(feet=physical[None],pos=np.zeros((1,3)),
                             rot=Rotation.from_euler('z',[0.]))
    brake = SimpleNamespace(first=np.array([[True,False,False,True]]), ref=dict(feet=nominal),
                            impulse=SimpleNamespace(geometry=np.zeros((1,4,3))))
    movement = widen_first_pair(brake,sample,.15)
    np.testing.assert_allclose(movement, [.009,0.,0.,-.009])
    assert movement.sum() == 0.
    brake.impulse.geometry[0,0,1] = 4.
    np.testing.assert_array_equal(widen_first_pair(brake,sample,.15),np.zeros(4))
