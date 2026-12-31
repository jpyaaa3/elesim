import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.support.go2_gen2_exploration import allocation_proof
from workbench.research.analysis.go2_gen2_partial_training import prefix_clock, replay_unloaded_trace


def fixture():
    plan = [dict(name=str(i), split="train", n=10, tail=5, train_budget=30) for i in range(4)]
    rows = [dict(name=str(i), steps=t, fault="body_envelope" if i == 0 else "",
                 budget_cut=i == 2, sha256="raw") for i,t in enumerate([11,15,4])]
    files = {str(i)+suffix:value for i in range(3)
             for suffix,value in ((".npz","raw"),(".credit.npz","proof"))}
    return plan, rows, files


def test_no_credit_for_invented_completion():
    p,r,f = fixture()
    a = allocation_proof(p,r,f,2,30)
    assert a["reserve_ticks"]==4 and a["time_limits"]==a["protected"]==1
    assert a["executed_ticks"]==30 and not a["promote"]
    r[0].update(fault="",steps=15)
    assert allocation_proof(p,r[:2],f,2,30)["reserve_ticks"]==0


@pytest.mark.parametrize("index,change", [(0,dict(fault="")), (0,dict(fault="sensor")),
    (0,dict(steps=10)), (2,dict(budget_cut=False)), (2,dict(steps=3)), (2,dict(steps=5)),
    (1,dict(sha256="bad")), (1,dict(name="0")), (1,dict(steps=True))])
def test_reject_malformed_reserve(index,change):
    p,r,f = fixture()
    r[index].update(change)
    with pytest.raises(ValueError):
        allocation_proof(p,r,f,2,30)


def test_physics_stop_requires_exact_event():
    c=dict(split="train", n=10, tail=5, training_limit=15, credit_version=2, key="W", path="D2")
    r=np.zeros((13,59))
    r[:,0]=np.arange(13)
    r[:,3]=.3
    r[:,10:14]=45
    r[:10,56]=.8
    r[-1,4]=32.
    w=np.zeros((12,19))
    w[:,0]=1
    z=dict(rows=r,write=w,ms=np.zeros((12,5)),fault="body_envelope",boot=True,attempts=[],
           boundary=np.zeros(3),prep=np.zeros(5),source=np.tile([2,0,-1,-1,-1,0,0],(12,1)))
    assert prefix_clock(z,c)["status"]=="FAIL"
    r[-1,4]=16.
    with pytest.raises((AssertionError,ValueError,RuntimeError)):
        prefix_clock(z,c)
    z["fault"]=""
    assert prefix_clock(z,dict(c,training_limit=12))["status"]=="TRUNCATED"
    with pytest.raises((AssertionError,ValueError,RuntimeError)):
        prefix_clock(z,c)
    r[3:,10:14]=0
    z["fault"]="lost_support"
    assert prefix_clock(z,c)["status"]=="FAIL"
    r[2,10:14]=0
    with pytest.raises((AssertionError,ValueError,RuntimeError)):
        prefix_clock(z,c)


@pytest.fixture()
def surface_plan(tmp_path):
    from workbench.research.experiments.go2_gen2_actor import SHAPE, save
    from workbench.research.support.go2_gen2_surface_schedule import scenes, signed

    parent = tmp_path/"dr226101-v9.npz"
    save(parent, np.zeros(SHAPE), np.ones(SHAPE), 9)
    return signed(scenes(226101, 0), 226101, 0,
                  dict(nom226101=parent, dr226101=parent))["dr226101"]


def test_only_registered_stage_three_stand_loss_can_spend_reserve(surface_plan):
    plan = surface_plan
    records = [dict(name=c["name"], steps=c["n"]+300, sha256="raw", fault="", budget_cut=False)
               for c in plan[:16]]
    records[0].update(steps=plan[0]["n"]+142, fault="unloaded_stand")
    records.append(dict(name=plan[16]["name"], steps=158, fault="", sha256="raw", budget_cut=True))
    files = {c["name"]+suffix: value for c in records
             for suffix, value in ((".npz", "raw"), (".credit.npz", "credit"))}
    proof = allocation_proof(plan, records, files, 16, 10880)
    assert proof["protected"] == proof["time_limits"] == 1 and proof["reserve_ticks"] == 158
    assert not proof["promote"] and proof["training_only"]
    for patch in (dict(credit_version=2), dict(gen2_stage_three=False)):
        with pytest.raises(ValueError):
            allocation_proof([dict(plan[0], **patch), *plan[1:]], records, files, 16, 10880)
    records[0].update(steps=plan[0]["n"]+25)
    records[-1].update(steps=275)
    with pytest.raises(ValueError, match="hold interruption"):
        allocation_proof(plan, records, files, 16, 10880)


@pytest.fixture()
def hold_history(surface_plan):
    # Reproduce drag2263 AQ's event timings and rounded loads in a synthetic
    # stage-three actor history. The public D2 probe had no actor.
    c = dict(next(c for c in surface_plan if c["key"] == "AQ"), n=487, training_limit=787)
    n, entry, hold = 629, 512, 621
    rows = np.zeros((n+1, 59))
    rows[:, 0], rows[:, 3], rows[:, 10:14] = np.arange(n+1), .30, 45.
    rows[:, 56:] = commanded(c, n)
    rows[627:630, 10:14] = [[95.7, 62., 22.6, 36.1], [94.9, 62.5, 24.3, 0.],
                             [93.8, 62.8, 24.5, 0.]]
    phases = np.full(n+1, "cts", dtype="U16")
    phases[c["n"]:entry], phases[entry:hold], phases[hold:n], phases[n] = "zero", "settle", "hold", "zero"
    write = np.zeros((n, 19))
    write[:, 0], write[entry:, 1] = 1., 1.
    trace = np.zeros((n-entry-1, 39))
    trace[:, 0], trace[:, 1] = np.arange(entry, n-1), -1
    feedback = np.zeros((n, 52))
    feedback[:, 12:16] = rows[:-1, 10:14]
    targets = np.zeros((n, 50))
    targets[:, 0], targets[:, 1] = np.arange(n), write[:, 1]
    targets[-1, 38], write[-1, 7] = .001, .001
    return c, dict(rows=rows, write=write, ms=np.zeros((n, 5)), fault="unloaded_stand", boot=True,
                   attempts=[], boundary=np.zeros(3), prep=np.zeros(5), stages=phases,
                   source=np.tile([2, 0, -1, -1, -1, 0, 0], (n, 1)), terminal_trace=trace,
                   robust_targets=targets, robust_feedback=feedback, robust_phase=phases[:-1].copy(),
                   stand=np.zeros(12), case=json.dumps(c))


def test_loss_triggers_on_last_control_input_not_last_physics_output(hold_history):
    c, z = hold_history
    for load in (0., 5.):
        z["rows"][628, 13] = z["robust_feedback"][628, 15] = load
        result = prefix_clock(z, c)
        assert result["status"] == "FAIL" and result["ticks"] == 629
        assert not result["promote"] and not result["complete"] and not result["reached"]
        assert result["hold_loss"] == dict(hold_tick=621, trigger_tick=628,
                                           loads_n=[94.9, 62.5, 24.3, load])
        assert replay_unloaded_trace(z, dict(kp=np.full(12, 90.)))["ticks"] == 0
    z["rows"][628, 13] = 5.01
    with pytest.raises(ValueError):
        prefix_clock(z, c)


def test_missing_or_earlier_hold_loss_cannot_be_relabelled_as_a_cut(hold_history):
    c, z = hold_history
    for fault in ("", "body_envelope", "lost_support"):
        with pytest.raises(ValueError):
            prefix_clock(dict(z, fault=fault), dict(c, training_limit=629))
    with pytest.raises(ValueError):
        prefix_clock(dict(z, terminal_trace=z["terminal_trace"][:-1]), c)
    z["rows"][627, 13] = 5.
    with pytest.raises(ValueError):
        prefix_clock(z, c)
    z["rows"][627, 13] = 36.1
    z["stages"][627] = "settle"
    with pytest.raises(ValueError):
        prefix_clock(z, c)


@pytest.mark.parametrize("field,i", [("robust_targets", 26), ("robust_targets", 38),
                                      ("robust_feedback", 15), ("write", 7)])
def test_final_faulting_write_cannot_be_omitted_or_changed(hold_history, field, i):
    _, z = hold_history
    z[field][-1, i] += .001
    with pytest.raises(ValueError, match="final hold write"):
        replay_unloaded_trace(z, dict(kp=np.full(12, 90.)))


def test_only_terminal_failed_carry_impact_is_classified():
    from workbench.research.analysis.go2_gen2_partial_training import terminal_impact
    clock = dict(ticks=530, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    geometry = dict(bounded=False, first_bad_sample=710, violations=dict(arm=1, floor=1, contact=1))
    contacts = np.array([[529, 0, 41]])
    result = terminal_impact(clock, geometry, contacts, 180)
    assert result["status"] == "FAIL" and result["tick"] == 530
    assert result["contacts"] == contacts.tolist() and result["geometry"] == geometry
    for c,g,z in (
        (dict(clock, status="TRUNCATED"), geometry, contacts),
        (dict(clock, fault=""), geometry, contacts),
        (dict(clock, promote=True), geometry, contacts),
        (clock, dict(geometry, first_bad_sample=709), contacts),
        (clock, dict(geometry, violations=dict(floor=0, arm=1)), contacts),
        (clock, geometry, contacts[:0]),
        (clock, geometry, np.array([[528,0,41],[529,0,41]])),
    ):
        with pytest.raises(ValueError):
            terminal_impact(c, g, z, 180)


def test_ground_strike_must_follow_fall_and_continue_until_stop():
    from workbench.research.analysis.go2_gen2_partial_training import terminal_impact
    clock = dict(ticks=500, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    geometry = dict(bounded=False, first_bad_sample=679, violations=dict(arm=2, floor=2, contact=2))
    contacts = np.array([[498, 0, 41], [499, 0, 40], [499, 0, 41]])
    rows = np.zeros((501,59))
    rows[-3:,4] = [-30.34,-31.49,-32.01]
    assert terminal_impact(clock,geometry,contacts,180,rows)["verified_through"] == 498
    for bad in (contacts[:1],contacts[1:],contacts+np.array([0,1,0])):
        with pytest.raises(ValueError):
            terminal_impact(clock,geometry,bad,180,rows)
    rows[-3,4] = 0.
    with pytest.raises(ValueError):
        terminal_impact(clock,geometry,contacts,180,rows)


def test_combined_tilt_before_ground_strike_cannot_promote():
    from workbench.research.analysis.go2_gen2_partial_training import terminal_impact
    clock = dict(ticks=562, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    geometry = dict(bounded=False, first_bad_sample=739, violations=dict(floor=4))
    contacts = np.array([[i, 0, 40] for i in range(558,562)])
    rows = np.zeros((563,59))
    rows[-5:,4:6] = [[-29.53,26.30],[-30.52,26.99],[-30.94,27.12],
                     [-31.25,26.93],[-31.60,26.54]]
    strike = terminal_impact(clock,geometry,contacts,180,rows)
    assert strike["status"] == "FAIL" and strike["verified_through"] == 558
    for angles in ([20.,20.],[29.53,0.],[float("nan"),0.]):
        rows[-5,4:6] = angles
        with pytest.raises(ValueError):
            terminal_impact(clock,geometry,contacts,180,rows)
    rows[-5,4:6] = [-29.53,26.30]
    rows[-2,4] = -30.
    with pytest.raises(ValueError):
        terminal_impact(clock,geometry,contacts,180,rows)


def test_arm_loss_is_only_recorded_after_failed_balance():
    from workbench.research.analysis.go2_gen2_partial_training import tracking_loss_after_tilt
    clock = dict(ticks=6, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    v = dict(other=0, body=0, floor=0, contact=1, arm=1)
    g = dict(bounded=False, first_bad_sample=183, violations=v)
    rows = np.zeros((7,59))
    rows[2:,5] = [27.,28.,29.,30.,32.]
    err = np.zeros((6,12))
    err[2,0] = .002
    result = tracking_loss_after_tilt(clock,g,[],180,rows,err)
    assert result["status"] == "FAIL" and result["verified_through"] == 2
    for c,geo,contacts,e in (
        (dict(clock,promote=True),g,[],err), (clock,g,[[2,0,41]],err),
        (clock,dict(g,violations=dict(v,body=1)),[],err),
        (clock,g,[],np.roll(err,1,axis=0)), (clock,g,[],err*0),
    ):
        with pytest.raises(ValueError):
            tracking_loss_after_tilt(c,geo,contacts,180,rows,e)
    rows[2,5] = 15.
    with pytest.raises(ValueError):
        tracking_loss_after_tilt(clock,g,[],180,rows,err)


def test_encoder_miss_with_intact_grasp_only_at_terminal_protection():
    from workbench.research.analysis.go2_gen2_partial_training import tracking_loss_after_tilt
    clock = dict(ticks=6, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    violations = dict(other=0, body=0, floor=0, contact=0, arm=1)
    g = dict(bounded=False, first_bad_sample=186, violations=violations)
    rows = np.zeros((7,59))
    rows[-3:,5] = [30.1,30.95,32.2]
    err = np.zeros((6,12))
    err[-1,0] = .001657
    result = tracking_loss_after_tilt(clock,g,[],180,rows,err)
    assert result["status"] == "FAIL" and result["verified_through"] == 5
    for geo,e in ((dict(g,first_bad_sample=185),np.roll(err,-1,axis=0)),
                  (dict(g,violations=dict(violations,body=1)),err),
                  (g,err*0)):
        with pytest.raises(ValueError):
            tracking_loss_after_tilt(clock,geo,[],180,rows,e)
    rows[-2,5] = 30.
    with pytest.raises(ValueError):
        tracking_loss_after_tilt(clock,g,[],180,rows,err)


def test_terminal_floor_clearance_is_not_an_impact_or_a_pass():
    from workbench.research.analysis.go2_gen2_partial_training import terminal_clearance
    clock = dict(ticks=6, status="FAIL", interrupted=True, promote=False, fault="body_envelope")
    v = dict(other=0, body=0, floor=1, contact=0, arm=0)
    g = dict(bounded=False, first_bad_sample=186, violations=v, floor_min_mm=19.)
    rows = np.zeros((7,59))
    rows[-2:,4] = [-31.,-31.78]
    result = terminal_clearance(clock,g,[],180,rows)
    assert result["status"] == "FAIL" and result["verified_through"] == 5
    for geo,contacts in ((dict(g,first_bad_sample=185),[]), (dict(g,floor_min_mm=0.),[]),
                         (dict(g,violations=dict(v,arm=1)),[]), (g,[[5,0,4]])):
        with pytest.raises(ValueError):
            terminal_clearance(clock,geo,contacts,180,rows)
    rows[-2,4] = 15.
    with pytest.raises(ValueError):
        terminal_clearance(clock,g,[],180,rows)
