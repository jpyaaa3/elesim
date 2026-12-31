"""Verify the independent stance replay against the worker on stored commands."""
import json
from hashlib import sha256

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.analysis.go2_gen2_last_contact import sample
from workbench.research.analysis.go2_gen2_stand_trim import _SupportReplay
from workbench.research.experiments.go2_gen2_loaded_gait import LastStep, SettlingTrim
from workbench.research.experiments.go2_gen2_stance_load import StanceLoad
from workbench.research.experiments.go2_gen2_stand_trim import StandTrim, inputs
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


PROFILE = {"gen2_stance_load": True}


def _history():
    s, b = setup_brake()
    stand = b.stand.ravel()
    s.loads[0] = [76., 71., 31., 26.]
    s.rpy[0, 1] += .02
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    feedback = StanceLoad(StandTrim(b.ref))
    warm = []
    for i in range(120):
        s.loads[0, 3] = {35: 7., 45: 5., 60: 16.}.get(i, 26.)
        s.omega[0, 0] = {75: .16, 85: .30}.get(i, 0.)
        s.world_velocity[0, 1] = {95: .04, 105: .11}.get(i, 0.)
        warm.append(np.r_[inputs(s), stand+feedback.apply(s)])

    n = 120
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 1:4] = s.pos[0]
    rows[:, 4:7] = np.rad2deg(s.rpy[0])
    rows[50:76, 5] += 2.  # Exercise settle before hold, with uninterrupted preload.
    rows[:, 10:14] = s.loads[0]
    rows[:, 20:32] = s.q[0]
    rows[:, 44:56] = s.feet.ravel()
    rows[0, 56] = -.8
    finish = LastStep(b.ref, stand)
    feedback = StanceLoad(SettlingTrim(b.ref))
    phases = ["cts"]
    terminal = np.zeros((n-1, 39))
    for k in range(1, n):
        sensed = sample(rows[k])
        base = finish.command(sensed, np.zeros(12))
        phases.append(finish.phase)
        if finish.phase in ("settle", "hold"):
            base = base + feedback.apply(sensed)
        terminal[k-1, 0] = k
        terminal[k-1, 27:] = base
    assert "settle" in phases and phases[-1] == "hold"
    writes = np.zeros((n, 19))
    writes[1:, 1] = 1
    actor = np.zeros((n, 50))
    actor[:, 0] = np.arange(n)
    actor[1:, 1] = 1
    actor[1:, 14:26] = np.linspace(-.002, .002, 12)
    actor[1:, 26:38] = terminal[:, 27:]
    actor[1:, 38:50] = terminal[:, 27:] + actor[1:, 14:26][:, LEG_ORDER]
    writes[1:, 7:] = actor[1:, 38:50]
    case = dict(gen2_stage_two=True, event_stop=dict(mode="transfer", verify_departure=True,
                                                     swing_window=3))
    return dict(trim_warm=np.array(warm), stand=stand, rows=rows, terminal_trace=terminal,
                trace=np.zeros((n, 39)), stages=np.array(phases), write=writes,
                robust_targets=actor, case=json.dumps(case)), b.ref


def test_stance_gravity_replays_separately_from_pitch(tmp_path):
    history, ref = _history()
    path = tmp_path/"loaded.npz"
    np.savez(path, **history)
    digest = sha256(path.read_bytes()).hexdigest()
    result = replay.audit_file(path, digest, ref, profile=PROFILE)
    for stage in ("warm", "hold"):
        assert 0. < result[stage+"_peak"] <= .005000001
        assert .005 < result[stage+"_gravity_peak"] <= .015000001
        assert .005 < result[stage+"_total_peak"] <= .020000001
        assert result[stage+"_gravity_active"] > 20
    with pytest.raises(AssertionError):
        replay.audit_file(path, digest, ref)
    with pytest.raises(ValueError, match="changed record"):
        replay.audit_file(path, "0"*64, ref, profile=PROFILE)


def test_stance_profile_cannot_be_chosen_by_the_record():
    case = json.dumps(PROFILE)
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs(dict(case=case, _stance_load_profile=True))
    for invalid in (1, False, "yes"):
        with pytest.raises(ValueError, match="invalid brake profile"):
            replay.inputs(dict(case=case), profile={"gen2_stance_load": invalid})
        with pytest.raises(ValueError, match="conflicting"):
            replay.inputs(dict(case=json.dumps(dict(gen2_stance_load=invalid))), profile=PROFILE)
    history, ref = _history()
    history["case"] = json.dumps(dict(json.loads(history["case"]), **PROFILE))
    with pytest.raises(ValueError, match="unrequested"):
        replay.check(history, ref, bound308=True)
    data = replay.inputs(history, profile=PROFILE)
    assert replay.check(data, ref, bound308=True)["hold_gravity_active"]


def test_gravity_cannot_hide_a_pitch_limit_violation():
    s, b = setup_brake()
    s.loads[0] = [76., 71., 31., 26.]
    feedback = StandTrim(b.ref)
    audit = _SupportReplay()
    zero = np.zeros(12)
    audit.apply(s, feedback.kp, zero, zero)
    # The second quiet tick has nonzero gravity. Deliberately choose the
    # opposite sign so a combined peak test alone would accept the write.
    worker = StanceLoad(feedback)
    worker.apply(s)
    worker.apply(s)
    excessive = -.005000002*np.sign(worker.gravity)
    assert abs(excessive+worker.gravity).max() < .005
    with pytest.raises(ValueError, match="excess hold trim"):
        audit.apply(s, feedback.kp, excessive, excessive+worker.gravity)


@pytest.mark.parametrize("field", ["trim_warm", "terminal_trace", "robust_targets", "write"])
def test_stance_profile_still_checks_each_applied_target(field):
    history, ref = _history()
    data = replay.inputs(history, profile=PROFILE)
    data[field][-1, -1] += .0001
    with pytest.raises((AssertionError, ValueError)):
        replay.check(data, ref, bound308=True)
