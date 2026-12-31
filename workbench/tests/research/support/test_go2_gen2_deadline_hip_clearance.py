from pathlib import Path
import numpy as np
import pytest
from workbench.research.support import go2_gen2_deadline_hip_clearance as hip


def test_mirror_no_inward_push_and_saturation():
    for q, prev, value in [(.37, .30, 0.), (.42, .40, .06), (.42, .43, 0.), (.45, .45, .02)]:
        _, delta = hip.damp(np.array([q, -q]), np.full(2, prev))
        np.testing.assert_allclose(delta, [-value, value], atol=1.e-12)


def test_feedback_integrity():
    log = np.array([[0,.4,-.4,0,0],[1,.425,-.425,-.06,.06]])
    obs = np.zeros((2,52))
    obs[:,16:18] = log[:,1:3]
    hip.check_trace(log, obs, np.array(["walk", "walk"]))
    log[1,3] = 0.
    with pytest.raises(ValueError):
        hip.check_trace(log, obs, np.array(["walk", "walk"]))


def test_hip_overlay_no_mutation():
    key = "go2_compound_trial.py"
    src = (Path("workbench/research/experiments")/key).read_bytes()
    out = hip.patch_servo({key:src})
    assert b"hip_delta" not in src and b"hip_delta" in out[key]
    with pytest.raises(ValueError):
        hip.patch_servo(out)


def test_restart_uses_only_new_segment():
    log = np.array([[0,.39,-.39,0,0],[4,.43,-.43,0,0]])
    feedback = np.zeros((5,52))
    feedback[[0,4],16:18] = log[:,1:3]
    phases = np.array(["walk","decel","transfer","hold","walk"])
    hip.check_trace(log, feedback, phases)
    phases[2] = "walk"
    with pytest.raises(ValueError):
        hip.check_trace(log, feedback, phases)


def test_fixed_hip_command_preserves_policy_and_measured_write():
    from workbench.research.analysis.go2_gen2_deadline_hip_audit import final_servo
    z = dict(hip_log=np.array([[0,.40,-.4,0,0],[1,.425,-.425,-.06,.06]]),
             robust_feedback=np.zeros((2,52)), robust_targets=np.zeros((2,50)),
             robust_phase=np.array(["walk","walk"]),write=np.zeros((2,19)))
    z["robust_feedback"][:,16:18] = z["hip_log"][:,1:3]
    out = final_servo(z)
    assert out["write"] is z["write"] and not z["robust_targets"].any()
    assert not out["robust_targets"][:,:26].any()
    np.testing.assert_allclose(out["robust_targets"][1,38:40],[-.06,.06])
    z["hip_log"][1,3]=0
    with pytest.raises(AssertionError):
        final_servo(z)
