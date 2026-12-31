import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_arm_coverage import coverage


def record():
    q = np.linspace([-.13, -np.pi/2, -np.pi/5, np.pi/5], [0., np.pi/2, np.pi/5, -np.pi/5], 17)
    rows = np.zeros((18, 59))
    rows[:, 0] = np.arange(18)
    return dict(rows=rows, arm_target=q, arm_measured=np.repeat(q, [1, 1, 5, 5], axis=1),
                write=np.zeros((17, 19)), domain_contacts=np.empty((0, 3)), arm_tracking_ok=True, fault="")


def test_total_angles_and_ticks():
    axes = coverage(record())["axes"]
    assert axes["distal_deg"]["measured"]["endpoints"] == [16, 0]
    assert axes["proximal_deg"]["measured_span"] == pytest.approx(360.)
    assert axes["linear_mm"]["target_span"] == 130.
    for row in axes.values():
        assert None not in row["same_bin"]


def test_no_credit_for_overshoot_or_command_only():
    z = record()
    z["arm_measured"][-1, 0] = .0001
    z["arm_measured"][-1, 2:7] -= .01
    result = coverage(z)
    assert result["tracking_ok"] and not result["promote"]
    for key in ("linear_mm", "proximal_deg"):
        assert result["axes"][key]["measured"]["endpoints"][1] is None


def test_drift_is_not_a_commanded_sweep():
    z = record()
    z["arm_target"][:, 1] = 0.
    z["arm_measured"][:, 1] = np.linspace(-.001, .001, 17)
    roll = coverage(z)["axes"]["roll_deg"]
    assert roll["measured"]["bins"][3] == 0 and roll["same_bin"][3] is None
    assert roll["target_span"] == 0.


def test_reject_missing_and_inconsistent_samples():
    z = record()
    z["domain_contacts"] = np.ones((1, 3))
    with pytest.raises(ValueError, match="tracking"):
        coverage(z)
    z["arm_tracking_ok"] = False
    assert not coverage(z)["tracking_ok"]
    z["rows"][4, 0] = 5
    with pytest.raises(ValueError, match="clock"):
        coverage(z)


def test_concurrent_uses_signed_feedback_at_release():
    from workbench.research.analysis.go2_gen2_arm_coverage import concurrent

    z = record()
    z["rows"][:12, 56] = .8
    z["arm_measured"][12, 1] = z["arm_measured"][11, 1] - .01
    z["arm_tracking_ok"] = False
    stats = concurrent(z, 12)
    assert stats["drive"]["all_following"] == 11
    assert stats["braking_tail"]["all_commanded"] == 5
    assert stats["braking_tail"]["all_following"] == 4
    assert stats["braking_tail"]["first"] == 13
    assert stats["braking_tail"]["last"] == 16
    assert not stats["tracking_ok"]
    with pytest.raises(ValueError, match="release"):
        concurrent(z, 13)
