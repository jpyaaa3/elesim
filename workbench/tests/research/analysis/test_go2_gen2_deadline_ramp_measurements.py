"""Timing, ordering and truncation checks for the physical ramp comparison."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_ramp_pairs as pairs
from workbench.research.analysis.go2_gen2_deadline_braking_line import measure
from workbench.research.analysis.go2_gen2_deadline_clip_clock import motor


@pytest.mark.parametrize("release", [10, 11])
def test_command_area_and_max_drop_use_actual_controller_clock(release):
    log = np.zeros((48, 10))
    log[:, 0] = np.arange(len(log))
    log[::2, 2] = 1
    k = release+release%2
    log[1::2, 4:10] = 8.
    log[k-2:k+6:2, 4] = [1., .5, .4, .3]
    log[k-2:k+6:2, 7] = [1., .6, .4, .2]
    data = pairs.commands(log, release, k)
    assert data["ticks"] == list(range(k, release+24, 2))
    np.testing.assert_allclose(data["sum_change"], 0., atol=1.e-12)
    np.testing.assert_allclose(data["max_drop"], [[.5,0,0],[.4,0,0]])


def test_release_state_is_excluded_and_truncated_record_stays_incomplete():
    rows = np.zeros((25, 59))
    rows[:, 12] = 5.
    rows[1, 13] = 6.
    rows[2, 1] = .1
    full = pairs.physical(rows, 0, None, {"ok": False})
    assert full["low_ticks"] == full["longest_low_ticks"] == 23
    assert full["complete"] and full["distance_m"] == 0. and full["path_m"] == .2
    assert full["max_distance_m"] == .1
    cut = pairs.physical(rows, 0, 12, {"ok": False})
    assert cut["ticks"] == 12 and not cut["complete"] and not cut["stand"]
    assert not pairs.physical(rows, 24, None, {"ok": False})["reached"]


def fixed_robot():
    n = 30
    rows, samples = np.zeros((n+1, 59)), np.zeros((n+1, 21))
    rows[:, 0] = np.arange(n+1)
    rows[:, 3] = samples[:, 16] = .3
    samples[:, 17] = 1.
    rows[:, 10:14] = [100., 100., 0., 0.]
    rows[:, 44:56] = [.2,.1,0., .2,-.1,0., -.2,.1,0., -.2,-.1,0.]
    force = np.zeros((n, 4, 3))
    force[:, :2] = [-10., 0., 100.]
    writes, goals = np.zeros((n, 19)), np.zeros((n, 50))
    writes[:, 0] = 1.
    goals[:, 0] = np.arange(n)
    return dict(links=np.array(["base"]), held_ticks=np.arange(n+1), held_samples=samples,
                held_centers=np.zeros((1, 3)), g2_mass=np.array([20.]), rows=rows, write=writes,
                robust_targets=goals, robust_phase=np.full(n, "decel"), trace=np.zeros((n, 39)),
                gen2_reaction=force)


def test_ground_moment_sign_and_misaligned_forces():
    z = fixed_robot()
    m = measure(z, 5)
    assert m["static"] == m["projected"] == 200.
    np.testing.assert_allclose(m["impulse"], np.tile([-.2*200*.06, 0., .3*20*.06, -34*.06], (4,1)))
    z["gen2_reaction"][5, 0, 2] = 0.
    with pytest.raises(ValueError, match="force clock"):
        measure(z, 5)


def test_motor_validation_rejects_changed_write():
    z = fixed_robot()
    motor(z)
    z["write"][7, -1] += .01
    with pytest.raises(AssertionError):
        motor(z)
