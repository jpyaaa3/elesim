import numpy as np
import pytest

from workbench.research.analysis.go2_teacher96_preview import score


def trace():
    n = 26
    fb = np.zeros((n, 52))
    fb[:, 0] = .8
    fb[:, [12, 15]] = 90.
    mask = np.zeros((n, 4), dtype=bool)
    mask[1:, [0, 3]] = True
    active = np.zeros(n, dtype=bool)
    active[2] = True
    actions = np.zeros((n, 9))
    actions[2, 0] = 1.
    z = dict(teacher_action=actions, teacher_active=active, robust_feedback=fb,
             robust_phase=np.full(n, "walk"), teacher_support=mask,
             robust_targets=np.zeros((n, 50)))
    t = np.arange(12)[:, None]
    touch, release = [0, 1, 2, 0], [4, 12, 12, 3]
    c = (t >= touch) & (t < release)
    preview = dict(contacts=c, footholds=np.zeros((4,3)), touchdown=touch, release=release)
    load = np.zeros((12,4))
    for i in range(12):
        load[i] = np.minimum(1, load[i-1]+1/3.)*c[i]
    return z, [dict(k=2, status="finite", loads=load, forces=np.zeros((12,4,3)), preview=preview)]


def test_comparison_uses_actual_future_support_without_retroactive_execution():
    z, packets = trace()
    counts, errors = score(z, packets)
    assert counts["landing"] == counts["release"] == counts["stale"] == 1
    assert len(errors) == 11 and errors[-1]["preview"] == 4 and errors[-1]["held"] == 0
    assert errors[-1]["held_load_mae"] == 0. and errors[-1]["preview_load_mae"] == 1.
    assert errors[0]["preview_load_mae"] == pytest.approx(1/12.)
    z["teacher_action"][4, 0] = 1.
    with pytest.raises(ValueError, match="expiry"):
        score(z, packets)


def test_cannot_apply_load_before_contact_or_wrench_during_placement():
    z, packets = trace()
    packets[0]["loads"][0, 1] = .25
    with pytest.raises(ValueError, match="load ramp"):
        score(z, packets)
    z["robust_targets"][2,1] = 1.
    with pytest.raises(ValueError, match="authority"):
        score(z, packets)


def test_loaded_restart_rejects_stand_feet_misidentified_as_new_landings():
    z, packets = trace()
    z["robust_feedback"][1, 0] = 0.
    with pytest.raises(ValueError, match="restart transfer"):
        score(z, packets, loaded_restart=True)
