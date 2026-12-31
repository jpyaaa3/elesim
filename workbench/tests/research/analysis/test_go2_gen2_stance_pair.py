"""Readiness is measured on both sides of departure and protection stops."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_gen2_stance_pair import measure, STAND_FILE


def history():
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    rows = np.zeros((501, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 1:4] = stand["body"]
    rows[:, 4:7] = np.rad2deg(stand["rpy"])
    rows[:, 9] = 1.
    rows[:, 10:14] = [76, 71, 31, 26]
    rows[:, 20:32] = stand["joints"]
    local = Rotation.from_euler("xyz", stand["rpy"]).apply(stand["feet"])
    rows[:, 44:56] = (local+stand["body"]).ravel()
    return rows, stand, dict(ticks=500, release=200, fault="", violations=[])


def test_pitch_bias_and_guard_are_counted_separately():
    rows, stand, score = history()
    rows[0, 5] += 1.36
    rows[0, 9] = 0.
    score["violations"].append([0, "preparation"])
    rows[401, 9] = rows[401, 13] = 0.
    result = measure(rows, stand, 200, score)
    assert not result["prepared"] and result["initial_pitch_deg"] == pytest.approx(1.36)
    assert result["final_hold"] == 99 and not result["stop100"]
    rows[401, 9], rows[401, 13] = 1., 26.
    rows[400, 9] = rows[400, 13] = 0.
    assert measure(rows, stand, 200, score)["stop100"]


def test_interrupted_history_never_proves_hold():
    rows, stand, score = history()
    score.update(fault="unloaded_stand", ticks=499)
    result = measure(rows[:-1], stand, 200, score)
    assert result["final_hold"] == 0 and result["final_pitch_deg"] is None
    rows[5, 9] = 0.
    with pytest.raises(ValueError):
        measure(rows[:-1], stand, 200, score)
