"""Check the public yaw reversals against the independent 100 Hz scoring clock."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_robust_acceptance_trials import check_condition, movement
from workbench.research.experiments.go2_gen2_surface_phase_path import commanded_path
from workbench.research.support import go2_gen2_turn_panel as panel
from workbench.research.support.go2_gen2_criteria import RANDOM
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


@pytest.fixture(scope="module")
def inputs():
    original = registered_inputs()
    cases = panel.materialize(original)
    return original, cases


def test_frozen_plant_and_distinct_scenes(inputs):
    original, cases = inputs
    assert tuple(panel.phase._source(c) for c in original) == tuple(panel.phase.ROWS)
    assert panel.phase._digest(cases) == "d3106c199662064c42deeae2ec1459a304da97945e629ab47ee3825790b1e7e9"
    assert tuple(c["key"] for c in cases) == panel.COMMANDS * 2
    assert len({c["scene"] for c in original + cases}) == 32
    assert len({c["switch"][0][0] % 48 for c in cases}) == 16
    sources = {(c["seed"], c["key"]): c for c in original}
    for index, case in enumerate(cases):
        source = sources[case["seed"], case["key"]]
        assert panel.restore(case) == source
        assert ("gen2_brake_sweep" in case) == (index < 8)
        assert case["gen2_carry"]["expected"]["payload"]["mass_kg"] == .5
        assert not {"train_block", "robust", "gen2_screen", "ablate", "cmd"} & case.keys()
        assert all(case[k] == v for k, v in source.items() if k not in ("scene", "name"))
        assert case["gen2_carry"] is not source["gen2_carry"]
        # Reconstruct the physical hash from all four axes and the
        # independently sampled requests through the final arm movement.
        last = source.get("gen2_brake_sweep", {}).get("last", source["n"]-1)
        q = commanded_path(source)[181:182+last]
        physical = dict(case, gen2_probe=dict(case["gen2_probe"], q=q), n=len(q))
        if physical.pop("gen2_brake_sweep", None):
            physical["switch"] = case["switch"] + [[case["n"], [0., 0., 0.]]]
        assert panel.scene_id(physical) == case["scene"]


def _ideal_body(request):
    yaw = np.r_[0., np.cumsum(request[:-1, 2])*.01]
    mid = .5*(yaw[:-1]+yaw[1:])
    world = (request[:-1, 0]+1j*request[:-1, 1])*np.exp(1j*mid)
    rows = np.zeros((len(yaw), 59))
    rows[1:, 1] = np.cumsum(world.real)*.01
    rows[1:, 2] = np.cumsum(world.imag)*.01
    rows[:, 6] = np.degrees(yaw)
    rows[:, 56:] = request
    return rows


def test_signed_tracking_windows_and_hold(inputs):
    for case in inputs[1]:
        n, tail = case["n"], case["tail"]
        (at, target), = case["switch"]
        assert at % 2 == 0 and 80 <= at <= 300 and 80 <= n-at <= 300
        u = commanded(case, n+tail)
        assert np.array_equal(u[0], panel.velocity(case["key"]))
        assert np.array_equal(target, u[0]*[1, 1, -1])
        assert (u[:at] == u[0]).all() and (u[at:n] == target).all() and not u[n:].any()
        assert np.count_nonzero(np.ptp(commanded_path(panel.restore(case))[181+at-1:181+at+2], axis=0)) == 4
        rows = _ideal_body(u)
        ready = (np.arange(len(rows)) == 0) | (np.arange(len(rows)) > n)
        score, errors = movement(rows, case, ready, rules=RANDOM)
        assert not errors
        assert [(w["start"], w["end"]) for w in score["windows"]] == [(at-50, at), (n-50, n)]
        assert score["tracking_error"] < 1.e-8
        rows[at+1, 1:3] = rows[at, 1:3]
        _, errors = movement(rows, case, ready, rules=RANDOM)
        assert (at+1, "interruption") in errors
        with pytest.raises(ValueError, match="changed command"):
            check_condition(case, panel.restore(case), tail=tail)


@pytest.mark.parametrize("change", ["odd", "clock", "extra", "straight", "release", "stale", "role"])
def test_no_unbound_drive_or_actor(inputs, change):
    c = deepcopy(inputs[1][0])
    if change == "odd":
        c["switch"][0][0] += 1
    elif change == "clock":
        c["switch"][0][0] += 2
    elif change == "extra":
        c["switch"].append([345, [0., 0., 0.]])
    elif change == "straight":
        c["switch"][0][1][2] = 0.
    elif change == "release":
        c["n"] -= 1
    elif change == "stale":
        c["scene"] = panel.restore(c)["scene"]
    else:
        c["gen2_screen"] = "dr226101"
    with pytest.raises(ValueError):
        panel.restore(c)


def test_no_duplicate_reordered_or_exposed_sources(inputs):
    source, cases = inputs
    with pytest.raises(ValueError):
        panel.materialize(source[::-1])
    with pytest.raises(ValueError):
        panel.materialize(source[:-1] + source[:1])
    with pytest.raises(ValueError):
        panel.materialize(source, exposed=[cases[-1]["scene"]])
    with pytest.raises(ValueError):
        panel.materialize(source, exposed=["invalid"])
