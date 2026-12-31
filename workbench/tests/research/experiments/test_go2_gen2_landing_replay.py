from hashlib import sha256
import json
from unittest.mock import Mock

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.tests.research.experiments.test_go2_gen2_bound308 import _terminal_record


COMBINED = dict(gen2_planted_ticks=0, gen2_reach_ticks=10, gen2_margin_choice=True)


@pytest.mark.parametrize("conflict", [{"gen2_debit_wait": 1}, {"gen2_hind_search": "half"},
                                      {"gen2_floor_release": "full24"}])
def test_refuse_conflicting_replay(conflict):
    with pytest.raises(ValueError, match="conflicting"):
        replay.inputs({"case": json.dumps(conflict)})


def test_replay_overlay_preserves_original_case():
    original = dict(case='{"n": 12}', write=object())
    overlay = replay.inputs(original)
    assert json.loads(overlay["case"]) == dict(n=12, **replay.OPTIONS)
    assert original["case"] == '{"n": 12}' and overlay["write"] is original["write"]


@pytest.mark.parametrize("profile", [
    {}, {"gen2_planted_ticks": 0}, {"gen2_planted_ticks": 2},
    {"gen2_reach_ticks": 10}, {"gen2_reach_ticks": 11}, {"gen2_margin_choice": True},
    COMBINED, {"gen2_bearing_hind": True}, dict(COMBINED, gen2_bearing_hind=True),
    dict(COMBINED, gen2_bearing_hind=True, gen2_brake_lead=1),
    {"gen2_planted_ticks": 0, "gen2_brake_lead": 2},
])
def test_release_is_requested_by_caller_only(profile):
    expected = {**replay.OPTIONS, **profile}
    for case in ({}, profile):
        data = replay.inputs({"case": json.dumps(case)}, profile=profile)
        assert json.loads(data["case"]) == expected
    assert json.loads(replay.inputs({"case": "{}"})["case"]) == replay.OPTIONS


@pytest.mark.parametrize("extra", [
    {"gen2_planted_ticks": 2}, {"gen2_reach_ticks": 11}, {"gen2_margin_choice": True},
    {"gen2_bearing_hind": True}, {"gen2_brake_lead": 1},
    {"gen2_turn_taper": True}, {"gen2_side_floor": True}, {"gen2_side_damping": True},
    {"gen2_turn_support": True},
])
def test_unrequested_release_in_archive(extra):
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(extra)})


def test_turn_taper_needs_explicit_loaded_brake():
    with pytest.raises(ValueError, match="turn taper requires"):
        replay.inputs({"case": "{}"}, profile={"gen2_turn_taper": True})
    profile = dict(COMBINED, gen2_brake_lead=1, gen2_bearing_hind=True,
                   gen2_trunk_reserve=True, gen2_hold_damping=True,
                   gen2_measured_reserve=True, gen2_transfer_drift=True,
                   gen2_stance_load=True, gen2_turn_taper=True)
    data = replay.inputs({"case": "{}"}, profile=profile)
    assert json.loads(data["case"]) == {**replay.OPTIONS, **profile}


def test_side_floor_requires_taper_and_only_changes_the_lateral_fallback():
    from workbench.research.analysis.go2_gen2_stand_trim import brake
    from workbench.research.experiments.go2_floor_return import FloorReturn

    ref, raw = _terminal_record("cts")
    taper = dict(COMBINED, gen2_brake_lead=1, gen2_bearing_hind=True,
                 gen2_trunk_reserve=True, gen2_hold_damping=True,
                 gen2_measured_reserve=True, gen2_transfer_drift=True,
                 gen2_stance_load=True, gen2_turn_taper=True)
    profile = dict(taper, gen2_side_floor=True)
    for missing in ("gen2_turn_taper", "gen2_stance_load", "gen2_transfer_drift"):
        with pytest.raises(ValueError):
            replay.inputs(raw, profile={k: v for k, v in profile.items() if k != missing})
    for invalid in (False, 1):
        with pytest.raises(ValueError, match="invalid brake profile"):
            replay.inputs(raw, profile=dict(taper, gen2_side_floor=invalid))
    data = replay.inputs(raw, profile=profile)
    case = json.loads(data["case"])
    assert data.pop("_side_floor_profile") is True
    with pytest.raises(ValueError, match="unrequested side floor"):
        replay.check(data, ref, bound308=True)

    def floor(config, command):
        controller = brake(config, ref, raw["stand"], np.array(command))
        return getattr(controller, "floor_return", None)

    left = floor(case, [0., .35, .8])
    right = floor(case, [0., -.35, 0.])
    assert isinstance(left, FloorReturn) and isinstance(right, FloorReturn) and left is not right
    original = json.loads(replay.inputs(raw, profile=taper)["case"])
    assert floor(original, [0., .35, .8]) is None
    assert floor(dict(case, lateral_stop=case["event_stop"]), [0., .35, .8]) is None
    for command in ([.8, 0., .8], [-.8, .35, .8], [0., 0., .8], [0., 0., 0.]):
        assert floor(case, command) is None


def test_side_damping_only_wraps_the_requested_floor_fallback(monkeypatch):
    from workbench.research.analysis.go2_gen2_stand_trim import brake
    from workbench.research.experiments import go2_gen2_side_damping as damping
    from workbench.research.experiments.go2_floor_return import FloorReturn
    from workbench.research.experiments.go2_gen2_loaded_gait import LastStep

    ref, raw = _terminal_record("cts")
    floor = dict(COMBINED, gen2_brake_lead=1, gen2_bearing_hind=True,
                 gen2_trunk_reserve=True, gen2_hold_damping=True,
                 gen2_measured_reserve=True, gen2_transfer_drift=True,
                 gen2_stance_load=True, gen2_turn_taper=True, gen2_side_floor=True)
    profile = dict(floor, gen2_side_damping=True)
    with pytest.raises(ValueError, match="requires side floor"):
        replay.inputs(raw, profile={k: v for k, v in profile.items() if k != "gen2_side_floor"})
    for invalid in (False, 1):
        with pytest.raises(ValueError, match="invalid brake profile"):
            replay.inputs(raw, profile=dict(floor, gen2_side_damping=invalid))
    data = replay.inputs(raw, profile=profile)
    case = json.loads(data["case"])
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs(data, profile=floor)
    assert data.pop("_side_damping_profile") is True
    with pytest.raises(ValueError, match="unrequested side damping"):
        replay.check(data, ref, bound308=True)

    factory = Mock(wraps=damping.damp_side)
    monkeypatch.setattr(damping, "damp_side", factory)
    old = json.loads(replay.inputs(raw, profile=floor)["case"])
    assert type(brake(old, ref, raw["stand"], np.array([0., .35, .8]))) is LastStep
    brake(dict(case, lateral_stop=case["event_stop"]), ref, raw["stand"], np.array([0., .35, .8]))
    for command in ([.8, 0., .8], [-.8, .35, .8], [0., 0., .8], [0., 0., 0.]):
        brake(case, ref, raw["stand"], np.array(command))
    factory.assert_not_called()
    for vy in (.35, -.35):
        controller = brake(case, ref, raw["stand"], np.array([0., vy, .8]))
        factory.assert_called_once_with(LastStep)
        assert isinstance(controller, LastStep) and type(controller) is not LastStep
        assert isinstance(controller.floor_return, FloorReturn)
        factory.reset_mock()


def test_turn_support_rejects_incomplete_or_self_selected_profiles():
    ref, raw = _terminal_record("cts")
    prior = dict(COMBINED, gen2_brake_lead=1, gen2_bearing_hind=True,
                 gen2_trunk_reserve=True, gen2_hold_damping=True,
                 gen2_measured_reserve=True, gen2_transfer_drift=True,
                 gen2_stance_load=True, gen2_turn_taper=True, gen2_side_floor=True,
                 gen2_side_damping=True)
    profile = dict(prior, gen2_turn_support=True)
    for missing in ("gen2_turn_taper", "gen2_side_damping"):
        with pytest.raises(ValueError, match="turn support profile requires"):
            replay.inputs(raw, profile={k: v for k, v in profile.items() if k != missing})
    for invalid in (False, 1):
        with pytest.raises(ValueError, match="invalid brake profile"):
            replay.inputs(raw, profile=dict(prior, gen2_turn_support=invalid))
    data = replay.inputs(raw, profile=profile)
    with pytest.raises(ValueError, match="unrequested brake option gen2_turn_support"):
        replay.inputs(data, profile=prior)
    assert data.pop("_turn_support_profile") is True
    with pytest.raises(ValueError, match="unrequested turn support"):
        replay.check(data, ref, bound308=True)


@pytest.mark.parametrize("profile", [
    {"gen2_planted_ticks": False}, {"gen2_planted_ticks": 1}, {"gen2_reach_ticks": 10.},
    {"gen2_reach_ticks": 9}, {"gen2_margin_choice": 1}, {"gen2_margin_choice": False},
    {"gen2_bearing_hind": 1}, {"gen2_bearing_hind": False},
    {"gen2_brake_lead": 1}, {"gen2_planted_ticks": 2, "gen2_brake_lead": 2},
    dict(COMBINED, gen2_brake_lead=True), dict(COMBINED, gen2_brake_lead=3),
    {"gen2_brake_clock": "physical"}, {"event_stop": {}}, [],
])
def test_refuse_unknown_or_ambiguous_profile(profile):
    with pytest.raises(ValueError, match="profile"):
        replay.inputs({"case": "{}"}, profile=profile)


@pytest.mark.parametrize("edits", [{"gen2_planted_ticks": False}, {"gen2_reach_ticks": 11},
                                   {"gen2_margin_choice": 1}])
def test_reject_different_recorded_release(edits):
    with pytest.raises(ValueError, match="conflicting"):
        replay.inputs({"case": json.dumps(edits)}, profile=COMBINED)


def test_digest_checked_record_replays_only_with_its_requested_profile(tmp_path):
    ref, data = _terminal_record("cts")
    data["case"] = json.dumps({**json.loads(data["case"]), **COMBINED})
    path = tmp_path/"record.npz"
    np.savez(path, **data)
    digest = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="unrequested"):
        replay.audit_file(path, digest, ref)
    result = replay.audit_file(path, digest, ref, profile=COMBINED)
    assert result["ticks"] == len(data["terminal_trace"]) and result["sha256"] == digest


def test_two_shard_report_copies_the_requested_profile(tmp_path, monkeypatch):
    stand = tmp_path/"stand.npz"
    np.savez(stand, feet=np.zeros((4, 3)))
    monkeypatch.setattr(replay, "STAND_FILE", stand)
    monkeypatch.setattr(replay, "STAND", sha256(stand.read_bytes()).hexdigest())
    check = Mock(return_value={"ticks": 2})
    monkeypatch.setattr(replay, "audit_file", check)
    records = {}
    for i in range(2):
        trials = tmp_path/f"jobs-test{i}"/"optimized/work/trials"
        (trials/"results").mkdir(parents=True)
        files = {}
        for j in range(72):
            key = f"{i}-{j}"
            (trials/"results"/f"{key}.npz").touch()
            files[f"{key}.npz"] = key
            records[key] = {"sha256": key}
        (trials/"receipt.json").write_text(json.dumps({"files": files}))
    profile = COMBINED.copy()
    result = replay.audit(tmp_path, "test", {"records": records}, profile=profile)
    profile.clear()
    assert result["ticks"] == 288 and check.call_count == 144
    assert all(call.kwargs["profile"] == COMBINED for call in check.call_args_list)
    assert json.loads(json.dumps(result))["options"] == {**replay.OPTIONS, **COMBINED}
    result["options"].clear()
    assert replay.OPTIONS["gen2_brake_clock"] == "cts"


def test_reject_incomplete_panel_and_changed_record(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        replay.audit(tmp_path, "test", {"records": {}})
    path = tmp_path/"sample.npz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed record"):
        replay.audit_file(path, "0"*64, {})
