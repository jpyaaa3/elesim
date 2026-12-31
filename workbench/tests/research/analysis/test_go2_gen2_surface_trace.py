"""Synthetic surface records exercise the 10 ms pre-step and post-step clocks."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface as surface


def record(before=.65, after=.95, name="test"):
    tail = 220 if before == after == .8 else 300
    n = 4+tail
    config = dict(normal=[0., -1.], offset_m=.2, before=before, after=after)
    case = dict(name=name, key="WQ", n=4, tail=tail, gen2_surface=config)
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:4, 56:] = [.8, 0., .8]
    rows[:, 10:14] = [19., 31., 37., 47.]
    # World y at the boundary is classified on the new side. Only FL
    # crosses and returns. Body x and yaw are deliberately uncorrelated.
    rows[:, 1] = np.arange(n+1)*.004
    rows[:, 6] = np.arange(n+1)
    rows[1:4, 45] = [-.19, -.2, -.21]
    material = np.full((n, 4), before, dtype=np.float32)
    material[2:4, 0] = after
    reaction = np.zeros((n, 4, 3))
    reaction[:, :, 2] = rows[1:, 10:14]
    reaction[:, :, 1] = 2.
    return dict(case=json.dumps(case), rows=rows, write=np.zeros((n, 19)), fault="",
                gen2_material=material, gen2_reaction=reaction, mu=np.full(4, .8))


def test_world_recrossing_and_force_timing():
    z = record()
    z["gen2_reaction"][2, 0] = [3., 4., 20.]
    z["rows"][3, 10] = 20.
    result = surface.analyze(z, json.loads(z["case"]))
    json.dumps(result, allow_nan=False)
    assert result["reached"] and result["loaded_both"] == ["FL"]
    assert result["crossings"] == 2 and result["recrossings"] == 1
    foot = result["feet"]["FL"]
    assert foot["after"]["loaded_ticks"] == 2
    assert foot["after"]["peak_traction"]["traction"] == .25
    first, back = foot["crossings"]
    assert first["tick"] == 2 and first["time_s"] == .02 and first["to"] == "after"
    assert first["center_speed_m_s"] == pytest.approx(1.)
    assert first["xy_m"] == [0., -.2]
    assert back["tick"] == 4 and back["to"] == "before"
    assert back["previous"]["mu"] == pytest.approx(.95)


def test_airborne_crossing_or_split_stance_does_not_prove_delivery():
    z = record()
    z["gen2_reaction"][2:4, 0, 2] = z["rows"][3:5, 10] = 5.
    z["rows"][:, 48] = -.25
    z["gen2_material"][:, 1] = .95
    result = surface.analyze(z)
    assert not result["reached"] and not result["loaded_both"]
    assert result["feet"]["FR"]["after"]["loaded_ticks"] == 304
    assert result["feet"]["FL"]["after"]["loaded_ticks"] == 0
    assert result["feet"]["FL"]["crossings"][0]["traction"] is None


def test_short_fault_keeps_observed_motion():
    z = record()
    for field in ("gen2_material", "gen2_reaction", "rows", "write"):
        z[field] = z[field][:-300]
    with pytest.raises(ValueError, match="timeline"):
        surface.analyze(z)
    z["fault"] = "lost_support"
    result = surface.analyze(z)
    assert result["ticks"] == 4 and result["crossings"] == 1
    assert not result["complete"] and result["fault"] == z["fault"]


@pytest.mark.parametrize("field, value", [("normal", [0., 0.]), ("normal", [1., 1.]),
                                         ("after", .951), ("before", .649)])
def test_invalid_material(field, value):
    z = record()
    case = json.loads(z["case"])
    case["gen2_surface"][field] = value
    z["case"] = json.dumps(case)
    with pytest.raises(ValueError, match="normal"):
        surface.analyze(z)


@pytest.mark.parametrize("error", ["settle", "geoms", "reaction", "nan", "tick", "plan"])
def test_no_inferred_or_shifted_sampling(error):
    z = record()
    case = json.loads(z["case"])
    if error == "settle":
        z["mu"][1] = .95
    elif error == "geoms":
        z["gen2_material"] = np.roll(z["gen2_material"], 1, axis=0)
    elif error == "reaction":
        z["rows"][2, 10] += 20.
        z["gen2_reaction"][2, 0, 2] += 20.
    elif error == "nan":
        z["gen2_reaction"][2, 0, 1] = np.nan
    elif error == "tick":
        z["rows"][1, 0] = 0.
    elif error == "plan":
        case["gen2_surface"]["after"] = .9
    with pytest.raises(ValueError):
        surface.analyze(z, case)


def controls():
    return record(.65, .65, "control"), record(.65, .65, "repeat")


def test_material_change_alone_is_not_response():
    a, (b, twin) = record(), controls()
    x = surface.compare(a, b, twin)
    assert not x["response_observed"] and not x["promote"]
    assert x["first_material_tick"] == x["first_changed_load_tick"] == 2
    assert x["changed_loaded_samples"] == 2 and x["threshold_n"] == .0001
    a["gen2_reaction"][2:4, 0, 1] += .05
    a["rows"][3, 44] += .0002
    x = surface.compare(a, b, twin)
    assert x["response_observed"] and x["center_delta_mm"]["FL"] == pytest.approx(.2)
    assert x["tangent_rms_delta_n"] == pytest.approx(.05)
    twin["gen2_reaction"][:, :, 0] += .02
    x = surface.compare(a, b, twin)
    assert not x["response_observed"] and x["threshold_n"] == pytest.approx(.06)


@pytest.mark.parametrize("mu", [.65, .744, .856, .95])
def test_uniform_change_at_first_step_against_shorter_flat_twin(mu):
    a, b, twin = record(mu, mu), record(.8, .8, "base"), record(.8, .8, "repeat")
    assert surface.analyze(b)["crossings"] == 0
    a["gen2_reaction"][:, 2, 0] = 3.
    result = surface.compare(a, b, twin)
    assert result["first_material_tick"] == 0 and result["shared_ticks"] == 224
    assert result["response_observed"] and not result["target"]["boundary"]


@pytest.mark.parametrize("field", ["state", "write", "force", "control", "clone", "twin", "cmd"])
def test_comparison_requires_identical_initialization_and_inputs(field):
    a, (b, twin) = record(), controls()
    if field == "state":
        a["rows"][2, 14] = .001
    elif field == "write":
        a["write"][2, 7] = .001
    elif field == "force":
        a["gen2_reaction"][1, 0, 0] = 1.
    elif field == "control":
        b, twin = record(.8, .8), record(.8, .8)
    elif field == "clone":
        twin = b
    elif field == "twin":
        twin["rows"][-1, 1] += 1.e-6
    elif field == "cmd":
        a["rows"][3, 56] = -.8
    with pytest.raises(ValueError):
        surface.compare(a, b, twin)


def exposure(z):
    result = surface.exposure(z, json.loads(str(z["case"])))
    json.dumps(result, allow_nan=False)
    return result


def test_motion_exposure_separates_loaded_stances_from_return_to_stand():
    z = record()
    result = exposure(z)
    assert result["complete"] and result["reached"] and result["active_ticks"] == 4
    assert result["transitioned_feet"] == ["FL"]
    foot = result["feet"]["FL"]
    assert foot["crossing_ticks"] == [2, 4] and foot["loaded_crossing_ticks"] == [2]
    assert foot["transitions"] == [dict(from_tick=1, loaded_tick=2, response_tick=3,
                                        to="after", continuous=True)]
    assert foot["active_before_ticks"] == foot["active_after_ticks"] == 2
    assert [(s["start_tick"], s["end_tick"]) for s in foot["segments"]] == [(0, 2), (2, 4)]
    assert foot["segments"][0]["loaded_center_travel_mm"] == pytest.approx(10.)
    assert result["feet"]["RR"]["active_after_ticks"] == 0
    z["gen2_reaction"][:2, 0, 2] = z["rows"][1:3, 10] = 5.
    # Contact across the return boundary only happens after release.
    assert surface.analyze(z)["reached"]
    assert not exposure(z)["reached"]


def test_swing_can_land_on_the_other_surface_but_cannot_confirm_it_alone():
    z = record()
    z["gen2_reaction"][2, 0, 2] = z["rows"][3, 10] = 0.
    result = exposure(z)
    foot = result["feet"]["FL"]
    assert result["reached"] and not foot["loaded_crossing_ticks"]
    assert foot["transitions"][0]["loaded_tick"] == 3
    assert not foot["transitions"][0]["continuous"]
    assert foot["segments"][1]["loaded_center_travel_mm"] == 0.
    z["gen2_reaction"][3, 0, 2] = z["rows"][4, 10] = 5.
    assert not exposure(z)["reached"]


def test_mirrored_world_geometry_and_leg_order_are_verified_independently():
    z = record()
    c = json.loads(z["case"])
    c["key"] = "WE"
    c["gen2_surface"]["normal"][1] *= -1
    z["case"] = json.dumps(c)
    z["rows"][:, 58] *= -1
    order = [1, 0, 3, 2]
    points = z["rows"][:, 44:56].reshape(-1, 4, 3)
    points[:] = points[:, order] * [1., -1., 1.]
    z["rows"][:, 10:14] = z["rows"][:, 10:14][:, order]
    z["gen2_reaction"] = z["gen2_reaction"][:, order] * [1., -1., 1.]
    with pytest.raises(ValueError, match="world material"):
        exposure(z)
    z["gen2_material"] = z["gen2_material"][:, order]
    result = exposure(z)
    assert result["transitioned_feet"] == ["FR"]
    assert result["feet"]["FR"]["segments"][1]["xy_m"] == [0., .2]


def test_same_foot_must_see_both_regions_during_uninterrupted_motion():
    z = record()
    c = json.loads(z["case"])
    c["switch"] = [[1, [0., 0., 0.]], [2, [.8, 0., .8]]]
    z["case"] = json.dumps(c)
    z["rows"][1, 56:] = 0.
    result = exposure(z)
    assert result["feet"]["FL"]["active_before_ticks"] == 1
    assert result["feet"]["FL"]["active_after_ticks"] == 2
    assert not result["reached"]


def test_uniform_delivery_requires_every_foot_loaded_in_motion():
    z = record(.744, .744)
    assert exposure(z)["reached"]
    z["gen2_reaction"][:4, 3, 2] = z["rows"][1:5, 13] = 5.
    result = exposure(z)
    assert not result["reached"] and result["feet"]["RR"]["loaded_ticks"] == 300
    assert result["feet"]["FL"]["crossing_ticks"] == []
    assert len(result["feet"]["FL"]["segments"]) == 1


@pytest.mark.parametrize("steps, reached", [(0, False), (2, False), (3, True)])
def test_early_fault_does_not_erase_or_invent_loaded_history(steps, reached):
    z = record()
    z["rows"] = z["rows"][:steps+1]
    for k in ("gen2_material", "gen2_reaction", "write"):
        z[k] = z[k][:steps]
    if not steps:
        z["write"] = np.asarray([])
    z["fault"] = np.asarray("body_envelope")
    result = exposure(z)
    assert result["reached"] is reached and result["ticks"] == steps
    assert not result["complete"] and result["fault"] == "body_envelope"


def test_only_registered_training_can_truncate_without_a_fault():
    z = record()
    for k in ("gen2_material", "gen2_reaction", "rows", "write"):
        z[k] = z[k][:-300]
    c = dict(json.loads(z["case"]), training_limit=4)
    z["case"] = json.dumps(c)
    with pytest.raises(ValueError, match="training limit"):
        exposure(z)
    z["case"] = json.dumps(dict(c, train_block=1, split="train"))
    result = exposure(z)
    assert result["reached"] and not result["complete"] and not result["fault"]


def test_compressed_worker_record_can_be_audited_without_pickle():
    from io import BytesIO

    z = record()
    with BytesIO() as raw:
        np.savez_compressed(raw, **z)
        raw.seek(0)
        with np.load(raw, allow_pickle=False) as restored:
            assert exposure(restored) == exposure(z)


def test_public_and_expanded_case_must_have_the_same_physical_schedule():
    z = record()
    public = json.loads(z["case"])
    actual = dict(public, name="base-test", boot=True, gen2_stage_two=True, gen2_screen="base")
    z["case"] = json.dumps(actual)
    assert surface.exposure(z, public) == surface.exposure(z, actual)
    with pytest.raises(ValueError, match="plan mismatch"):
        surface.exposure(z, dict(public, seed=12))
    z["rows"][3, 58] = 0.
    with pytest.raises(ValueError, match="command timeline"):
        exposure(z)


@pytest.mark.parametrize("field, value", [
    ("fault", np.asarray([""])), ("fault", 1.), ("gen2_material", np.zeros((304, 1))),
    ("gen2_reaction", np.zeros((304, 3, 4))), ("write", np.zeros(304)),
    ("rows", np.zeros((304, 59))), ("mu", np.full((1, 4), .8)),
])
def test_invalid_surface_evidence_cannot_enter_exposure(field, value):
    z = record()
    z[field] = value
    with pytest.raises(ValueError):
        exposure(z)
    del z[field]
    with pytest.raises(ValueError):
        exposure(z)
