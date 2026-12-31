"""Synthetic post-step measurements on real phase790 target and material clocks."""
from io import BytesIO
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_grip_sweep as grip
from workbench.research.analysis import go2_gen2_phase_motion as audit
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.support.go2_gen2_surface_schedule import scenes


@pytest.fixture(scope="module")
def inputs():
    return {c["key"]: c for c in scenes(226101, 2, four_axis=True, phase_varied=True)}


@pytest.fixture
def film(monkeypatch):
    # A synthetic link log cannot establish filmed gravity. Only the real
    # Genesis replay has the post-command, pre-substep poses for that check.
    monkeypatch.setattr(audit, "filmed_gravity", lambda *args: None)


def record(c, stop=None):
    release = c["n"]
    ticks = release+c["tail"] if stop is None else stop
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:, 3] = .3
    rows[:, 10:14] = 50.
    rows[:, 56:] = commanded(c, ticks)
    reaction = np.zeros((ticks, 4, 3))
    reaction[:, :, 2] = 50.
    write = np.zeros((ticks, 19))
    write[:, 0] = 1.
    write[release+24:, 1] = 1.
    trace, timing = np.zeros((ticks, 39)), np.zeros((ticks, 4))
    trace[:release+1, 0] = .8
    timing[::2, 0] = .1
    cfg = c["gen2_carry"]
    model = ET.fromstring(cfg["robot_xml"])
    names = [link.get("name") for link in model.findall("link")]
    inertial = grip._unloaded(model, names)
    path = audit.commanded_path(c)
    size = ticks+181
    samples = np.zeros((size, 14+7*len(names)))
    samples[:, :12] = np.repeat(path[:size], [1, 1, 5, 5], axis=1)
    xyz = samples[:, 14:14+3*len(names)].reshape(size, -1, 3)
    xyz[:, :, 2] = .3
    for j, name in enumerate(names):
        if name.startswith(("node", "gripper")):
            xyz[:, j, 2] += .5
    samples[:, 14+3*len(names)::4] = 1.
    z = dict(case=np.array(json.dumps(dict(c, boot=True))), rows=rows, write=write,
             timing=timing, trace=trace, stages=np.full(ticks+1, "transfer"),
             entry=release+24 if ticks > release+24 else -1,
             gen2_material=np.full((ticks, 4), c["gen2_surface"]["before"]),
             gen2_reaction=reaction, mu=np.full(4, .8), held_samples=samples,
             held_ticks=np.arange(size)-180, held_model=cfg["expected"]["model_sha256"],
             links=np.asarray(names), arm_joint_names=np.asarray(grip.ARM_ORDER),
             held_centers=inertial["centers"], held_tensors=inertial["tensors"],
             held_live=inertial["tensors"].copy(), g2_mass=inertial["mass"],
             domain_mass=inertial["mass"].sum(), domain_contacts=np.empty((0, 3), dtype=int),
             arm_log=np.zeros((ticks, 3, 14)), fault=np.array("" if stop is None else "body_envelope"))
    if not ticks:
        return z
    info, _ = grip._plant(cfg, z)
    q = np.vstack([path[181:], path[-1]])[:ticks+1]
    g, motion = audit.compile_table(cfg["robot_xml"], info, q)
    _, speed, _ = audit.joint_series(q)
    support = np.zeros((size, 17))
    support[:, 2] = 1.
    support[:180, 3:] = g[0, :, 2]
    support[180:, 3:] = g[:, :, 2]+motion+audit.passive_replay("carriage", speed, info)
    z["arm_log"][:, 1] = support[180:-1, 3:]
    z.update(arm_target=q[:-1], arm_measured=samples[181:, :12].copy(), arm_tracking_ok=True,
             arm_max_ratio=0., g2_support=support, g2_basis=g[0],
             g2_passive=np.stack([info["damping"], info["frictionloss"]]),
             g2_motion=np.c_[np.arange(ticks), np.any(speed[:-1], axis=1), np.ones(ticks)])
    return z


@pytest.mark.parametrize("key,overlap", [("WQ", True), ("DQ", False)])
def test_archive_and_two_braking_clocks(inputs, film, key, overlap):
    c = inputs[key]
    data = BytesIO()
    np.savez(data, **record(c))
    data.seek(0)
    with np.load(data, allow_pickle=False) as z:
        result = audit.analyze(c, z)
    assert result["motion_verified"] and result["support_model_replayed"] and not result["promote"]
    assert result["simultaneous"] and result["reached"] and len(result["axes"]) == 4
    assert result["exposure"]["outward"]["all_following"] == 210
    assert result["exposure"]["returning"]["all_following"] == 210
    assert result["overlap_planned"] is result["braking_overlap"] is overlap
    if overlap:
        assert result["planned_post_ticks"] == 100
        assert result["release_240ms"]["ticks"] == 24
        assert min(result["release_240ms"]["minimum_along_command_fraction"]) > .19
        assert result["exposure"]["measured_crossing"]["after_ticks"] == 101
        assert result["brake_clock"] == dict(request=514, reduced=515, dispatch=516, landing=538)
        assert result["active_ramp"]["all_following"] == 22
    else:
        assert not result["active_ramp"]["all_commanded"]
        assert result["release_240ms"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("stop", [0, 100, 514, 515, 554, 639])
def test_fault_prefix_never_completes(inputs, film, stop):
    c = inputs["WQ"]
    result = audit.analyze(c, record(c, stop))
    assert result["observed_ticks"] == stop and result["fault"] == "body_envelope"
    assert not result["complete"] and not result["motion_verified"]
    assert result["exposure"]["release_observed"] is (stop > 514)
    assert result["braking_overlap"] is (stop > 538)
    assert result["release_240ms"]["ticks"] == min(24, max(0, stop-514))


@pytest.mark.parametrize("key", ["case", "arm_target", "arm_measured", "held_samples", "g2_motion",
                                 "arm_log", "g2_support", "g2_passive", "timing", "entry", "trace"])
def test_missing_evidence(inputs, film, key):
    c = inputs["WQ"]
    z = record(c)
    del z[key]
    with pytest.raises(ValueError):
        audit.analyze(c, z)


def test_missing_film_fails(inputs):
    c = inputs["WQ"]
    with pytest.raises(ValueError):
        audit.analyze(c, record(c))


@pytest.mark.parametrize("key,index", [("arm_target", (514, 0)), ("arm_measured", (514, 0)),
                                       ("held_ticks", 0), ("g2_motion", (514, 1)),
                                       ("gen2_material", (514, 0)), ("rows", (514, 56)),
                                       ("write", (538, 1)), ("timing", (515, 0))])
def test_desynchronized_evidence(inputs, film, key, index):
    c = inputs["WQ"]
    z = record(c)
    z[key][index] += 1
    with pytest.raises(ValueError):
        audit.analyze(c, z)


def test_consistent_but_unphysical_effort(inputs, film):
    c = inputs["WQ"]
    z = record(c)
    z["arm_log"][514, 1, 0] += .5
    z["g2_support"][180+514, 3] += .5
    with pytest.raises(ValueError):
        audit.analyze(c, z)


def test_crossing_is_not_dispatch(inputs, film):
    c = inputs["WQ"]
    z = record(c)
    z["trace"][:, 0] = .8
    result = audit.analyze(c, z)
    assert result["exposure"]["measured_crossing"]["continuous"]
    assert not result["braking_overlap"] and not result["motion_verified"]


def test_stalled_linear_axis_at_release(inputs, film):
    c = inputs["WQ"]
    z = record(c)
    n = c["n"]
    z["arm_measured"][n, 0] = z["held_samples"][181+n, 0] = z["arm_measured"][n-1, 0]
    z["arm_max_ratio"] = abs(z["arm_measured"][n, 0]-z["arm_target"][n, 0])/.001
    result = audit.analyze(c, z)
    assert result["tracked"] and result["reached"] and result["braking_overlap"]
    assert not result["exposure"]["measured_crossing"]["continuous"]
    assert result["release_240ms"]["minimum_along_command_fraction"][0] == 0.
    assert not result["motion_verified"]


@pytest.mark.parametrize("failure", ["contact", "settle", "servo"])
def test_real_motion_without_verified_bounds_fails(inputs, film, failure):
    c = inputs["WQ"]
    z = record(c)
    if failure == "contact":
        z.update(domain_contacts=np.asarray([[515, 1, 2]]), arm_tracking_ok=False)
    elif failure == "settle":
        z["held_samples"][5, 0] += .002
    else:
        z["arm_log"][516, 1, 0] += .01
    result = audit.analyze(c, z)
    assert result["complete"] and result["reached"] and result["braking_overlap"]
    assert not result["motion_verified"]


@pytest.mark.parametrize("role", ["off226101", "dr226102", "base"])
def test_only_role_metadata_can_change(inputs, film, role):
    c = inputs["WQ"]
    z = record(c)
    stage = dict(c, gen2_screen=role, name=role+"-"+c["name"], boot=True)
    if role != "base":
        stage["robust"] = dict(mode="gen2", path="weights.npz", sha256="a"*64)
        z["rl_checkpoint"] = np.array("a"*64)
    if role.startswith("off"):
        stage["ablate"] = "off"
    z["case"] = np.array(json.dumps(stage))
    assert audit.analyze(stage, z, registered=c)["motion_verified"]
    with pytest.raises(ValueError):
        audit.analyze(stage, z)
    if role != "base":
        with pytest.raises(ValueError):
            audit.analyze(stage, dict(z, rl_checkpoint="b"*64), registered=c)
    for change in [dict(n=c["n"]+1), dict(name="other"), dict(boot=False), dict(extra=True)]:
        altered = dict(stage, **change)
        z["case"] = np.array(json.dumps(altered))
        with pytest.raises(ValueError):
            audit.analyze(altered, z, registered=c)
