"""Synthetic post-step H records using the rail, cylinder and inverse dynamics models."""
from hashlib import sha256
from io import BytesIO
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_motionload as dynamics
from workbench.research.analysis import go2_gen2_rail_prefix as audit
from workbench.research.analysis.go2_gen2_grip_sweep import _unloaded
from workbench.research.experiments.go2_gen2_arm_table import ARM_ORDER
from workbench.research.experiments.go2_gen2_hug import geometry
from workbench.research.experiments.go2_gen2_linear_load import rail_path
from workbench.research.experiments.go2_gen2_payload import MODEL, compose_urdf


@pytest.fixture(scope="module")
def grasp():
    return geometry(42)


def fixture(grasp, load, label, stop):
    # A synthetic approval exercises the verifier, not the upstream IK solver.
    pose = np.r_[-.02, -np.pi/2, np.deg2rad(grasp["angles"])/5]
    path = rail_path(pose, 19, 112)
    q = path[181:406]
    stamp = sha256(q.tobytes()).hexdigest()
    pair = sorted(grasp["gaps"], key=lambda k: grasp["gaps"][k][1])[:2]
    cert = dict(model_sha256=sha256(MODEL.read_bytes()).hexdigest(), path_samples=len(path),
                path_sha256=sha256(path.tobytes()).hexdigest(), preparation_pass=True,
                continuous_3d_pass=True, contact_links=pair, clearance_margin_mm=[1.]*len(path),
                contact_errors_mm=[[0., 0.]]*len(path), anchor_index=42, height_m=.2,
                q_deg=grasp["angles"], diameter_mm=grasp["diameter"], xy_mm=grasp["xy"],
                rail=dict(half_ticks=112, settle=180, release=420, span_mm=19,
                          speed_fraction=.3, sweep_sha256=stamp))
    xml, report = compose_urdf("H", load, approval=cert, path_sha256=cert["path_sha256"])
    cfg = dict(static_pose=pose.tolist(), expected=report, certificate=cert, robot_xml=xml.decode())
    probe = dict(q=q.tolist(), half_ticks=112, pulse_tick=None, target_sha256=stamp,
                 legacy_segment=dict(accepted=True), pilot_tickwise=dict(accepted=True),
                 sim_samples=dict(accepted=True), body_floor_min_mm=[40.])
    public = dict(name="A-load_arm-WQ-0", key="WQ", split="A", path="D2", stratum="load_arm",
                  n=420, tail=300, dynamic=True, domain="gen2-arm", gen2_dynamic_support="carriage",
                  arm_diagnostics=True, release_arm_servo=True, gen2_first=True,
                  gen2_carry=cfg, gen2_probe=probe)
    parent = "prev226101" if label.startswith("prev") else "dr226101"
    version = 9 if parent.startswith("prev") else 10
    actor = dict(path=f"/test/dr226101-v{version}.npz", mode="gen2", sha256="a"*64)
    proof = dict(index=0, batch="dr" if label.startswith("dr") else "off_prev",
                 receipt_sha256="b"*64, analysis_only=True, promote=False)
    c = dict(public, name=label+"-"+public["name"], robust=actor, gen2_stage_two=True,
             gen2_screen=label, gen2_brake_roles=proof)
    if label.startswith("off"):
        c["ablate"] = "off"
    names = [link.get("name") for link in ET.parse(MODEL).findall("link")]
    base = _unloaded(ET.parse(MODEL), names)
    base["resistance"] = dict(frictionloss=np.zeros(14), damping=np.zeros(14))
    plant = _unloaded(ET.fromstring(xml), names)
    ticks = 720 if stop is None else stop
    size = 181+ticks
    rows, writes = np.zeros((ticks+1, 59)), np.zeros((ticks, 19))
    rows[:, 0], rows[:, 3], writes[:, 0] = np.arange(ticks+1), .3, 1.
    frames = np.zeros((size, 14+7*len(names)))
    frames[:, :12] = np.repeat(path[:size], [1, 1, 5, 5], axis=1)
    xyz = frames[:, 14:14+3*len(names)].reshape(size, -1, 3)
    quat = frames[:, 14+3*len(names):].reshape(size, -1, 4)
    xyz[:, :, 2], quat[:, :, 0] = .3, 1.
    for name, frame in grasp["limits"].items():
        i = names.index(name)
        xyz[:, i] = [1., 0., 1.] + np.array(frame["origin"])/1000.
        xyz[:, i, 0] += path[:size, 0]
        quat[:, i] = np.roll(Rotation.from_matrix(frame["rotation"]).as_quat(), 1)
    z = dict(case=json.dumps(dict(c, boot=True)), plan_hash="c"*64, rl_checkpoint="a"*64,
             rows=rows, write=writes, fault="" if stop is None else "lost_support",
             held_ticks=np.arange(size)-180, held_samples=frames, held_model=report["model_sha256"],
             links=plant["links"], g2_mass=plant["mass"], domain_mass=plant["mass"].sum(),
             held_centers=plant["centers"], held_tensors=plant["tensors"], held_live=plant["tensors"],
             arm_joint_names=np.array(ARM_ORDER), domain_contacts=np.empty((0, 3), dtype=int),
             arm_log=np.zeros((ticks, 3, 14)))
    params = dict(registered=public, weights={parent: "a"*64}, plan_hash="c"*64)
    if ticks:
        target = q[np.minimum(np.arange(ticks+1), len(q)-1)]
        info = dict(plant, arm_names=ARM_ORDER)
        g, motion = dynamics.compile_table(cfg["robot_xml"], info, target)
        _, speed, _ = dynamics.joint_series(target)
        log = np.zeros((size, 17))
        log[:, 2] = 1.
        log[:180, 3:], log[180:, 3:] = g[0, :, 2], g[:, :, 2]+motion
        z["arm_log"][:, 1] = log[180:-1, 3:]
        z.update(arm_target=target[:-1], arm_measured=frames[181:, :12].copy(),
                 arm_tracking_ok=True, arm_max_ratio=0., g2_support=log, g2_basis=g[0],
                 g2_passive=np.zeros((2, 14)), g2_motion=np.c_[np.arange(ticks), np.any(speed[:-1], 1)])
    return c, z, base, params


@pytest.fixture(autouse=True)
def film(monkeypatch):
    # These records have no Genesis pre-substep film. The inverse dynamics,
    # controller readback and actual post-step contact geometry are exercised.
    monkeypatch.setattr(dynamics, "filmed_gravity", lambda *args: None)


@pytest.mark.parametrize("load,label,stop", [(.25, "dr226101", None), (.5, "off226101", 75),
                                             (.5, "prev226101", 225), (.25, "dr226101", 0)])
def test_round_trip_is_separate_from_completion(grasp, load, label, stop):
    c, z, base, params = fixture(grasp, load, label, stop)
    archive = BytesIO()
    np.savez(archive, **z)
    archive.seek(0)
    with np.load(archive, allow_pickle=False) as raw:
        result = audit.analyze(c, raw, base, **params)
    json.dumps(result, allow_nan=False)
    assert result["complete"] is (stop is None)
    assert result["prefix_ok"] is (stop != 0)
    assert result["full_exposure"] is (stop is None or stop >= 225)
    if stop == 75:
        assert 0 < result["span_mm"] < 19 and result["support"]["readback"]


def test_last_post_step_fault_is_counted(grasp):
    c, z, base, params = fixture(grasp, .5, "dr226101", 75)
    z["arm_log"][-1, 1, 0] += .1
    assert not audit.analyze(c, z, base, **params)["prefix_ok"]
    z["arm_log"][-1, 1, 0] -= .1
    z["domain_contacts"], z["arm_tracking_ok"] = np.array([[74, 4, 5]]), False
    result = audit.analyze(c, z, base, **params)
    assert result["first_contact_tick"] == 74 and not result["prefix_ok"]
    z["domain_contacts"], z["arm_tracking_ok"] = np.empty((0, 3), dtype=int), True
    i = z["links"].tolist().index(c["gen2_carry"]["certificate"]["contact_links"][0])
    z["held_samples"][-1, 14+3*i] += .01
    result = audit.analyze(c, z, base, **params)
    assert result["geometry"]["first_bad_tick"] == 75 and not result["prefix_ok"]


def test_tamper_and_missing_physics_are_rejected(grasp):
    c, z, base, params = fixture(grasp, .25, "dr226101", 75)
    for changes in (dict(plan_hash="a"*64), dict(rl_checkpoint="b"*64), dict(fault=""),
                    dict(arm_measured=z["arm_measured"][:-1]), dict(held_ticks=z["held_ticks"]+1),
                    dict(arm_target=z["arm_target"]+.01), dict(domain_mass=1.)):
        with pytest.raises(ValueError):
            audit.analyze(c, dict(z, **changes), base, **params)
    with pytest.raises(ValueError):
        audit.analyze(dict(c, n=421), z, base, **params)
    z["g2_support"][-1, 3] += 1.
    with pytest.raises(AssertionError):
        audit.analyze(c, z, base, **params)
