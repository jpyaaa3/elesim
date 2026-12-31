"""Independent components and a synthetic post-step clock for the G probe."""
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_grip_sweep as audit
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_motionload import passive_replay
from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_grip_sweep as spec
from workbench.research.experiments import go2_gen2_surface_field_roles as field
from workbench.research.experiments.go2_gen2_arm_table import compile_table, joint_series
from workbench.research.support.go2_gen2_second_screen import sweep


def fixture(monkeypatch, *, kg=.5, stop=None, delayed=False):
    q = sweep(210, 78, 76, 56, -52)
    path = spec.full_path(q, 470)
    raw, expected = audit.compose_urdf("G", kg)
    model = ET.fromstring(raw)
    names = [link.get("name") for link in model.findall("link")]
    plant = dict(expected=expected, static_pose=q[0].tolist(), robot_xml=raw.decode(),
                 certificate=dict(path_sha256=sha256(path.tobytes()).hexdigest()))
    case = dict(name="synthetic", key="WQ", path="D2", n=470, tail=300, split="grip_sweep",
                gen2_first=True, dynamic=True, analysis_only=True, promote=False,
                gen2_dynamic_support="carriage", arm_diagnostics=True, gen2_grip_sweep=True,
                gen2_carry=plant, gen2_surface=dict(normal=[1., 0.], offset_m=.1, before=.7, after=.7),
                gen2_probe=dict(**spec.envelope(q), q=q.tolist(), body_floor_min_mm=[70., 110.],
                                target_sha256=sha256(q.tobytes()).hexdigest(),
                                legacy_segment=dict(accepted=True, minimum_margin_m=.03),
                                pilot_direct=dict(accepted=False, reason="synthetic direct rejection"),
                                pilot_tickwise=dict(accepted=True), sim_samples=dict(accepted=True)))
    monkeypatch.setitem(spec._REGISTERED, case["name"], spec.digest(case))
    if delayed:
        case["gen2_brake_sweep"], path = spec.brake_overlap(case)
    n = 770 if stop is None else stop
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 3] = .3
    rows[:, 10:14] = 50.
    rows[:, 56:] = commanded(case, n)
    reaction = np.zeros((n, 4, 3))
    reaction[:, :, 2] = 50.
    inertial = audit._unloaded(model, names)
    size = n+181
    samples = np.zeros((size, 14+7*len(names)))
    samples[:, :12] = np.repeat(path[:size], [1, 1, 5, 5], axis=1)
    xyz = samples[:, 14:14+3*len(names)].reshape(size, -1, 3)
    xyz[:, :, 2] = .3
    for j, name in enumerate(names):
        if name.startswith(("node", "gripper")):
            xyz[:, j, 2] += .5
    samples[:, 14+3*len(names)::4] = 1.
    z = dict(rows=rows, gen2_reaction=reaction, gen2_material=np.full((n, 4), .7),
             mu=np.full(4, .8), arm_joint_names=np.asarray(audit.ARM_ORDER), links=np.asarray(names),
             write=np.zeros((n, 19)), case=np.array(json.dumps(dict(case, boot=True))),
             fault=np.array("" if stop is None else "body_envelope"),
             held_samples=samples, held_ticks=np.arange(size)-180, held_model=expected["model_sha256"],
             held_centers=inertial["centers"], held_tensors=inertial["tensors"],
             held_live=inertial["tensors"].copy(), g2_mass=inertial["mass"],
             domain_mass=inertial["mass"].sum(), domain_contacts=np.empty((0, 3), dtype=int),
             arm_log=np.zeros((n, 3, 14)))
    if not n:
        return case, z
    info, _ = audit._plant(plant, z)
    target = path[181:181+n+1]
    if n == 770:
        target = np.vstack([target, target[-1]])
    g, motion = compile_table(plant["robot_xml"], info, target)
    _, speed, _ = joint_series(target)
    log = np.zeros((size, 17))
    log[:, 2] = 1.
    log[:180, 3:] = g[0, :, 2]
    log[180:, 3:] = g[:, :, 2] + motion + passive_replay("carriage", speed, info)
    z["arm_log"][:, 1] = log[180:-1, 3:]
    z.update(arm_target=target[:-1], arm_measured=samples[181:, :12].copy(),
             arm_max_ratio=0., arm_tracking_ok=True, g2_basis=g[0], g2_support=log,
             g2_passive=np.stack([info["damping"], info["frictionloss"]]),
             g2_motion=np.c_[np.arange(n), np.any(speed[:-1], axis=1)])
    # The separate film-based gravity cross-check needs an actual engine film.
    monkeypatch.setattr("workbench.research.analysis.go2_gen2_motionload.filmed_gravity",
                        lambda *args: {"samples": 0})
    return case, z


@pytest.mark.parametrize("stop", [None, 76, 485])
def test_brake_overlap(monkeypatch, stop):
    from workbench.research.support.go2_gen2_stage_two_development import scene_id
    case, z = fixture(monkeypatch, delayed=True, stop=stop)
    result = audit.analyze(case, z)
    assert result["reached"] is (stop is None)
    parent = dict(case)
    stamp = parent.pop("gen2_brake_sweep")
    assert scene_id(parent) != scene_id(case)
    assert stamp["last"] == case["n"] + 105
    assert np.array_equal(spec.trajectory(case)[stamp["start"]:], spec.trajectory(parent))
    if stop is None:
        assert np.all(np.diff(z["arm_target"][469:472], axis=0) != 0)
        assert np.all(z["arm_target"][-100:] == spec.HOME)
    with pytest.raises(ValueError):
        spec.trajectory(dict(case, n=471))
    stamp["last"] += 1
    with pytest.raises(ValueError):
        audit.analyze(case, z)


@pytest.mark.parametrize("kg", [.25, .5])
def test_total_bends_and_physical_mass(monkeypatch, kg):
    case, z = fixture(monkeypatch, kg=kg)
    result = audit.analyze(case, z)
    json.dumps(result, allow_nan=False)
    assert result["bounded"] and result["complete"] and result["reached"]
    assert result["upper_kg"] == pytest.approx(4.5+kg)
    assert result["arm"]["readback"]
    assert [a["measured"] for a in result["axes"].values()] == pytest.approx([78, 76, 56, -52])
    assert result["geometry"]["equivalent_sphere"]["diagnostic_only"]
    assert not result["geometry"]["grasp_verified"] and not result["promote"]
    z["g2_mass"][0] += .01
    with pytest.raises(AssertionError):
        audit.analyze(case, z)


@pytest.mark.parametrize("n", [0, 76, 250, 430])
def test_stop_is_physical_and_prefix_is_kept(monkeypatch, n):
    case, z = fixture(monkeypatch, stop=n)
    result = audit.analyze(case, z)
    assert result["fault"] == "body_envelope"
    assert result["observed_ticks"] == n and result["geometry"]["samples"] == n+181
    assert result["reached"] is (n >= 421)
    assert not result["bounded"] and not result["complete"]
    z["held_ticks"][0] = 0
    with pytest.raises(ValueError, match="held pose"):
        audit.analyze(case, z)


def test_actuator_error_contact_and_encoder_forgery(monkeypatch):
    case, z = fixture(monkeypatch)
    z["arm_log"][50, 1, 5] += .1
    result = audit.analyze(case, z)
    assert not result["arm"]["readback"] and not result["bounded"]
    z["arm_log"][50, 1, 5] -= .1
    z["domain_contacts"] = np.array([[100, 42, 1]])
    with pytest.raises(ValueError, match="tracking report"):
        audit.analyze(case, z)
    z["arm_tracking_ok"] = False
    result = audit.analyze(case, z)
    assert result["first_contact"] == [100, 42, 1] and not result["bounded"]
    z["held_samples"][181, 0] += .0001
    with pytest.raises(ValueError, match="post-step encoders"):
        audit.analyze(case, z)


def test_measured_link_clearance_and_stance_motion(monkeypatch):
    case, z = fixture(monkeypatch, stop=22)
    node = z["links"].tolist().index("node0")
    z["held_samples"][201, 14+3*node+2] = .01
    z["rows"][2:, 44] = .03
    result = audit.analyze(case, z)
    assert result["geometry"]["first_bad_tick"] == 21
    assert result["stance_center_excursion_mm"]["FL"] == pytest.approx(30.)
    assert not result["bounded"]


def test_segment_tracking_does_not_prove_total_bend():
    q = sweep(210, 78, 76, 56, -52)
    actual = np.repeat(q, [1, 1, 5, 5], axis=1)
    actual[210, 2:7] -= .01
    result = audit._axes(q, actual)
    assert result["2"]["stroke_error"] > 2. and not result["2"]["reached"]
    assert result["3"]["reached"]


def _field(monkeypatch, tmp_path, *, role="base", kg=.375, stop=None, boundary=False):
    """Give one synthetic WQ row a private in-memory registration and real test weights."""
    case, z = fixture(monkeypatch, kg=kg, stop=stop)
    index = 0 if kg == .375 else 2
    trial = f"dev3Afriction_load_arm{index}"
    case.update(name=f"surface3-A-carry-{index}-WQ", split="A", seed=42,
                stratum="friction_load_arm", gen2_surface_field=True, gen2_stage_two=True,
                gen2_stage_three=True, gen2_diagonal_catch=True, gen2_terminal="angular135",
                domain="gen2-arm", release_arm_servo=True)
    if boundary:
        case["gen2_surface"]["after"] = .9
    q = audit.trajectory(case)
    case["gen2_probe"].update(arm="sweep", pulse_tick=None, point=None, trace_substeps=False,
                              peak=q[210].tolist(), peak_abs_speed=(abs(np.diff(q, axis=0)).max(0)*100).tolist())
    cfg = case["gen2_carry"]
    cfg["certificate"].update(scope="G-only tickwise development", path_samples=951,
                              model_sha256=cfg["expected"]["source_sha256"])
    rows = [field._digest(case), *[field._digest(k) for k in field.KEYS[1:]]]
    tag = None if role == "base" else role.replace("off", "dr")
    pins = {}
    n = len(z["write"])
    z.update(trace=np.zeros((n, 39)), pressure_pair=np.zeros((n, 24)),
             terminal_trace=np.zeros((max(n-470, 0), 39)))
    z["write"][:, 0] = 1.
    z["write"][470:, 1] = 1.
    z["terminal_trace"][:, 0] = np.arange(470, n)
    if n:
        z["arm_log"][:, 0] = joint_series(z["arm_target"])[1]
    if tag:
        version = 9 if tag.startswith("prev") else 15
        path = tmp_path/f"{tag.replace('prev', 'dr')}-v{version}.npz"
        pins[tag] = actor.save(path, np.zeros(actor.SHAPE), np.zeros(actor.SHAPE), updates=version)
        case["robust"] = dict(mode="gen2", path=str(path), sha256=pins[tag])
        if role.startswith("off"):
            case["ablate"] = "off"
        sensors = np.zeros((n, 26))
        sensors[:, :2] = np.arange(n)[:, None]
        if n:
            sensors[1:, 2:14] = z["arm_measured"][:-1]
            sensors[1:, 14:] = z["arm_log"][:-1, 0, :12]
        targets = np.zeros((n, 50))
        targets[:, 0] = np.arange(n)
        targets[470:, 1] = 1.
        z.update(rl_checkpoint=pins[tag], rl_sensors=sensors, robust_targets=targets)
    record = dict(registration_sha256="a"*64, weights_sha256=field._digest(pins),
                  panels={trial: field._digest(rows)})
    monkeypatch.setattr(field, "_inventory", lambda: (record, pins, {role: tag}))
    case.update(name=role+"-"+case["name"], gen2_screen=role, gen2_field_roles=field._proof(record, trial, rows))
    z["case"] = np.array(json.dumps(dict(case, boot=True)))
    return case, z


@pytest.mark.parametrize("role,kg", [("base", .375), ("dr226101", .5), ("off226101", .375),
                                      ("nom226102", .5), ("prev226102", .375)])
def test_field_transport_matches_loaded_observation_contract(monkeypatch, tmp_path, role, kg):
    case, z = _field(monkeypatch, tmp_path, role=role, kg=kg)
    with pytest.raises(ValueError, match="public"):
        audit.analyze(case, z)
    result = audit.field_observation(case, z, pitch_feedback=True)
    json.dumps(result, allow_nan=False)
    assert result["mode"] == "G" and result["load_kg"] == pytest.approx(kg)
    assert result["held_bounded"] and result["bounded"] and result["ground"]["reached"]
    assert result["servo"]["torque_ticks"] == 470 and result["servo"]["position_ticks"] == 300
    assert result["arm"]["readback_confirmed"] and result["rates"]["complete"]
    assert result["rates"]["encoders"]["intervals"] == 420
    assert result["span_mm"] == pytest.approx(78.) and result["geometry"]["bounded"]
    assert not result["promote"]


def test_field_registration_and_actor_binding(monkeypatch, tmp_path):
    case, z = fixture(monkeypatch)
    with pytest.raises(ValueError, match="expanded"):
        audit.field_observation(case, z, pitch_feedback=False)
    # Even a no-actor field label cannot be grafted onto a public diagnostic.
    z["case"] = np.array(json.dumps(dict(case, boot=True, name="base-synthetic", gen2_screen="base")))
    with pytest.raises(ValueError, match="booted"):
        audit.analyze(case, z)
    case, z = _field(monkeypatch, tmp_path, role="dr226101", stop=20)
    with pytest.raises(ValueError, match="pitch"):
        audit.field_observation(case, z, pitch_feedback=1)
    with pytest.raises(ValueError, match="changed stage-three"):
        audit.field_observation(dict(case, n=490), z, pitch_feedback=False)
    with pytest.raises(ValueError, match="role"):
        audit.field_observation(dict(case, gen2_screen="base"), z, pitch_feedback=False)
    with pytest.raises(ValueError, match="booted"):
        audit.field_observation(case, dict(z, case=np.array(json.dumps(case))), pitch_feedback=False)
    with pytest.raises(ValueError, match="checkpoint"):
        audit.field_observation(case, dict(z, rl_checkpoint="0"*64), pitch_feedback=False)
    with pytest.raises(ValueError, match="actor trace"):
        audit.field_observation(case, {k: v for k, v in z.items() if k != "robust_targets"},
                                pitch_feedback=False)


@pytest.mark.parametrize("n", [0, 50, 430])
def test_field_fault_retains_measured_prefix(monkeypatch, tmp_path, n):
    case, z = _field(monkeypatch, tmp_path, stop=n)
    result = audit.field_observation(case, z, pitch_feedback=False)
    assert not result["bounded"] and not result["held_bounded"]
    assert result["ground"]["fault"] == "body_envelope"
    assert result["servo"]["torque_ticks"] == n and result["geometry"]["samples"] == 181+n


def test_field_held_delivery_separate_from_missed_boundary(monkeypatch, tmp_path):
    case, z = _field(monkeypatch, tmp_path, boundary=True)
    result = audit.field_observation(case, z, pitch_feedback=False)
    assert result["held_bounded"] and not result["bounded"] and not result["ground"]["reached"]
    z["gen2_material"][31, 2] = .9
    with pytest.raises(ValueError, match="world material"):
        audit.field_observation(case, z, pitch_feedback=False)


def test_field_effort_clearance_and_applied_rates(monkeypatch, tmp_path):
    case, z = _field(monkeypatch, tmp_path, role="off226101")
    z["arm_log"][103, 1, 2] += .2
    result = audit.field_observation(case, z, pitch_feedback=False)
    assert not result["arm"]["readback_confirmed"] and not result["bounded"]
    z["arm_log"][103, 1, 2] -= .2
    node = z["links"].tolist().index("node0")
    z["held_samples"][231, 14+3*node+2] = .01
    result = audit.field_observation(case, z, pitch_feedback=False)
    assert result["geometry"]["first_bad_tick"] == 51 and not result["bounded"]
    z["arm_log"][30, 0, 3] += .1
    with pytest.raises(AssertionError):
        audit.field_observation(case, z, pitch_feedback=False)


def test_field_contact_invalidates_load_despite_successful_motion(monkeypatch, tmp_path):
    case, z = _field(monkeypatch, tmp_path)
    z["domain_contacts"] = np.array([[25, 2, 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="tracking report"):
        audit.field_observation(case, z, pitch_feedback=False)
    z["arm_tracking_ok"] = False
    result = audit.field_observation(case, z, pitch_feedback=False)
    assert result["first_contact"] == [25, 2, 1]
    assert not result["arm"]["readback_confirmed"] and result["ground"]["reached"]
    assert not result["held_bounded"] and not result["bounded"]


def test_field_off_cannot_hide_motor_residual(monkeypatch, tmp_path):
    case, z = _field(monkeypatch, tmp_path, role="off226101")
    z["write"][-1, 7] = .001
    with pytest.raises(AssertionError):
        audit.field_observation(case, z, pitch_feedback=False)
    z["robust_targets"][-1, [14, 38]] = .001
    with pytest.raises(ValueError, match="unexpected residual"):
        audit.field_observation(case, z, pitch_feedback=False)
