"""Post-physics H250/H500 rail evidence, including protected public trials.

The caller independently pins the public row, expanded plan and actor inventory.
No prefix or complete rail stroke grants walking credit.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_axis import _readback
from .go2_gen2_calibration import verify_inertials
from .go2_gen2_held import evaluate_frames
from .go2_gen2_motionload import support
from .go2_robust_acceptance_registry import SHA256, digest, parse, require
from ..experiments.go2_gen2_carry import commanded_path, validate
from ..experiments.go2_gen2_payload import MODEL


def _bind(case, z, public, plan_hash, weights):
    reserved = {"boot", "train_block", "training_limit", "gen2_screen", "gen2_brake_roles",
                "robust", "ablate", "gen2_stage_two"}
    require(public["stratum"] == "load_arm" and public["split"] in ("A", "open")
            and not reserved.intersection(public) and SHA256.fullmatch(plan_hash)
            and str(z["plan_hash"]) == plan_hash, "different rail plan")
    label, actor, proof = case["gen2_screen"], case["robust"], case["gen2_brake_roles"]
    require(label in {p+s for p in ("dr", "off", "prev") for s in ("226101", "226102")},
            "unknown rail role")
    parent = "dr"+label[3:] if label.startswith("off") else label
    path = Path(actor["path"])
    filename = "dr"+label[4:]+"-v9.npz" if label.startswith("prev") else parent+"-v10.npz"
    require(path.is_absolute() and path.name == filename and SHA256.fullmatch(weights[parent])
            and actor == dict(path=str(path), mode="gen2", sha256=weights[parent])
            and str(z["rl_checkpoint"]) == weights[parent], "different rail checkpoint")
    batch = "dr" if label.startswith("dr") else "off_prev"
    require(SHA256.fullmatch(proof["receipt_sha256"]) and type(proof["index"]) is int
            and proof["index"] in (0, 1) and proof.get("analysis_only") is True
            and proof.get("promote") is False and proof.get("batch") == batch
            and len(proof) == 5, "wrong public rail proof")
    expected = dict(public, name=label+"-"+public["name"], gen2_stage_two=True, boot=True,
                    gen2_screen=label, gen2_brake_roles=proof, robust=actor)
    if label.startswith("off"):
        expected["ablate"] = "off"
    require(case.get("boot", True) is True and digest(dict(case, boot=True)) == digest(expected)
            == digest(parse(str(z["case"]))), "different public rail case or role")


def _plant(cfg, z, base):
    report = cfg["expected"]
    require(report["mode"] == "H" and report["payload"]["mass_kg"] in (.25, .5)
            and report["source_sha256"] == sha256(MODEL.read_bytes()).hexdigest()
            and str(z["held_model"]) == report["model_sha256"]
            == sha256(cfg["robot_xml"].encode()).hexdigest(), "different H rail plant")
    info = dict(mass=z["g2_mass"], links=z["links"], arm_names=z["arm_joint_names"],
                centers=z["held_centers"], tensors=z["held_tensors"], live=z["held_live"],
                case=json.dumps(cfg))
    names, mass, _, load = verify_inertials(info, base, cfg)
    require(abs(float(z["domain_mass"])-mass.sum()) <= 2.e-5, "different live mass")
    for field in ("frictionloss", "damping"):
        info[field] = base["resistance"][field]
    return info, names, load


def analyze(case, z, base, *, registered, plan_hash, weights):
    """Verify every available sample. full_exposure refers only to a rail round trip."""
    _bind(case, z, registered, plan_hash, weights)
    validate(registered)
    cfg = registered["gen2_carry"]
    rail = cfg["certificate"]["rail"]
    path = commanded_path(registered)
    info, names, load = _plant(cfg, z, base)
    rows, write, fault = z["rows"], z["write"], str(z["fault"])
    warm, ticks = registered.get("settle", 180), len(write)
    size = warm+ticks+1
    require(size <= len(path) and (fault or size == len(path))
            and rows.shape == (ticks+1, 59) and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.array_equal(z["held_ticks"], np.arange(size)-warm), "incomplete rail clock")
    samples, contacts = z["held_samples"], z["domain_contacts"]
    require(contacts.shape == (len(contacts), 3) and contacts.dtype.kind in "iu"
            and ((0 <= contacts[:, 0]) & (contacts[:, 0] < ticks)).all(), "invalid contact clock")
    geometry = evaluate_frames(z, cfg, size, walking=True, targets=path[:size])
    bad = geometry["first_bad_sample"]
    geometry["first_bad_tick"] = None if bad is None else bad-warm
    # Match the body in the recorded link cloud to the locomotion clock.
    i = names.index("base")
    xyz, quat = 14+3*i, 14+3*len(names)+4*i
    np.testing.assert_allclose(samples[warm:, xyz:xyz+3], rows[:, 1:4], atol=2.e-6, rtol=0)
    rotation = Rotation.from_quat(samples[warm:, quat+np.array([1, 2, 3, 0])])
    np.testing.assert_allclose(rotation.as_matrix(), Rotation.from_euler(
        "xyz", rows[:, 4:7], degrees=True).as_matrix(), atol=5.e-6, rtol=0)
    result = dict(load_kg=load, ticks=ticks, complete=not fault, fault=fault, geometry=geometry,
                  contacts=len(contacts), first_contact_tick=int(contacts[:, 0].min()) if len(contacts) else None,
                  requested_mm=rail["span_mm"], round_trip_ticks=2*rail["half_ticks"]+1)
    if not ticks:
        require(not z["arm_log"].size, "unmatched arm log")
        return dict(result, support=None, span_mm=None, rail_error_mm=None, max_tracking_ratio=None,
                    prefix_ok=False, full_exposure=False)

    q = path[warm+1:warm+1+result["round_trip_ticks"]]
    require(write.shape == (ticks, 19) and np.isfinite(write).all()
            and z["arm_log"].shape == (ticks, 3, 14) and np.isfinite(z["arm_log"]).all()
            and np.asarray(z["arm_tracking_ok"]).dtype.kind == "b"
            and np.shape(z["arm_tracking_ok"]) == np.shape(z["arm_max_ratio"]) == (),
            "invalid rail telemetry")
    actual, _, tracked, ratio = _readback(q, z)
    require(np.array_equal(actual, samples[warm+1:, :12]), "different post-step encoders")
    effort = support(z, registered, info)
    span = float(1000*np.ptp(actual[:, 0]))
    error = float(1000*abs(actual[:, 0]-path[warm+1:size, 0]).max())
    valid = bool(tracked and geometry["bounded"] and effort["readback"] and error <= 1.)
    return dict(result, support=effort, span_mm=span, rail_error_mm=error, max_tracking_ratio=ratio,
                prefix_ok=valid, full_exposure=valid and ticks >= len(q) and abs(span-rail["span_mm"]) <= 2.)
