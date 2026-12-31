"""Receipts cannot promote training-only motion or conceal a budget cut."""
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_last_contact import sample
from workbench.research.analysis.go2_gen2_surface_update import (
    STAND, _episode, _verify_inputs, ledger, verify_clock,
)
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.research.support.go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS
from workbench.research.support.go2_gen2_surface_schedule import scenes, signed


@pytest.fixture()
def plans(tmp_path):
    path = tmp_path/"dr226101-v9.npz"
    save(path, np.zeros(SHAPE), np.ones(SHAPE), 9)
    return list(signed(scenes(226101, 0), 226101, 0, dict(nom226101=path, dr226101=path)).values())


@pytest.mark.parametrize("gpu", GPUS)
def test_surface_preflight_and_raw_manifest_use_identical_encoding(tmp_path, plans, gpu):
    plan = plans[1]
    source = tmp_path/"d2.json"
    source.write_text(json.dumps(plan, sort_keys=True, allow_nan=False))
    fixed = {k: {".": {"sha256": sha256(k.encode()).hexdigest()}} for k in PATHS}
    fixed["sim_source"] = {"elesim_sim/robot/go2/home_gait/loaded_stand.npz": {"sha256": STAND}}
    inputs = dict(fixed, cases={".": {"sha256": sha256(source.read_bytes()).hexdigest()}},
                  parent={".": {"sha256": plan[0]["train_parent"]["sha256"]}})
    meta = dict(inputs=inputs, complete=True, accepted=True,
                executor=dict(gpu_uuid=gpu, roles={"sim": {"image_id": IMAGE}}))
    # Reconstruct the approved preflight independently of the analysis module.
    proof = json.dumps([fixed, gpu, IMAGE], sort_keys=True, allow_nan=False).encode()
    device = dict(uuid=gpu, device=GPUS[gpu], digest=sha256(proof).hexdigest())
    _verify_inputs(meta, device, source, plan)
    with pytest.raises(ValueError):
        _verify_inputs(meta, dict(device, device=3-GPUS[gpu]), source, plan)
    with pytest.raises(ValueError):
        _verify_inputs(meta, device, source, plans[0])
    with pytest.raises(ValueError):
        _verify_inputs(dict(meta, inputs=dict(inputs, engine={})), device, source, plan)
    with pytest.raises(ValueError):
        _verify_inputs(dict(meta, inputs=dict(inputs, parent=inputs["cases"])), device, source, plan)


def test_short_reserve_replays_stochastic_actor_without_a_landing(tmp_path, plans):
    """A cutoff before braking still has an actor, arm, floor and empty terminal trace."""
    parent = tmp_path/"dr226101-v9.npz"
    case = plans[1][16]
    n = 5
    spec = dict(case["robust"], path="/bench/run/trials/parent.npz",
                sha256=case["train_parent"]["sha256"])
    actual = dict(case, robust=spec, boot=True, training_limit=n)
    stand = dict(feet=np.zeros((4, 3)), kp=np.full(12, 20.), rpy=np.zeros(3))
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 3] = .32
    rows[:, 10:14] = 40.
    rows[:, 56:] = commanded(case, n)
    trace = np.zeros((n, 39))
    trace[:, :3] = rows[:-1, 56:]*case["scales"]
    actor = RobustControl(dict(spec, path=str(parent)), stand["feet"])
    for k in range(n):
        actor.actor.observe(k, k, np.zeros(12), np.zeros(12))
        actor.target(k, sample(rows[k]), rows[k, 56:], np.zeros(12), False, "walk")
    signals = actor.export()
    assert len(signals["rl_options"]) and signals["robust_policy_raw"].any()
    joints = [f"q{i}" for i in range(14)]
    xml = "<robot>" + "".join(
        f'<joint name="{j}" type="revolute"><parent link="body"/><child link="{j}"/>'
        '<axis xyz="1 0 0"/><limit effort="1"/></joint>' for j in joints) + "</robot>"
    base = dict(arm_names=joints, links=joints, centers=np.zeros((14, 3)), mass=np.ones(14),
                case=json.dumps(dict(robot_xml=xml)))
    write = np.zeros((n, 19))
    write[:, 0] = 1.
    write[:, 7:] = 20*signals["robust_targets"][:, 38:].reshape(n, 3, 4).transpose(0, 2, 1).reshape(n, 12)
    reaction = np.zeros((n, 4, 3))
    reaction[:, :, 2] = rows[1:, 10:14]
    surface = case["gen2_surface"]
    mu = surface["before" if surface["offset_m"] > 0 else "after"]
    record = dict(case=json.dumps(actual), fault="", rows=rows, write=write, trace=trace,
                  timing=np.zeros((n, 4)), solver_meta="{}", ms=np.zeros((n, 5)), boot=True,
                  prep=np.zeros(5), boundary=np.zeros(3), attempts=[], stand=np.zeros(12),
                  source=np.tile([2, 0, -1, -1, -1, 0, 0], (n, 1)), stages=["walk"]*(n+1),
                  trim_warm=np.zeros((120, 52)), terminal_trace=np.empty((0, 39)),
                  g2_support=np.tile([0., 0., 1.] + [0.]*14, (180+n+1, 1)),
                  arm_log=np.zeros((n, 3, 14)), g2_basis=np.zeros((14, 3)), g2_mass=base["mass"],
                  links=joints, arm_joint_names=joints, pos=np.zeros((2, 14, 3)),
                  quat=np.tile([1., 0., 0., 0.], (2, 14, 1)), rl_arm_source=np.zeros((n, 24)),
                  mu=np.full(4, .8), gen2_material=np.full((n, 4), mu), gen2_reaction=reaction,
                  **signals)
    path = tmp_path/(case["name"]+".npz")
    np.savez(path, **record)
    score = _episode(path, case, parent, stand, base)
    assert score["status"] == "TRUNCATED" and score["ticks"] == n
    assert score["damping"]["ticks"] == 0 and score["ground"]["ticks"] == n
    assert not score["delivered"] and not score["promote"]
    json.dumps(score, allow_nan=False)
    record["timing"][0, 1] = .01
    np.savez(path, **record)
    with pytest.raises(ValueError, match="solver invocation"):
        _episode(path, case, parent, stand, base)


def test_motion_profile_independent_of_training_credit_version(plans):
    for plan, tail, profile in zip(plans, (220, 300), ("flat", "random"), strict=True):
        c = plan[0]
        row = dict(criteria_version=2, training_only=True, release=c["n"], ticks=c["n"]+300,
                   scored_tail=tail, guard_ticks=300-tail, profile=profile, fault="")
        verify_clock(c, row)
        for issue in (dict(criteria_version=3), dict(guard_ticks=1), dict(training_only=False),
                      dict(fault="lost_support"), dict(ticks=row["ticks"]-1)):
            with pytest.raises(ValueError):
                verify_clock(c, dict(row, **issue))


@pytest.mark.parametrize("fault", ["", "body_envelope", "unloaded_stand"])
def test_stage_three_identity_and_time_limits(plans, fault):
    plan = plans[1]
    records = [dict(name=c["name"], steps=c["n"]+300, sha256="raw", fault="", budget_cut=False)
               for c in plan[:16]]
    if fault:
        records[0].update(steps=records[0]["steps"]-115, fault=fault)
        records.append(dict(name=plan[16]["name"], steps=115, fault="", sha256="raw", budget_cut=True))
    files = {c["name"]+suffix: pin for c in records
             for suffix, pin in ((".npz", "raw"), (".credit.npz", "credit"))}
    files["dr226101-v10.npz"] = "weights"
    account = ledger(plan, records, files, 0)
    assert account["executed_ticks"] == 10880
    assert account["physical_scenes"] == account["primary_pairs"] == 8
    assert account["training_only"] and not account["promote"]
    assert account["reserve_ticks"] == (115 if fault else 0)
    with pytest.raises(ValueError):
        ledger(plan, records, dict(files, extra="unregistered"), 0)
    with pytest.raises(ValueError):
        ledger(plan, records, files, 1)
    with pytest.raises(ValueError):
        ledger(plan, records[::-1], files, 0)
