"""Synthetic physics logs on the audited v10 public G500 training inputs."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_phase_motion as phase
from workbench.research.analysis.go2_gen2_practice_motion import analyze
from workbench.research.support import go2_gen2_practical_grip as grip
from workbench.tests.research.analysis.test_go2_gen2_phase_motion import record


ROOT = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
PHASE = ROOT/"v2-phase790"
PARENTS = {tag: ROOT/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
           for tag in grip.V10}


@pytest.fixture(scope="module")
def plans():
    if not ROOT.exists():
        pytest.skip("phase790 and v10 parents are local research evidence")
    return grip.plans(PHASE, PARENTS)


@pytest.fixture
def film(monkeypatch):
    # Synthetic poses cannot prove the independent Genesis film measurement.
    monkeypatch.setattr(phase, "filmed_gravity", lambda *args: None)


def _episode(plans, mount, *, tag="dr226101", slot=4, sign=1, cut=None, fault=None):
    batch = deepcopy(plans[tag])
    row = batch[2*slot+int(sign < 0)]
    raw = grip.original(row, phase790=PHASE)
    for item in batch:
        item["robust"].update(path=str(mount), sha256=grip.V10[tag])
    plan = sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest()
    case = dict(row, boot=True, training_limit=cut or row["n"]+row["tail"])
    z = record(raw, cut or fault)
    ticks = len(z["write"])
    arm0 = z["held_samples"][180, :14].copy()
    sensors = np.zeros((ticks, 26))
    sensors[:, :2] = np.arange(ticks)[:, None]
    sensors[0, 2:14] = arm0[:12]
    sensors[1:, 2:14] = z["arm_measured"][:-1]
    sensors[1:, 14:] = z["arm_log"][:-1, 0, :12]
    z.update(case=np.array(json.dumps(case)), plan_hash=np.array(plan), boot=np.array(True),
             rl_checkpoint=np.array(grip.V10[tag]), rl_updates=np.array(10),
             arm0=arm0, arm_dq0=np.zeros(12), rl_sensors=sensors)
    if cut is not None:
        z["fault"] = np.array("")
    return case, z, raw


def test_missing_training_binding_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        analyze(dict(boot=True), {}, parent=tmp_path/"parent.npz", phase790=tmp_path)


@pytest.mark.parametrize("tag,slot,sign,overlap", (("dr226101", 4, 1, True),
                                                  ("dr226102", 3, -1, False)))
def test_motion_and_dispatch_match_the_original_physical_clock(plans, tmp_path, film,
                                                              tag, slot, sign, overlap):
    case, data, raw = _episode(plans, tmp_path/"parent.npz", tag=tag, slot=slot, sign=sign)
    archive = BytesIO()
    np.savez(archive, **data)
    archive.seek(0)
    with np.load(archive, allow_pickle=False) as z:
        result = analyze(case, z, parent=PARENTS[tag], phase790=PHASE)
        with pytest.raises(ValueError):
            phase.analyze(case, z, registered=raw)
    expected = phase.analyze(raw, record(raw))
    assert {k: result[k] for k in expected} == expected
    assert result["delivered"] and result["training_only"] and not result["promote"]
    assert result["braking_overlap"] is overlap and result["simultaneous"]
    assert result["parent"] == grip.V10[tag] and result["sign"] == sign
    assert result["observed_ticks"] == case["n"]+300 and not result["budget_cut"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("args", (dict(slot=9, cut=100), dict(slot=4, fault=540)))
def test_partial_prefix_has_no_delivery_credit(plans, tmp_path, film, args):
    case, z, _ = _episode(plans, tmp_path/"parent.npz", **args)
    result = analyze(case, z, parent=PARENTS[case["branch"]], phase790=PHASE)
    assert result["observed_ticks"] == len(z["write"])
    assert result["budget_cut"] is ("cut" in args)
    assert not result["complete"] and not result["motion_verified"] and not result["delivered"]


def test_bound_inputs_check_checkpoint_sign_and_effective_plan(plans, tmp_path, film):
    case, z, _ = _episode(plans, tmp_path/"parent.npz")
    parent = PARENTS[case["branch"]]
    with pytest.raises(ValueError):
        analyze(case, z, parent=PARENTS["dr226102"], phase790=PHASE)
    for change in (dict(rl_updates=11), dict(rl_checkpoint="b"*64), dict(plan_hash="0"*64),
                   dict(boot=1), dict(case=json.dumps(dict(case, branch="nom226101")))):
        with pytest.raises(ValueError):
            analyze(case, dict(z, **change), parent=parent, phase790=PHASE)
    for edit in (dict(robust=dict(case["robust"], sign=-1)), dict(gen2_screen="dr226101"),
                 dict(training_limit=100), dict(gen2_brake_sweep={})):
        changed = dict(case, **edit)
        with pytest.raises(ValueError):
            analyze(changed, dict(z, case=json.dumps(changed)), parent=parent, phase790=PHASE)


def test_actor_receives_the_previous_measured_step(plans, tmp_path, film):
    case, z, _ = _episode(plans, tmp_path/"parent.npz")
    parent = PARENTS[case["branch"]]
    for field, index in (("rl_sensors", (0, 2)), ("rl_sensors", (515, 1)),
                         ("rl_sensors", (515, 2)), ("arm_log", (514, 0, 0)),
                         ("arm_target", (514, 0)), ("gen2_reaction", (514, 0, 2))):
        altered = z[field].copy()
        altered[index] += 1
        with pytest.raises(ValueError):
            analyze(case, dict(z, **{field: altered}), parent=parent, phase790=PHASE)


def test_training_requires_independent_film(plans, tmp_path):
    case, z, _ = _episode(plans, tmp_path/"parent.npz")
    with pytest.raises(ValueError):
        analyze(case, z, parent=PARENTS[case["branch"]], phase790=PHASE)
