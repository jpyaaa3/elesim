"""Tests for the public mass adapter. No simulator, historical executable or seal."""
from copy import deepcopy
from inspect import getsource

import pytest

from workbench.research.experiments import go2_gen2_deadline_upper_worker as worker
from workbench.research.support import go2_gen2_deadline_upper as cap


def test_real_gripper_mass_increase_and_tensor_check():
    from workbench.research.experiments.go2_gen2_payload import MODEL, compose_urdf
    low,old = compose_urdf("G",.5)
    high,report = compose_urdf("G",.75)
    config = dict(robot_xml=high.decode(),expected=report,
                  public_reference=dict(robot_xml=low.decode(),expected=old))
    assert worker.check_xml(MODEL.read_bytes(),config)==high
    worker._increment(old,report)
    for path in ("model","mass","site","tensor","arm"):
        broken = deepcopy(report)
        if path=="model":
            broken["model_sha256"] = old["model_sha256"]
        elif path=="mass":
            broken["payload"]["mass_kg"] += .01
        elif path=="site":
            broken["payload"]["center_m"][1] += .001
        elif path=="tensor":
            broken["gripper_base"]["inertia_kg_m2"][1][1] += .0001
        else:
            broken["node9_fixed"]["mass_kg"] += .002
        with pytest.raises(ValueError):
            worker._increment(old,broken)
    altered = dict(config,robot_xml=low.decode())
    with pytest.raises(ValueError):
        worker.check_xml(MODEL.read_bytes(),altered)


def test_higher_mass_is_not_a_general_authority():
    fake = dict(gen2_carry={},split="train")
    with pytest.raises(ValueError,match="unknown"):
        worker.validate(fake)
    with pytest.raises(ValueError,match="unknown"):
        worker.resolve(fake,{"not_the_donor":"a"*64})
    with pytest.raises(ValueError,match="public"):
        cap.worker_sources(None,dict(split="practical"),[],{})
    with pytest.raises(ValueError,match="unregistered"):
        cap.inventory(None,"a"*64)


def test_held_sensor_identity_and_narrow_overlay(monkeypatch):
    assert worker.HeldTrace.capture is worker.base.HeldTrace.capture
    assert worker.HeldTrace.export is worker.base.HeldTrace.export
    phase = "go2_gen2_phase_worker.py"
    origin = {phase:getsource(cap.frozen).encode(),"unrelated.py":b"unchanged"}
    monkeypatch.setattr(cap,"_registered",lambda row,inventory:{"donor":"reference"})
    code = cap.overlay(origin,[{}],{})
    assert code["unrelated.py"]==origin["unrelated.py"]
    assert set(code)-set(origin)=={"go2_gen2_deadline_upper_worker.py"}
    changed = [(a,b) for a,b in zip(origin[phase].splitlines(),code[phase].splitlines(),strict=True)
               if a!=b]
    assert len(changed)==4 and all(b"import" in a and b"import" in b for a,b in changed)
    with pytest.raises(ValueError,match="duplicate"):
        cap.overlay(code,[{}],{})


def test_stage_requires_matched_denominators_and_fails_closed():
    def pair(kind):
        return {seed:dict(seed=seed,stage=kind,denominator=16,decision="preliminary_only",
                          promote=False,freeze=False) for seed in cap.SEEDS}
    baseline,high = {},{}
    assert cap.next_stage(baseline,high)["action"]=="hold"
    for kind in cap.STAGES:
        baseline[kind] = pair(kind)
        assert cap.next_stage(baseline,high)["action"]=="collect_remaining"
        high[kind] = pair(kind)
        stage = high[kind][cap.SEEDS[1]]
        stage["decision"] = "reject"
        assert cap.next_stage(baseline,high)["action"]=="stop"
        stage["decision"] = "preliminary_only"
    result = cap.next_stage(baseline,high)
    assert result["action"]=="public_contrast_only" and not result["promote"]
    high["impact"][cap.SEEDS[1]]["denominator"] = 15
    with pytest.raises(ValueError,match="gate"):
        cap.next_stage(baseline,high)
