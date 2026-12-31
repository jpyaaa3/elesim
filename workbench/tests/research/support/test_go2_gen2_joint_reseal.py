"""Check withdrawal of opened A batches and the two mass diagnostics."""
import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import read
from workbench.research.support import go2_gen2_bound_reseal as bound
from workbench.research.support import go2_gen2_joint_reseal as joint
from workbench.research.support import go2_gen2_stage_two_development as dev
from workbench.tests.research.support.test_go2_gen2_bound_reseal import (
    _capture, _replace, opened, stopped, study, synthetic,
)


@pytest.fixture
def failed_joint(opened, tmp_path, monkeypatch):
    root = tmp_path/"field413"
    reg = bound.register(root, **opened)
    selector = root/"select"
    selector.mkdir()
    prior = opened["previous"]/"select"
    auth = dict(read(prior/"approval.json"), screen="joint413arm", registration_sha256=reg)
    pin = dev._write(selector/"approval.json", auth)
    (selector/"retention.json").write_bytes((prior/"retention.json").read_bytes())
    inputs = {}
    for name in joint.OPENED:
        inputs[name] = _capture(root, name, auth, pin)
        job = root/("jobs-"+name)
        if "arm" in name:
            path = job/"transport.json"
            table = read(path)
            table["records"]["load_arm"] = table["records"].pop("load")
            inputs[name] = _replace(path, table)
        stamp = job/"optimized/work/trials/receipt.json"
        _replace(stamp, dict(read(stamp), accepted=True))
    key = "A-load_arm-WQ-1"
    score = dict(passed=47, reject=True, lost=[], unsafe=[key], action="rollback",
                 failed=[dict(name=key, tick=624, reason="home100")])
    report = read(prior/"development-05.json")
    report.update(inputs=inputs, registration_sha256=reg, approval_sha256=pin,
                  unexecuted=[b.name for b in dev.batches(0)][6:])
    report["splits"]["A"].update(executed=48, missing=48)
    report["splits"]["A"]["seeds"] = dict.fromkeys(["226101", "226102"], score)
    development = dev._write(selector/"development-06.json", report)
    result = dev._write(selector/"result.json", dict(
        approval=pin, streams=[3, 3], promote=False, paired_and_retained=False))
    probes = []
    panels, upper = [], []
    for i in range(2):
        path = root/f"half573{i}/plans/d2.json"
        path.parent.mkdir(parents=True)
        probes.append(dev._write(path, [dict(n=100+i, key="WQ")]))
        panel = tmp_path/f"public{i}.json"
        panels.append(dev._write(panel, [dict(n=130+i, key="WQ")]))
        opened["extra"]["regression"][panel] = panels[-1]
        cap = tmp_path/f"cap{i}.json"
        upper.append(dev._write(cap, [dict(n=160+i, key="WQ")]))
        opened["extra"]["regression"][cap] = upper[-1]
    for attr, value in dict(REGISTRATION=reg, DEVELOPMENT=development, APPROVAL=pin,
                            RESULT=result, HALF=probes, HALF_PANEL=panels, UPPER_PANEL=upper).items():
        monkeypatch.setattr(joint, attr, value)
    return dict(previous=root, extra=opened["extra"])


def test_preserve_unseen_and_exclude_probes(failed_joint, tmp_path):
    out = tmp_path/"next"
    pin = joint.register(out, **failed_joint)
    assert joint.register(out, verify_pin=pin, **failed_joint) == pin
    old = read(failed_joint["previous"]/"registration.json")
    meta = read(out/"registration.json")
    assert set(joint.HALF) <= meta["history"]["regression"].keys()
    assert set(joint.HALF_PANEL) <= meta["history"]["regression"].keys()
    assert set(joint.UPPER_PANEL) <= meta["history"]["regression"].keys()
    assert meta["panel_sha256"]["B"] == old["panel_sha256"]["B"]
    for k, sha in old["splits"]["A"].items():
        assert (meta["splits"]["A"][k] != sha) == (k in joint.OPENED)


@pytest.mark.parametrize("bad", ["changed_probe", "missing_panel", "missing_cap", "unrecorded", "outcome"])
def test_no_draw_on_contamination(failed_joint, tmp_path, monkeypatch, bad):
    root = failed_joint["previous"]
    if bad == "changed_probe":
        (root/"half5731/plans/d2.json").write_text("[]")
    elif bad == "missing_panel":
        del failed_joint["extra"]["regression"][tmp_path/"public1.json"]
    elif bad == "missing_cap":
        del failed_joint["extra"]["regression"][tmp_path/"cap0.json"]
    elif bad == "unrecorded":
        (root/"jobs-dev2Aload_arm2").mkdir()
    else:
        path = root/"select/development-06.json"
        report = read(path)
        report["splits"]["A"]["seeds"]["226101"]["lost"] = ["other"]
        monkeypatch.setattr(joint, "DEVELOPMENT", _replace(path, report))
    out = tmp_path/"next"
    with pytest.raises((ValueError, KeyError)):
        joint.register(out, **failed_joint)
    assert not out.exists()
