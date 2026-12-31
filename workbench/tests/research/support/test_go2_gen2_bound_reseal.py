"""Check the third draw on synthetic inputs only."""
import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint, read
from workbench.research.support import go2_gen2_bound_reseal as bound
from workbench.research.support import go2_gen2_field_reseal as field
from workbench.research.support import go2_gen2_stage_two_development as dev
from workbench.tests.research.support.test_go2_gen2_field_reseal import _replace, stopped, synthetic
from workbench.tests.research.support.test_go2_gen2_second_reseal import _capture, _cases, study


def _draw(batch):
    cases = _cases(batch)
    if batch.stratum == "load_arm":
        for c in cases:
            c.update(gen2_dynamic_support="carriage", domain="gen2-arm")
            c["gen2_probe"] = dict(arm="axis", axis=0, half_ticks=1,
                                   q=[[x, 0., 0., 0.] for x in (0., .01, 0.)])
            c["scene"] = dev.scene_id(c)
    return cases


@pytest.fixture
def opened(stopped, tmp_path, monkeypatch):
    root = tmp_path/"field320"
    registration = field.build(root, **stopped)
    selector = root/"select"
    selector.mkdir()
    auth = read(stopped["selector"]/"approval.json")
    auth.update(screen="bound320arm", registration_sha256=registration)
    pin = dev._write(selector/"approval.json", auth)
    (selector/"retention.json").write_bytes((stopped["selector"]/"retention.json").read_bytes())
    inputs = {}
    for name in bound.OPENED:
        inputs[name] = _capture(root, name, auth, pin)
        job = root/("jobs-"+name)
        if name == bound.OPENED[-1]:
            path = job/"transport.json"
            table = read(path)
            table["records"]["load_arm"] = table["records"].pop("load")
            inputs[name] = _replace(path, table)
        stamp = job/"optimized/work/trials/receipt.json"
        _replace(stamp, dict(read(stamp), accepted=True))
    key = "A-load_arm-WQ-0"
    scores = {"226101": dict(passed=40, reject=False, lost=[], unsafe=[], failed=[]),
              "226102": dict(passed=39, reject=True, lost=[key], unsafe=[key], action="rollback",
                             failed=[dict(name=key, tick=597, reason="early_termination")])}
    report = read(stopped["selector"]/"development-04.json")
    report.update(inputs=inputs, registration_sha256=registration, approval_sha256=pin,
                  unexecuted=[b.name for b in dev.batches(0)][5:])
    report["splits"]["A"].update(executed=40, missing=56, seeds=scores)
    development = dev._write(selector/"development-05.json", report)
    result = dev._write(selector/"result.json", dict(
        approval=pin, streams=[3, 3], promote=False, paired_and_retained=False))
    for attr, value in dict(REGISTRATION=registration, DEVELOPMENT=development,
                            APPROVAL=pin, RESULT=result).items():
        monkeypatch.setattr(bound, attr, value)
    monkeypatch.setattr(dev, "materialize", _draw)
    return dict(previous=root, extra=dict(train={}, screen={}, regression={}))


def test_unchanged_unobserved_152(opened, tmp_path):
    out = tmp_path/"next"
    src = opened["previous"]
    old = read(src/"registration.json")
    pin = bound.register(out, **opened)
    assert bound.register(out, verify_pin=pin, **opened) == pin
    meta = read(out/"registration.json")
    assert meta["reseal"]["previous_reseal"] == old["reseal"]
    assert (src/"B.json").read_bytes() == (out/"B.json").read_bytes()
    assert len(meta["exposed"]) == len(old["exposed"])+40
    assert tuple(meta["reseal"]["replaced"]) == bound.OPENED
    assert len(dev.inventory(read(out/"A.json")+read(out/"B.json"))) == 192
    for split in "AB":
        for name, original in old["splits"][split].items():
            changed = original != fingerprint(out/name/"plans/public.json")
            assert changed == (name in bound.OPENED)
    with pytest.raises(FileExistsError):
        bound.register(out, **opened)
    (out/"dev2Aload_arm0/plans/public.json").write_text("[]")
    with pytest.raises(ValueError):
        bound.register(out, verify_pin=pin, **opened)


@pytest.mark.parametrize("issue", ["unseen", "receipt", "identity", "profile", "outcome"])
def test_no_publication_on_inconsistent_history(opened, tmp_path, monkeypatch, issue):
    src = opened["previous"]
    if issue == "unseen":
        (src/"jobs-dev2Aload_arm1").mkdir()
    elif issue == "receipt":
        (src/"jobs-dev2Aload_arm0/optimized/work/trials/receipt.json").write_text('{"files": {}}')
    elif issue == "identity":
        plan = src/"dev2Bload0/plans/public.json"
        opened["extra"]["regression"][plan] = fingerprint(plan)
    elif issue == "profile":
        monkeypatch.setattr(dev, "materialize", _cases)
    else:
        path = src/"select/development-05.json"
        report = read(path)
        report["splits"]["A"]["seeds"]["226102"]["unsafe"] = []
        monkeypatch.setattr(bound, "DEVELOPMENT", _replace(path, report))
    out = tmp_path/"next"
    with pytest.raises((ValueError, KeyError)):
        bound.register(out, **opened)
    assert not out.exists()
