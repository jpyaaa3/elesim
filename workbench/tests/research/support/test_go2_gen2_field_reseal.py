"""Synthetic study only. Neither the arm generator nor the real draw runs."""
from copy import deepcopy

import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint, read
from workbench.research.support import go2_gen2_field_reseal as field
from workbench.research.support import go2_gen2_second_reseal as seal
from workbench.research.support import go2_gen2_stage_two_development as dev
from workbench.tests.research.support.test_go2_gen2_second_reseal import _capture, _cases, study


def _replace(path, obj):
    path.unlink()
    return dev._write(path, obj)


@pytest.fixture
def synthetic(monkeypatch):
    def ticks(b):
        start = 210 + b.index*60 + (b.seed-dev.SEEDS[b.split])//5 + (8 if b.split == "B" else 0)
        return list(range(start, start+8))

    monkeypatch.setattr(dev, "_releases", ticks)
    monkeypatch.setattr(dev, "_payload", lambda b: ("GH"[b.index%2], (.10, .30, .25, .50)[b.index]))


@pytest.fixture
def stopped(synthetic, study, tmp_path, monkeypatch):
    previous = tmp_path/"field"
    registration = seal.build(previous, **study)
    selector = previous/"select"
    selector.mkdir()
    auth = read(study["selector"]/"approval.json")
    cases = [dict(name=f"keep{i}", key="WQ", n=700+i, tail=220) for i in range(78)]
    retention = dev._write(selector/"retention.json", dict(
        stage=2, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
        promote=False, replay_required=True, cases=cases, by_name={c["name"]: {} for c in cases},
        parents={k: v for k, v in auth["weights"].items() if k.startswith("prev")}))
    auth.update(screen="first248arm", eligible=True, promote=False, registration_sha256=registration,
                retention_sha256=retention)
    approval = dev._write(selector/"approval.json", auth)
    inputs = {}
    for name in field.OPENED:
        inputs[name] = _capture(previous, name, auth, approval)
        receipt = previous/("jobs-"+name)/"optimized/work/trials/receipt.json"
        _replace(receipt, dict(read(receipt), accepted=True))
    seeds = {s: dict(passed=31, lost=[], unsafe=["A-load-WE-3"], action="rollback", reject=True,
                     failed=[dict(name="A-load-WE-3", tick=t, reason=r)])
             for s, (t, r) in field.FAILURE.items()}
    result = dict(
        stage=2, criteria_version=2, gpu_uuid=auth["gpu_uuid"], weights=auth["weights"],
        registration_sha256=registration, approval_sha256=approval, retention_sha256=retention,
        retention_required=True, next_trial=None, paired_motion=False, stop=True, promote=False,
        eligible_for_B=False, inputs=inputs, unexecuted=[b.name for b in dev.batches(0)][4:],
        bundle=auth["screen_bundle"], splits=dict(
            A=dict(executed=32, missing=64, stop=True, seeds=seeds),
            B=dict(executed=0, missing=96, stop=False)))
    development = dev._write(selector/"development-04.json", result)
    for attr, pin in dict(BASE=fingerprint(study["previous"]/"registration.json"),
                          REGISTRATION=registration, APPROVAL=approval, DEVELOPMENT=development,
                          RETENTION=retention).items():
        monkeypatch.setattr(field, attr, pin)
    extra = tmp_path/"extra.json"
    dev._write(extra, [dict(key="SE", n=130)])
    return dict(previous=previous, selector=selector, approval_sha256=approval,
                development_sha256=development, history=dict(train=[], screen=[extra], regression=[]))


def test_preserve_suffix_and_lineage(stopped, tmp_path, monkeypatch):
    source = stopped["previous"]
    old = read(source/"registration.json")
    original = {p: fingerprint(p) for p in source.rglob("*.json")}
    out = tmp_path/"next"
    generated = []

    def generate(b):
        generated.append((b.name, b.seed))
        return _cases(b)

    monkeypatch.setattr(dev, "materialize", generate)
    pin = field.build(out, **stopped)
    assert generated == [(name, 2700221) for name in field.OPENED]
    assert field.verify(out, registration_sha256=pin, **stopped) == pin
    assert {p: fingerprint(p) for p in source.rglob("*.json")} == original
    meta = read(out/"registration.json")
    proof = meta["reseal"]
    assert proof["previous_reseal"] == old["reseal"] and proof["previous_sha256"] == field.REGISTRATION
    assert meta["attempt"] == 0 and meta["seeds"] == old["seeds"] and proof["attempt"] == 2
    assert tuple(proof["replaced"]) == field.OPENED
    assert len(meta["exposed"]) == len(old["exposed"])+32+78+1
    assert field.RETENTION in meta["history"]["regression"]
    assert (out/"B.json").read_bytes() == (source/"B.json").read_bytes()
    assert len(dev.inventory(read(out/"A.json")+read(out/"B.json"))) == 192
    for split in "AB":
        for name, before in old["splits"][split].items():
            after = fingerprint(out/name/"plans/public.json")
            if name in field.OPENED:
                assert after != before and before in meta["history"]["regression"]
                assert proof["replaced"][name] == dict(seed=2700221, old_sha256=before, new_sha256=after)
            else:
                assert before == after
    with pytest.raises(FileExistsError):
        field.build(out, **stopped)
    with pytest.raises(ValueError, match="inside frozen"):
        field.build(source/"next", **stopped)


@pytest.mark.parametrize("attempt", [0, 1, 3, 2., True])
def test_cannot_select_draw(stopped, tmp_path, attempt):
    with pytest.raises(ValueError, match="generation"):
        field.build(tmp_path/"next", **stopped, attempt=attempt)


def test_prior_attempt_cannot_be_flattened(stopped):
    meta = read(stopped["previous"]/"registration.json")
    meta["reseal"]["replaced"]["dev2Aload1"]["seed"] = 2700021
    with pytest.raises(ValueError, match="earlier replacement"):
        field._lineage(meta, 2)


def test_old_dispatch_role_is_required(stopped, tmp_path):
    path = stopped["previous"]/"jobs-dev2Aload2/optimized/work/trials/receipt.json"
    receipt = read(path)
    receipt["files"].pop("dr226101-A-load-WE-2.npz")
    _replace(path, receipt)
    with pytest.raises(ValueError, match="unverified exposed"):
        field.build(tmp_path/"next", **stopped)


@pytest.mark.parametrize("trace", ["jobs-dev2Aload_arm1/state", "dev2Barm_switch3/plans/d2.json",
                                   "select/dev2Bload0.log", "dev2Aarm_switch0-verified.json"])
def test_unfinished_acquisition_rejects_reuse(stopped, tmp_path, trace):
    path = stopped["previous"]/trace
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="acquisition trace"):
        field.build(tmp_path/"next", **stopped)


@pytest.mark.parametrize("key", ["approval_sha256", "development_sha256"])
def test_reject_caller_repin(stopped, tmp_path, key):
    stopped[key] = "0"*64
    with pytest.raises(ValueError, match="different field review"):
        field.build(tmp_path/"next", **stopped)


def test_reject_wrong_failure_or_unaccepted_capture(stopped, tmp_path, monkeypatch):
    receipt = stopped["previous"]/"jobs-dev2Aload3/optimized/work/trials/receipt.json"
    original = read(receipt)
    _replace(receipt, dict(original, accepted=False))
    with pytest.raises(ValueError, match="field evidence"):
        field.build(tmp_path/"next", **stopped)
    _replace(receipt, original)
    source = stopped["selector"]/"development-04.json"
    result = read(source)
    result["splits"]["A"]["seeds"]["226102"]["failed"][0]["tick"] += 1
    stopped["development_sha256"] = _replace(source, result)
    monkeypatch.setattr(field, "DEVELOPMENT", stopped["development_sha256"])
    with pytest.raises(ValueError, match="field rollback"):
        field.build(tmp_path/"next", **stopped)


@pytest.mark.parametrize("which", ["new", "suffix"])
def test_changed_label_does_not_make_previous_scene_fresh(stopped, tmp_path, which):
    if which == "new":
        case = _cases(dev.Batch("A", 2700221, "load", 3))[0]
    else:
        case = read(stopped["previous"]/"dev2Bload0/plans/public.json")[0]
    _replace(stopped["history"]["screen"][0], [dict(case, name="earlier", tail=100)])
    out = tmp_path/"next"
    with pytest.raises(ValueError, match="reused scene"):
        field.build(out, **stopped)
    assert not out.exists()


def test_reconstructs_history_and_seed_even_if_rehashed(stopped, tmp_path):
    out = tmp_path/"next"
    pin = field.build(out, **stopped)
    incomplete = deepcopy(stopped)
    incomplete["history"]["screen"] = []
    with pytest.raises(ValueError, match="provenance"):
        field.verify(out, registration_sha256=pin, **incomplete)
    changed = read(out/"registration.json")
    changed["reseal"]["replaced"]["dev2Aload3"]["seed"] += 1
    pin = _replace(out/"registration.json", changed)
    with pytest.raises(ValueError, match="provenance"):
        field.verify(out, registration_sha256=pin, **stopped)
