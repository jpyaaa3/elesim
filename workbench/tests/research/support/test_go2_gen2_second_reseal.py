"""No physical dispatch. Keep the complete unopened suffix byte-for-byte."""
from copy import deepcopy

import pytest

from workbench.research.analysis.go2_gen2_stage_two_admission import ACTORS, GPU
from workbench.research.analysis.go2_robust_acceptance_registry import digest, fingerprint, read
from workbench.research.support import go2_gen2_second_reseal as seal
from workbench.research.support import go2_gen2_stage_two_development as dev


def _cases(batch):
    cases = []
    for key, n in zip(dev.COMMANDS, dev._releases(batch), strict=True):
        row = dict(name=f"{batch.split}-{batch.stratum}-{key}-{batch.index}", n=n,
                   key=key, tail=300, stratum=batch.stratum, split=batch.split)
        if batch.stratum != "arm_switch":
            mode, kg = dev._payload(batch)
            row["gen2_carry"] = dict(expected=dict(mode=mode, payload=dict(mass_kg=kg)))
        if batch.stratum != "load":
            row.update(dynamic=True, gen2_probe=dict(q=[[.01*(batch.index+1), 0., 0., 0.]]))
        if batch.stratum == "arm_switch":
            row["switch"] = [[10, [1., 0., 0.]]]
        cases.append(dict(row, scene=dev.scene_id(row)))
    return cases


def _capture(root, name, auth, pin):
    path = root/name/"plans"
    cases = read(path/"public.json")
    rows = [dict(c, name=tag+"-"+c["name"]) for tag in seal.LABELS for c in cases]
    plan = dev._write(path/"d2.json", rows)
    job = root/("jobs-"+name)
    trials = job/"optimized/work/trials"
    trials.mkdir(parents=True)
    dev._write(trials/"receipt.json", dict(files={r["name"]+".npz": digest(r["name"]) for r in rows}))
    groups = {tag: {c["name"]: dict(sha256=digest(tag+"-"+c["name"])) for c in cases}
              for tag in seal.LABELS}
    return dev._write(job/"transport.json", dict(trial=name, split="A", weights=auth["weights"],
                      bundle=auth["screen_bundle"], public_only=False, approval_sha256=pin,
                      plan=plan, records=dict(load=groups)))


@pytest.fixture
def study(tmp_path, monkeypatch):
    previous = tmp_path/"source"
    selector = previous/"selector"
    history = {}
    for i, cat in enumerate(("train", "screen", "regression")):
        source = tmp_path/(cat+".json")
        dev._write(source, [dict(key="WQ", n=150+i)])
        history[cat] = [source]
    monkeypatch.setattr(dev, "materialize", _cases)
    reg = dev.build(previous, history=history)
    selector.mkdir()
    hold = dev._write(selector/"retention.json", dict(cases=[dict(key="SE", n=200)]))
    auth = dict(stage=2, criteria_version=2, weights={k: digest(k) for k in ACTORS},
                gpu_uuid=GPU, screen_bundle=digest("sim"), registration_sha256=reg, retention_sha256=hold)
    pin = dev._write(selector/"approval.json", auth)
    names = [b.name for b in dev.batches(0)]
    inputs = {name: _capture(previous, name, auth, pin) for name in names[:2]}
    stopped = dict(stop=True, promote=False, paired_motion=False, eligible_for_B=False,
                   approval_sha256=pin, registration_sha256=reg, next_trial=None, inputs=inputs,
                   splits=dict(A=dict(executed=16), B=dict(executed=0)), unexecuted=names[2:],
                   bundle=auth["screen_bundle"], weights=auth["weights"])
    dev_pin = dev._write(selector/"development-02.json", stopped)
    retest = previous/"retest.json"
    dev._write(retest, [dict(key="WQ", n=420)])
    return dict(previous=previous, selector=selector, approval_sha256=pin, development_sha256=dev_pin,
                history=dict(train=[], screen=[], regression=[retest]))


def test_reseals_only_two_batches_and_preserves_prior_review(study, monkeypatch):
    before = study["previous"]
    out = before/"new-kit/reserved"
    old = read(before/"registration.json")
    created = []

    def generate(batch):
        created.append(batch.name)
        return _cases(batch)

    monkeypatch.setattr(dev, "materialize", generate)
    pin = seal.build(out, **study)
    assert created == ["dev2Aload0", "dev2Aload1"]
    assert seal.verify(out, registration_sha256=pin, **study) == pin
    assert read(before/"registration.json") == old
    manifest = read(out/"registration.json")
    assert len(manifest["exposed"]) == len(old["exposed"])+16+2
    assert manifest["panel_sha256"]["B"] == old["panel_sha256"]["B"]
    assert manifest["seeds"] == old["seeds"]
    assert len(dev.inventory(read(out/"A.json")+read(out/"B.json"))) == 192
    for split in "AB":
        for name, previous in old["splits"][split].items():
            actual = fingerprint(out/name/"plans/public.json")
            if name in ("dev2Aload0", "dev2Aload1"):
                assert actual != previous and previous in manifest["history"]["regression"]
                assert manifest["reseal"]["replaced"][name] == dict(
                    seed=dev.SEEDS["A"]+100, old_sha256=previous, new_sha256=actual)
            else:
                assert actual == previous
    with pytest.raises(FileExistsError):
        seal.build(out, **study)


@pytest.mark.parametrize("path", ["jobs-dev2Aload2/state.json", "dev2Bload0/plans/d2.json",
                                  "selector/dev2Aload_arm1.log", "dev2Aarm_switch3/workbench"])
def test_may_not_reuse_even_an_incomplete_acquisition(study, path):
    root = study["previous"]
    p = root/path
    p.parent.mkdir(exist_ok=True)
    p.touch()
    with pytest.raises(ValueError, match="acquisition trace"):
        seal.build(root/"reserved", **study)


@pytest.mark.parametrize("category", ["train", "screen", "regression"])
@pytest.mark.parametrize("fresh", [True, False])
def test_exposure_matching_any_mirrored_input_stops_publication(study, category, fresh):
    root = study["previous"]
    if fresh:
        example = _cases(next(dev.batches(1)))[0]
    else:
        example = read(root/"dev2Bload0/plans/public.json")[0]
    path = root/"already-exposed.json"
    dev._write(path, [dict(example, key="WE", name="other")])
    study["history"][category].append(path)
    with pytest.raises(ValueError, match="reused scene"):
        seal.build(root/"reserved", **study)
    assert not (root/"reserved/registration.json").exists()


@pytest.mark.parametrize("broken", ["approval", "development", "receipt", "public", "attempt", "mode"])
def test_binding_rejects_wrong_input_or_draw(study, monkeypatch, broken):
    root = study["previous"]
    if broken in ("approval", "development"):
        study[broken+"_sha256"] = "f"*64
    elif broken == "receipt":
        (root/"jobs-dev2Aload1/optimized/work/trials/receipt.json").write_text('{"files":{}}')
    elif broken == "public":
        (root/"dev2Bload_arm0/plans/public.json").write_text("[]")
    elif broken == "attempt":
        study["attempt"] = 2
    else:
        def invalid(batch):
            cases = _cases(batch)
            cases[0]["gen2_carry"]["expected"]["mode"] = "H"
            return cases
        monkeypatch.setattr(dev, "materialize", invalid)
    with pytest.raises(ValueError):
        seal.build(root/"reserved", **study)


def test_replay_recomputes_the_expected_exposure_ledger(study):
    out = study["previous"]/"reserved"
    pin = seal.build(out, **study)
    changed = deepcopy(study)
    changed["history"]["regression"] = []
    with pytest.raises(ValueError, match="different replacement"):
        seal.verify(out, registration_sha256=pin, **changed)
