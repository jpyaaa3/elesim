"""Registration checks for the two early swing signs on each reproduced GPU1 control."""
from copy import deepcopy
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_migration as migration
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_selection as selection

fit = panels.fit


def kit_for(base, number, spec):
    kit = base/("v2-control"+number)
    kit.mkdir()
    fit.store(kit/"request.json", spec)
    fit.marks(kit/"files.sha256", [kit/"request.json"])
    return kit


@pytest.mark.parametrize("number", ("121611","121612","121621","121622"))
def test_lead_only_authorized_jobs(tmp_path, monkeypatch, number):
    monkeypatch.setenv("GO2_BOARD", "1")
    spec = migration.spec(number)
    kit = kit_for(tmp_path, number, spec)
    assert panels.request(kit) == dict(
        board=1, seed=226100+int(number[4]), roles="reference",
        study="lead-plus" if number[5]=="1" else "lead-minus",
        groups={f"control{number}b0":"m2-weak",f"control{number}b1":"m2-new"})
    assert selection.rehosted(kit, spec)
    assert selection.rehosted(tmp_path, spec)
    assert all(migration.bench.TRIAL.fullmatch(k) for k in spec["groups"])


@pytest.mark.parametrize("number", ["121600","121610","121620","121631","121602","121613","121611b0"])
def test_forbid_unregistered_lead(number):
    with pytest.raises(ValueError):
        migration.spec(number)
    assert not migration.bench.TRIAL.fullmatch("control"+number+"b0")


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="lead-minus"),
    dict(study="swing-plus"), dict(groups={"control121611b0":"m2-new","control121611b1":"m2-weak"}),
    dict(groups=migration.spec("120611")["groups"]),
])
def test_reject_cross_binding(tmp_path, monkeypatch, change):
    monkeypatch.setenv("GO2_BOARD", str(change.get("board", 1)))
    kit = kit_for(tmp_path, "121611", migration.spec("121611") | change)
    with pytest.raises(ValueError):
        panels.request(kit)


def authorize(base, monkeypatch, *, bad_score=False, wrong_ref=False, wrong_stage=False, drift=False):
    number = "121622"
    spec = migration.spec(number)
    kit = kit_for(base, number, spec)
    parent = base/"v2-control120620"
    parent.mkdir()
    queue = base/"v2-deadline968"/parent.name
    queue.mkdir(parents=True)
    request = fit.store(queue/"job.json", {"kit":parent.name})
    rows = [dict(changed=[],outcome_equal=True) for _ in range(32)]
    if drift:
        rows[-1]["changed"] = ["write"]
    fit.store(parent/"migration.json", dict(reproduced=True,reference="119320",
                                          image=migration.bench.IMAGE,rows=rows))
    scores = fit.store(parent/"scores.json", dict(public=True))
    review = fit.marks(parent/"review.ok", [parent/"migration.json",parent/"scores.json"])
    monkeypatch.setitem(migration.SPAN_PARENTS, "121120", (parent.name,request,review))
    fit.store(queue/"result.json", dict(request=request, review=review, code=0, state="verified"))
    root = base/("v2-frozen1211" if wrong_stage else "v2-frozen1216")
    loader = root/"workbench/research/experiments"/migration.ENGINE_FILE.name
    loader.parent.mkdir(parents=True)
    loader.write_bytes(migration.ENGINE_FILE.read_bytes())
    monkeypatch.setattr(migration, "ENGINE_FILE", loader)
    role = dict(modules={"go2_compound_trial.py":"signed"}, inputs={"m2-new":"fixed"},
                pins=dict(panels=["weak","new"]))
    cfg = dict(core=kit.name,role="registered")
    ref = "v2-control120610" if wrong_ref else parent.name
    job = dict(spec=spec,role=cfg["role"],modules=role["modules"],plans=role["pins"]["panels"],
               inputs=role["inputs"],reference=ref,reference_scores="other" if bad_score else scores)
    pin = fit.store(root/"inputs.json", dict(public=True,input_only=True,sealed=False,
                    promote=False,image=migration.bench.IMAGE,engine=migration.bench.ENGINE,
                    engine_loader=migration.ENGINE_PIN,jobs={number:job},references={number:ref}))
    monkeypatch.setenv("GO2_REHOST_INPUTS", pin)
    return kit,cfg,role


def test_early_swing_authority(tmp_path, monkeypatch):
    kit,cfg,role = authorize(tmp_path, monkeypatch)
    assert migration.authorized(kit,cfg,role)["reference"] == "v2-control120620"
    changed = deepcopy(role)
    changed["modules"]["go2_compound_trial.py"] = "other"
    with pytest.raises(ValueError, match="controller"):
        migration.authorized(kit,cfg,changed)
    monkeypatch.setenv("GO2_REHOST_INPUTS","bad")
    with pytest.raises(ValueError, match="bindings"):
        migration.authorized(kit,cfg,role)


@pytest.mark.parametrize("bad", ["bad_score","wrong_ref","wrong_stage","drift"])
def test_reference_guard(tmp_path, monkeypatch, bad):
    args = authorize(tmp_path,monkeypatch,**{bad:True})
    with pytest.raises(ValueError):
        migration.authorized(*args)


@pytest.mark.parametrize("number", migration.LEAD_JOBS)
def test_reassemble_early_worker_against_1206_public_actor(tmp_path, number, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_register_lead as register
    from workbench.research.support.go2_gen2_deadline_training_selection import V10
    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    spec = migration.spec(number)
    seed = spec["seed"]
    tag = f"dr{seed}"
    old = "1206"+number[4:]
    template = root/"v2-dev994"/tag/"worker"
    actor = root/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
    frozen = root/"v2-frozen1206/inputs.json"
    auth = root/f"v2-control{old}/control{old}b0.auth.json"
    source = root/"v2-qualification1182"
    if not all(path.exists() for path in (template, actor, frozen, auth, source)):
        pytest.skip("archived public v10 trial and input bindings unavailable")
    assert fit.pin(frozen) == register.PARENT
    signed = fit.read(frozen)["jobs"][old]
    remote = fit.read(auth)["parents"][tag+"_v10"]
    actors = [dict(checkpoint=actor, pin=V10[seed], remote=remote, variant="actor")]
    rows = {name:fit.read(source/(name+".json")) for name in register.PANELS}
    def inputs(base, study):
        assert base == root and study == panels.PUBLIC_REGRESSION
        return rows
    public = panels.inputs
    monkeypatch.setattr(panels, "inputs", inputs)
    assert public(root,spec["study"]) == rows
    custom = panels.carrier(root,spec["study"])
    panels.stage(template,tmp_path,rows,actors,custom)
    role = fit.read(tmp_path/"role.json")
    code = panels.compare_code(tmp_path,role,template,custom)
    job = dict(code=code, modules=role["modules"], spec=spec, reference=signed["reference"],
               plans=role["pins"]["panels"], inputs=role["inputs"])
    register.compare(job,signed)
    for key in ("go2_gen2_phase_worker.py","go2_gen2_deadline_swing_pulse.py","go2_robust_control.py"):
        changed = deepcopy(job)
        changed["modules"][key] = "other"
        with pytest.raises(ValueError):
            register.compare(changed,signed)
