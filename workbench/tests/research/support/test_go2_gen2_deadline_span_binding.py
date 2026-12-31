"""The public 1211 reverse-stop study uses exactly its two reproduced controls."""
from copy import deepcopy
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_migration as migration
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_selection as selection
from workbench.research.support import go2_gen2_deadline_settle_span as span

fit = migration.fit


def write_kit(base, number, request):
    kit = base / ("v2-control" + number)
    kit.mkdir()
    fit.store(kit / "request.json", request)
    fit.marks(kit / "files.sha256", [kit / "request.json"])
    return kit


@pytest.mark.parametrize("number,seed", [("121110", 226101), ("121120", 226102)])
def test_exact_gpu1_pair(tmp_path, monkeypatch, number, seed):
    monkeypatch.setenv("GO2_BOARD", "1")
    spec = migration.spec(number)
    kit = write_kit(tmp_path, number, spec)
    assert panels.request(kit) == dict(
        seed=seed, board=1, roles="controls", study="settle-span",
        groups={f"control{number}b0": "m2-weak", f"control{number}b1": "m2-new"})
    assert selection.rehosted(kit, spec)
    assert not selection.rehosted(Path("v2-control119310"), {"study": panels.PUBLIC_REGRESSION})
    assert all(migration.bench.TRIAL.fullmatch(t) for t in spec["groups"])
    assert migration.SPAN_PARENTS[number][0] == "v2-control1206" + number[-2:]


@pytest.mark.parametrize("number", ["121100", "121111", "121121", "121130", "121110b0"])
def test_no_unregistered_trials(number):
    with pytest.raises(ValueError):
        migration.spec(number)
    assert not migration.bench.TRIAL.fullmatch("control"+number+"b0")


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="reference"), dict(seed=226102),
    dict(study=panels.PUBLIC_REGRESSION),
    dict(groups={"control121110b0": "m2-new", "control121110b1": "m2-weak"}),
    dict(groups={"control120610b0": "m2-weak", "control120610b1": "m2-new"}),
])
def test_reject_changed_pair(tmp_path, monkeypatch, change):
    monkeypatch.setenv("GO2_BOARD", str(change.get("board", 1)))
    kit = write_kit(tmp_path, "121110", migration.spec("121110") | change)
    with pytest.raises(ValueError):
        panels.request(kit)


def test_adapter_uses_only_exposed_controls(tmp_path, monkeypatch):
    exposed = {f"m2-{k}": [{"scene": 8*i+j} for j in range(8)]
               for i,k in enumerate(("weak","new"))}
    def inputs(base, study):
        assert base == tmp_path and study == panels.PUBLIC_REGRESSION
        return exposed
    original = panels.inputs
    monkeypatch.setattr(panels, "inputs", inputs)
    assert original(tmp_path, "settle-span") is exposed
    assert panels.carrier(tmp_path, "settle-span") == (span, ("settle-span", set(range(16))))
    exposed["m2-new"][0] = exposed["m2-weak"][0]
    with pytest.raises(ValueError, match="inventory"):
        panels.carrier(tmp_path, "settle-span")


def authorize(base, monkeypatch, *, parent="v2-control120620", drift=False, stage="1211"):
    number = "121120"
    spec = migration.spec(number)
    kit = write_kit(base, number, spec)
    old = base / "v2-control120620"
    old.mkdir()
    queue = base / "v2-deadline968" / old.name
    queue.mkdir(parents=True)
    request = fit.store(queue / "job.json", {"kit": old.name})
    rows = [dict(changed=[], outcome_equal=True) for _ in range(32)]
    if drift:
        rows[-1]["changed"] = ["write"]
    fit.store(old / "migration.json", dict(reproduced=True, reference="119320",
                                          image=migration.bench.IMAGE, rows=rows))
    review = fit.marks(old / "review.ok", [old / "migration.json"])
    monkeypatch.setitem(migration.SPAN_PARENTS, number, (old.name, request, review))
    fit.store(queue / "result.json", dict(request=request, review=review, code=0, state="verified"))
    root = base / ("v2-frozen" + stage)
    loader = root / "workbench/research/experiments" / migration.ENGINE_FILE.name
    loader.parent.mkdir(parents=True)
    loader.write_bytes(migration.ENGINE_FILE.read_bytes())
    monkeypatch.setattr(migration, "ENGINE_FILE", loader)
    role = dict(modules={"go2_compound_trial.py":"patched"}, inputs={"m2-new":"fixed"},
                pins=dict(panels=["weak","new"]))
    cfg = dict(core=kit.name, role="registered")
    job = dict(spec=spec, role=cfg["role"], modules=role["modules"], plans=role["pins"]["panels"],
               inputs=role["inputs"], reference=parent)
    pin = fit.store(root / "inputs.json", dict(public=True, input_only=True, sealed=False,
                    promote=False, image=migration.bench.IMAGE, engine=migration.bench.ENGINE,
                    engine_loader=migration.ENGINE_PIN, jobs={number:job}))
    monkeypatch.setenv("GO2_REHOST_INPUTS", pin)
    return kit, cfg, role


def test_controls_must_match_frozen_role(tmp_path, monkeypatch):
    kit, cfg, role = authorize(tmp_path, monkeypatch)
    assert migration.authorized(kit, cfg, role)["reference"] == "v2-control120620"
    tampered = deepcopy(role)
    tampered["modules"]["go2_gen2_engine.py"] = "other"
    with pytest.raises(ValueError, match="controller"):
        migration.authorized(kit, cfg, tampered)
    monkeypatch.setenv("GO2_REHOST_INPUTS", "changed")
    with pytest.raises(ValueError, match="bindings"):
        migration.authorized(kit, cfg, role)


@pytest.mark.parametrize("invalid", [dict(parent="v2-control120610"), dict(drift=True),
                                      dict(stage="1206")])
def test_require_same_seed_unchanged_reproduction_and_separate_stage(tmp_path, monkeypatch, invalid):
    args = authorize(tmp_path, monkeypatch, **invalid)
    with pytest.raises(ValueError):
        migration.authorized(*args)


@pytest.mark.parametrize("number", ["121110", "121120"])
def test_rebuild_frozen_controls_without_changing_phase_worker(tmp_path, number):
    from workbench.research.support import go2_gen2_deadline_register_span as registration
    from workbench.research.support.go2_gen2_deadline_training_selection import V10

    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    seed = migration.spec(number)["seed"]
    tag = f"dr{seed}"
    old = "1206" + number[-2:]
    template = root / "v2-dev994" / tag / "worker"
    actor = root / f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
    frozen = root / "v2-frozen1206/inputs.json"
    auth = root / f"v2-control{old}/control{old}b0.auth.json"
    source = root / "v2-qualification1182"
    if not all(path.exists() for path in (template, actor, frozen, auth, source)):
        pytest.skip("archived public v10 trial and input bindings unavailable")
    assert fit.pin(frozen) == registration.PARENT
    control = fit.read(frozen)["jobs"][old]
    remote = fit.read(auth)["parents"][tag+"_v10"]
    actors = [dict(checkpoint=actor, pin=V10[seed], remote=remote, variant=key)
              for key in ("actor", "off")]
    rows = {name:fit.read(source/(name+".json")) for name in registration.PANELS}
    scenes = {r["scene"] for group in rows.values() for r in group}
    custom = (span, ("settle-span", scenes))
    panels.stage(template, tmp_path, rows, actors, custom)
    role = fit.read(tmp_path / "role.json")
    code = panels.compare_code(tmp_path, role, template, custom)
    registration.compare(dict(code=code, modules=role["modules"], spec=migration.spec(number),
                              plans=role["pins"]["panels"], inputs=role["inputs"]), control)
