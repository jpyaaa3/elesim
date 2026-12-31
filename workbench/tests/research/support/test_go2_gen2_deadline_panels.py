"""Public post-screen cohorts never dispatch private or incomplete rows."""
import pytest

from workbench.research.support import go2_gen2_deadline_panels as panels


def make(kit, *, board=2, seed=226102, cohort="m2", roles="reference", batches=None):
    trial = dict(board=board, seed=seed, study=cohort, roles=roles,
                 groups=batches or {"a1q":"m2-weak","b2q":"m2-new"})
    cfg = kit/"request.json"
    panels.fit.store(cfg,trial)
    panels.fit.marks(kit/"files.sha256",[cfg])
    return trial


@pytest.mark.parametrize("spec", [
    {"cohort":"sidefoot-m2"}, {"cohort":"practical"}, {"roles":"all"}, {"board":1},
    {"cohort":"halfload","batches":{"trial":"restart"}},
    {"cohort":"settle","roles":"candidate","batches":{"trial":"restart"}},
    {"batches":{"case":"m2-weak"}}, {"batches":{"a1q":"m2-weak","b2q":"impact-new"}},
    {"batches":{"../a1q":"m2-weak","b2q":"m2-new"}},
    {"batches":{"a1q":"m2-new","b2q":"m2-new"}},
])
def test_bad_registration_stops_before_scheduling(tmp_path,monkeypatch,spec):
    monkeypatch.setenv("GO2_BOARD","2")
    make(tmp_path,**spec)
    with pytest.raises(ValueError):
        panels.request(tmp_path)


@pytest.mark.parametrize(("board", "roles"), [(2, "reference"), (1, "controls"), (1, "candidate")])
@pytest.mark.parametrize("study", ("screen1182", "screen1189"))
def test_fresh_screen_only_admits_gpu1_actor(tmp_path, monkeypatch, board, roles, study):
    monkeypatch.setenv("GO2_BOARD", str(board))
    make(tmp_path, cohort=study, board=board, roles=roles)
    with pytest.raises(ValueError, match="unregistered first"):
        panels.request(tmp_path)


@pytest.mark.parametrize(("board", "roles"), [(1, "reference"), (2, "controls"), (1, "learned")])
def test_exposed_regression_is_only_gpu1_original_controls(tmp_path, monkeypatch, board, roles):
    monkeypatch.setenv("GO2_BOARD", str(board))
    make(tmp_path, cohort=panels.PUBLIC_REGRESSION, board=board, roles=roles)
    with pytest.raises(ValueError, match="unregistered"):
        panels.request(tmp_path)


def test_exposed_needs_authenticated_first_rejection(tmp_path, monkeypatch):
    from workbench.research.support import go2_gen2_deadline_exposed as r
    monkeypatch.setattr(r.screen, "read", lambda p: dict(review=r.REVIEW, state="verified", code=0))
    first = dict(first="hold", missing=[], rows=dict.fromkeys(range(16)))
    second = dict(rows={})
    monkeypatch.setattr(r.screen, "collect", lambda *a, **kw: (None, None, {226101:first, 226102:second}))
    with pytest.raises(ValueError, match="rejected public"):
        r.exposed(tmp_path)
    first["first"] = "reject"
    assert r.exposed(tmp_path) == first["rows"]
    second["rows"] = first["rows"]
    with pytest.raises(ValueError, match="rejected public"):
        r.exposed(tmp_path)


@pytest.mark.parametrize("study", panels.PANEL_SETS)
def test_replay_only_on_designated_board(tmp_path,monkeypatch,study):
    gpu1_controls = (study in panels.LOADED_HIP_STUDIES or study in panels.BRAKING_STUDIES
                     or study in ("m2impact", "settle-span", panels.PUBLIC_REGRESSION))
    board = 1 if gpu1_controls or study in {*panels.FRESH_CODES, *panels.PULSE_STUDIES, *panels.SWING_STUDIES, *panels.selection.SIGNED_STUDIES, "load-ramp"} else 2
    monkeypatch.setenv("GO2_BOARD", str(board))
    prefix = "control121110b" if study == "settle-span" else "run"
    if study in panels.LEAD_STUDIES:
        prefix = f"control12161{1+panels.LEAD_STUDIES.index(study)}b"
    elif study in panels.COMPRESS_STUDIES:
        prefix = f"control12181{1+panels.COMPRESS_STUDIES.index(study)}b"
    elif study in panels.RETENTION_STUDIES:
        prefix = f"control12251{1+panels.RETENTION_STUDIES.index(study)}b"
    elif study in panels.ONSET_STUDIES:
        prefix = "control122711b"
    elif study in panels.RECEIVE_STUDIES:
        prefix = f"control12311{1+panels.RECEIVE_STUDIES.index(study)}b"
    elif study in panels.PICK_STUDIES:
        prefix = "control123211b"
    elif study in panels.MOMENT_STUDIES:
        prefix = f"control12331{1+panels.MOMENT_STUDIES.index(study)}b"
    labels = {f"{prefix}{i}":label for i,label in enumerate(panels.PANEL_SETS[study])}
    roles = "controls" if study in ("halfload", "footing", "edge-brake", "touchdown-m2", "third-m2", "third-impact", "settle-gap-m2", "settle-gap-impact", "tripod-m2", "tripod-impact", "footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact", "level-m2", "level-impact", "anchor-m2", "anchor-impact", "trunk-m2", "trunk-impact", "damping-m2", "damping-impact", "rear-guard", "upper-hip", "moment", "heave", "front-pulse", "front-step", *panels.RESTART_STUDIES) else "reference"
    spec = make(tmp_path, board=board, seed=226100+board, cohort=study, batches=labels,
                roles="controls" if gpu1_controls else roles)
    assert panels.request(tmp_path) == spec
    (tmp_path/"request.json").write_text("{}")
    with pytest.raises(panels.fit.subprocess.CalledProcessError):
        panels.request(tmp_path)


@pytest.mark.parametrize("study", (*panels.RESTART_STUDIES, "front-pulse", "front-step", "footing", "edge-brake", "touchdown-m2", "third-m2", "third-impact", "settle-gap-m2", "settle-gap-impact", "tripod-m2", "tripod-impact", "footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact", "level-m2", "level-impact", "anchor-m2", "anchor-impact", "trunk-m2", "trunk-impact", "damping-m2", "damping-impact", "rear-guard", "upper-hip", "moment", "heave"))
def test_brake_requires_matched_controls(tmp_path, monkeypatch, study):
    monkeypatch.setenv("GO2_BOARD", "2")
    make(tmp_path, cohort=study, batches={f"run{i}":k for i,k in enumerate(panels.PANEL_SETS[study])}, roles="reference")
    with pytest.raises(ValueError, match="unregistered"):
        panels.request(tmp_path)


@pytest.mark.parametrize("board,roles", [(2, "reference"), (1, "controls"), (1, "learned")])
def test_ramp_rejects_other_boards_and_roles(tmp_path, monkeypatch, board, roles):
    monkeypatch.setenv("GO2_BOARD", str(board))
    make(tmp_path, board=board, seed=226101, cohort="load-ramp", roles=roles,
         batches={"one": "m2-weak", "two": "m2-new"})
    with pytest.raises(ValueError, match="public ramp only"):
        panels.request(tmp_path)


@pytest.mark.parametrize("panel", ["impact", "upper-m2", "upper-impact"])
@pytest.mark.parametrize("board,seed,roles", [
    (1, 226102, "controls"), (2, 226101, "controls"), (1, 226101, "reference"),
    (1, 226101, "comparison"), (1, 226101, "candidate"), (1, 226101, "learned"),
])
def test_loaded_hip_public_scope(tmp_path, monkeypatch, panel, board, seed, roles):
    monkeypatch.setenv("GO2_BOARD", str(board))
    batches = {f"run{i}": label for i, label in enumerate(panels.PANEL_SETS[panel])}
    spec = make(tmp_path, board=board, seed=seed, cohort="load-hip-" + panel, batches=batches, roles=roles)
    if (panel, board, seed, roles) == ("impact", 1, 226102, "controls"):
        assert panels.request(tmp_path) == spec
    else:
        with pytest.raises(ValueError, match="unregistered"):
            panels.request(tmp_path)


@pytest.mark.parametrize("panel", ["impact", "upper-m2", "upper-impact"])
def test_loaded_hip_reuses_original_inputs(tmp_path, monkeypatch, panel):
    from workbench.research import support

    study = "load-hip-" + panel
    assert panels.PANEL_SETS[study] == panels.PANEL_SETS[panel]
    rows = {label: [{"scene": 8*i + j} for j in range(8)]
            for i, label in enumerate(panels.PANEL_SETS[panel])}
    adapter, registered = object(), object()
    original_inputs, original_carrier = panels.inputs, panels.carrier

    def reference_inputs(base, name):
        assert base == tmp_path and name == panel
        return rows

    def upper_carrier(base, name):
        assert base == tmp_path and name == panel and panel.startswith("upper-")
        return object(), registered

    monkeypatch.setattr(support, "go2_gen2_deadline_loaded_hip", adapter, raising=False)
    monkeypatch.setattr(panels, "inputs", reference_inputs)
    monkeypatch.setattr(panels, "carrier", upper_carrier)
    assert original_inputs(tmp_path, study) is rows
    upper = registered if panel.startswith("upper-") else None
    assert original_carrier(tmp_path, study) == (adapter, (study, set(range(16)), upper))
    next(iter(rows.values()))[0]["scene"] = 1
    with pytest.raises(ValueError, match="incomplete"):
        original_carrier(tmp_path, study)


@pytest.mark.parametrize("variant", ["transfer", "taper"])
@pytest.mark.parametrize("panel", ["m2", "impact"])
@pytest.mark.parametrize("board,seed,roles", [
    (1, 226101, "controls"), (1, 226102, "controls"), (2, 226102, "controls"),
    (1, 226103, "controls"), (1, 226101, "reference"), (1, 226101, "comparison"),
    (1, 226101, "candidate"), (1, 226101, "learned"),
])
def test_braking_public_scope(tmp_path, monkeypatch, variant, panel, board, seed, roles):
    monkeypatch.setenv("GO2_BOARD", str(board))
    spec = make(tmp_path, board=board, seed=seed, roles=roles, cohort=f"{variant}-{panel}",
                batches={"trial0": panel + "-weak", "trial1": panel + "-new"})
    if board == 1 and seed in (226101, 226102) and roles == "controls":
        assert panels.request(tmp_path) == spec
    else:
        with pytest.raises(ValueError):
            panels.request(tmp_path)


@pytest.mark.parametrize("variant", ["transfer", "taper"])
@pytest.mark.parametrize("panel", ["m2", "impact"])
def test_braking_binds_only_unmodified_public_panel(tmp_path, monkeypatch, variant, panel):
    from workbench.research import support

    study = f"{variant}-{panel}"
    assert panels.PANEL_SETS[study] == panels.PANEL_SETS[panel]
    rows = {label: [{"scene": 8*i + j} for j in range(8)]
            for i, label in enumerate(panels.PANEL_SETS[panel])}
    adapter = object()
    original_inputs = panels.inputs

    def reference_inputs(base, name):
        assert base == tmp_path and name == panel
        return rows

    monkeypatch.setattr(support, "go2_gen2_deadline_" + variant, adapter, raising=False)
    monkeypatch.setattr(panels, "inputs", reference_inputs)
    assert original_inputs(tmp_path, study) is rows
    assert panels.carrier(tmp_path, study) == (adapter, (study, set(range(16))))
    rows[panel + "-new"][0]["scene"] = 0
    with pytest.raises(ValueError, match="incomplete"):
        panels.carrier(tmp_path, study)


def test_changed_scene_cannot_supply_own_identity(tmp_path):
    root = tmp_path/panels.QUAL_DIR
    root.mkdir()
    (root/"qualification.json").write_text('{"panels":{},"public":true}')
    with pytest.raises(ValueError,match="index"):
        panels.inputs(tmp_path,"m2")


def test_retention_requires_paired_scoring_models(tmp_path):
    from pathlib import Path
    import shutil

    directory = Path(__file__).resolve().parents[4]/"payload/data/models/assemblies/zed-mini"
    model = tmp_path/"robot.physics.urdf"
    arm = tmp_path/"arm.physics.urdf"
    shutil.copyfile(directory/model.name, model)
    with pytest.raises(ValueError, match="arm.physics.urdf"):
        panels.verify_retention_models(model)
    shutil.copyfile(directory/arm.name, arm)
    panels.verify_retention_models(model)
    arm.write_bytes(b"<robot/>")
    with pytest.raises(ValueError, match="arm.physics.urdf"):
        panels.verify_retention_models(model)


def test_replay_pins_preserves_legacy_literal_order(tmp_path):
    import json
    f = tmp_path/"worker.py"
    old = {"roles": {"off": {"seed": 1, "ablate": "off"}}, "panels": ["A"]}
    stored = json.loads(json.dumps(old, sort_keys=True))
    f.write_text(f"FROZEN = {old!r}\n")
    assert repr(panels._bound_order(f, stored)) == repr(old)
    for bad in ({"roles": {}, "panels": ["A"]}, {"roles": {"off": {"seed": True, "ablate": "off"}}, "panels": ["A"]}):
        with pytest.raises(ValueError):
            panels._bound_order(f, bad)
    f.write_text(f"FROZEN = {old!r} # extra\n")
    with pytest.raises(ValueError):
        panels._bound_order(f, stored)


def test_signed_panel_order_survives_json_sort(tmp_path):
    plans = tmp_path/"plans"
    plans.mkdir()
    pins = [panels.fit.store(plans/f"{name}.json", [name]) for name in ("weak", "new")]
    role = dict(inputs={"new":0, "weak":1}, pins=dict(panels=pins))
    assert panels._ordered_entries(tmp_path, role) == ["weak", "new"]
    (plans/"weak.json").write_text('["new"]')
    with pytest.raises(ValueError, match="inventory"):
        panels._ordered_entries(tmp_path, role)

@pytest.mark.parametrize("study", panels.PULSE_STUDIES)
@pytest.mark.parametrize("board,roles", [(2,"reference"), (1,"controls"), (1,"learned")])
def test_pulse_requires_v10_only_and_gpu1(tmp_path, monkeypatch, study, board, roles):
    monkeypatch.setenv("GO2_BOARD", str(board))
    batches = {f"run{i}":label for i,label in enumerate(panels.PANEL_SETS[study])}
    make(tmp_path, board=board, cohort=study, batches=batches, roles=roles)
    with pytest.raises(ValueError, match="public axis pulse only"):
        panels.request(tmp_path)
