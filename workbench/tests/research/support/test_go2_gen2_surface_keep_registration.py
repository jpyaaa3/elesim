"""Synthetic retention studies only. No simulation or recorded trajectory is read."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_keep_roles as worker
from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.support import go2_gen2_surface_keep_registration as reg


def _case(i, *, mode=None, xml="<robot/>", moving=False, x=0., settle=180, mass=.2):
    row = dict(name=f"synthetic-{i}", n=100+i, path="D2", key="WE", arm_diagnostics=True,
               gen2_terminal="angular135", tail=300 if moving or mode else 220)
    if settle != 180:
        row["settle"] = settle
    q = [x, 0., 0., 0.]
    if moving:
        sweep = np.asarray([q, [x-.03, 0., 0., 0.], q], dtype="<f8")
        probe = dict(half_ticks=1, q=sweep.tolist(), target_sha256=sha256(sweep.tobytes()).hexdigest(),
                     pulse_tick=None, body_floor_min_mm=[30.], sim_samples=dict(accepted=True),
                     legacy_segment=dict(accepted=True), pilot_tickwise=dict(accepted=True))
        row.update(gen2_probe=probe, gen2_first=True, release_arm_servo=True, domain="gen2-arm",
                   dynamic=True, gen2_dynamic_support="carriage", stratum="load_arm" if mode else "axis")
    else:
        row.update(gen2_ideal=True, gen2_walk_support="gravity")
        if mode:
            row["stratum"] = "load"
    if not mode:
        return row
    n = settle + row["n"] + 301
    path = np.tile(np.asarray(q, dtype="<f8"), (n, 1))
    cert = dict(model_sha256="a"*64, path_samples=n, continuous_3d_pass=True,
                preparation_pass=True, clearance_margin_mm=[1.]*n, contact_errors_mm=[[0., 0.]]*n)
    if moving:
        path[settle+1:settle+4] = sweep
        cert["rail"] = dict(half_ticks=1, sweep_sha256=probe["target_sha256"], settle=settle,
                            release=row["n"], span_mm=30., speed_fraction=.3)
    cert["path_sha256"] = sha256(path.tobytes()).hexdigest()
    expected = dict(source_sha256="a"*64, mode=mode, payload=dict(mass_kg=mass))
    if mode == "H":
        expected.update(approval_sha256=reg._digest(cert), path_sha256=cert["path_sha256"])
    row["gen2_carry"] = dict(robot_xml=xml, static_pose=q, expected=expected, certificate=cert)
    return row


def _recipe(cases):
    by_name = {c["name"]: dict(scene=reg.scene_id(c), previous_success=["226101"] if i == 0
                              else ["226101", "226102"]) for i, c in enumerate(cases)}
    return dict(cases=cases, by_name=by_name)


def test_canonical_grouping_preserves_every_original_including_single_seed_and_old_scene():
    cases = [_case(i) for i in range(18)]
    cases[0]["scene"] = "earlier-stage-identity"
    cases.insert(1, _case(30, moving=True))
    cases.insert(2, _case(31, settle=190))
    cases.insert(3, _case(32, moving=True))
    cases.insert(4, dict(_case(33), pose="other"))
    recipe = _recipe(cases)
    original = deepcopy(recipe)
    panels = reg.group(recipe)
    assert recipe == original and reg.group(recipe) == panels
    assert list(panels) == [f"keep3-{i:03d}" for i in range(6)]
    assert [len(p) for p in panels.values()] == [8, 8, 2, 2, 1, 1]
    assert [c["name"] for p in list(panels.values())[:3] for c in p] == [
        f"synthetic-{i}" for i in range(18)]
    assert panels["keep3-003"] == [cases[1], cases[3]]
    assert sorted(id(c) for p in panels.values() for c in p) == sorted(map(id, cases))


def test_only_matching_assemblies_share_a_batch_and_h_approvals_are_per_stroke():
    cases = [_case(0, mode="H", moving=True), _case(1, mode="H"), _case(2, mode="G"),
             _case(3, mode="H", xml="<robot name='other'/>"), _case(4, mode="H", x=.03),
             _case(5, mode="H", settle=190), _case(6, mode="H", moving=True),
             _case(7, mode="H", mass=.25), _case(8, mode="H"), _case(9)]
    panels = list(reg.group(_recipe(cases)).values())
    assert panels == [[cases[0], cases[6]], [cases[1], cases[8]],
                      *[[cases[i]] for i in (2, 3, 4, 5, 7, 9)]]
    for panel in panels[:-1]:
        assert reg.common_plant(panel) is panel[0]["gen2_carry"]
    cases[6]["gen2_carry"]["expected"] = cases[0]["gen2_carry"]["expected"]
    with pytest.raises(ValueError, match="unbound H mass"):
        reg.group(_recipe(cases))


@pytest.mark.parametrize("problem", ["empty", "duplicate", "omitted", "privileged"])
def test_invalid_selection_is_not_rendered_as_a_panel(problem):
    recipe = _recipe([_case(1), _case(2)])
    if problem == "empty":
        recipe = _recipe([])
    elif problem == "duplicate":
        recipe["cases"].append(recipe["cases"][0])
    elif problem == "omitted":
        recipe["cases"].pop()
    else:
        recipe["cases"][0]["robust"] = {}
    with pytest.raises(ValueError):
        reg.group(recipe)


def _receipt(folder, *entries, name="review.ok"):
    path = folder/name
    path.write_text("".join(f"{reg.fingerprint(folder/file)}  {file}\n" for file in entries))
    return reg.fingerprint(path)


@pytest.fixture
def study(tmp_path, monkeypatch):
    source = tmp_path/"go2-gen2-v2"
    keep, seal = source/"v2-keep278", source/"v2-seal254"
    for folder in (keep, seal):
        folder.mkdir(parents=True)
        (folder/"run.rc").write_text("0")
    (keep/"setup").write_text("synthetic")
    monkeypatch.setattr(reg, "KEEP", _receipt(keep, "setup", name="preflight.ok"))
    (seal/"completed").mkdir()
    promo = reg._write(seal/"completed/promotion.json", dict(promote=True))
    _receipt(seal, "completed/promotion.json")
    weights, paths = {}, {}
    for i, tag in enumerate(sorted(reg.ACTORS)):
        previous = tag.startswith("prev")
        filename = "dr"+tag[4:]+"-v9.npz" if previous else tag+"-v15.npz"
        paths[tag] = tmp_path/filename
        weights[tag] = actor.save(paths[tag], np.full(actor.SHAPE, float(i)), np.zeros(actor.SHAPE),
                                  9 if previous else 15)
    recipe = dict(_recipe([_case(0), _case(1, mode="H"), _case(2)]),
                  stage=3, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
                  promote=False, replay_required=True, approval_sha256=reg.APPROVAL,
                  registration_sha256=reg.FIELD_REGISTRATION, promotion_sha256=promo,
                  parents={k: v for k, v in weights.items() if k.startswith("prev")})
    reg._write(keep/"recipe.json", recipe)
    pin = _receipt(keep, "recipe.json", "../v2-seal254/review.ok")

    def rebuild(root, approval, promotion):
        assert (root, approval, promotion) == (source, reg.APPROVAL, promo)
        return deepcopy(recipe)

    def actors(root, candidate):
        assert (root, candidate) == (source, "toe259f")
        return paths

    monkeypatch.setattr(reg, "plan", rebuild)
    monkeypatch.setattr(reg, "actors", actors)
    return dict(source=source, keep_pin=pin, weights=weights), recipe, paths


def test_frozen_plan_and_worker_verify_all_nine_roles(tmp_path, study, monkeypatch):
    config, recipe, paths = study
    out = tmp_path/"registration"
    pin, proof = reg.build(out, **config)
    manifest = reg.read(reg.checked_path(out, "registration.json", pin))
    receipt = reg.read(reg.checked_path(out, "go2_gen2_surface_keep.json", proof))
    assert receipt == dict(stage=3, version=15, registration_sha256=pin,
                           weights_sha256=reg._digest(config["weights"]), panels=manifest["panels"])
    assert manifest["controller"] == "toe259f" and manifest["keep_sha256"] == config["keep_pin"]
    assert manifest["promote"] is manifest["final_accepted"] is False
    assert manifest["recipe_sha256"] == reg.fingerprint(config["source"]/"v2-keep278/recipe.json")
    assert manifest["weights"] == config["weights"]
    monkeypatch.setattr(worker, "KEEP_RECEIPT", out/reg.RECEIPT)
    parents = {"dr"+k[4:]: v for k, v in recipe["parents"].items()}
    monkeypatch.setattr(public, "V9", {**public.V9, **parents})
    monkeypatch.setattr(public, "V15_RECEIPT", tmp_path/"v15.json")
    reg._write(public.V15_RECEIPT, dict(version=15, parents=parents,
               weights={k: v for k, v in config["weights"].items() if k in public.V9}))
    for trial, cases in reg.group(recipe).items():
        stored = reg.read(reg.checked_path(out, trial+"/plans/public.json", manifest["plans"][trial]))
        assert stored == cases
        assert receipt["panels"][trial] == reg._digest([reg._digest(c) for c in stored])
        expanded = worker.expand(stored, paths, trial=trial)
        assert len(expanded) == 9*len(cases)
        worker.check_panel(expanded)
        assert stored == cases
        stored[0]["n"] += 1
        with pytest.raises(ValueError, match="unregistered retention panel"):
            worker.expand(stored, paths, trial=trial)
    with pytest.raises(FileExistsError):
        reg.build(out, **config)
    assert reg.fingerprint(out/reg.RECEIPT) == proof


@pytest.mark.parametrize("problem", ["unbound", "preflight", "unfinished", "seal", "promote",
                                     "missing-proof", "missing-promotion", "recipe", "role",
                                     "parents", "actor", "symlink"])
def test_no_registration_on_unverified_inputs(tmp_path, study, problem):
    config, recipe, paths = study
    source = config["source"]
    keep, seal = source/"v2-keep278", source/"v2-seal254"
    if problem == "unbound":
        config["keep_pin"] = None
    elif problem == "preflight":
        (keep/"setup").write_text("other")
    elif problem == "unfinished":
        (keep/"run.rc").write_text("1")
    elif problem == "seal":
        (seal/"completed/promotion.json").write_text("{}")
    elif problem == "promote":
        (seal/"run.rc").write_text("1")
    elif problem == "missing-proof":
        config["keep_pin"] = _receipt(keep, "recipe.json")
    elif problem == "missing-promotion":
        _receipt(seal, "run.rc")
        config["keep_pin"] = _receipt(keep, "recipe.json", "../v2-seal254/review.ok")
    elif problem == "recipe":
        changed = deepcopy(recipe)
        changed["by_name"]["synthetic-0"]["previous_success"].append("226102")
        (keep/"recipe.json").write_text(json.dumps(changed))
        config["keep_pin"] = _receipt(keep, "recipe.json", "../v2-seal254/review.ok")
    elif problem == "role":
        config["weights"].pop("nom226101")
    elif problem == "parents":
        paths["prev226101"].write_bytes(b"other")
        config["weights"]["prev226101"] = reg.fingerprint(paths["prev226101"])
    elif problem == "actor":
        paths["dr226101"].write_bytes(b"other")
    else:
        (keep/"recipe.json").rename(keep/"file.json")
        (keep/"recipe.json").symlink_to(keep/"file.json")
    with pytest.raises(ValueError):
        reg.build(tmp_path/"registration", **config)
    assert not (tmp_path/"registration").exists()


@pytest.mark.parametrize("tag,attr", [("toe370", "BUFFER_KEEP"), ("toe413", "JOINT_KEEP")])
def test_replacement_requires_matching_admission_and_rebuilt_recipe(study, tmp_path, monkeypatch, tag, attr):
    profile = reg.replay_for(tag)
    config, recipe, paths = study
    source = config["source"]
    keep, seal = source/profile.keep, source/profile.seal
    (source/"v2-keep278").rename(keep)
    (source/"v2-seal254").rename(seal)
    monkeypatch.setattr(reg, attr, reg.KEEP)
    field = source.with_name("go2-gen2-v2-"+profile.prior)
    (field/"select").mkdir(parents=True)
    path = field/"select/approval.json"
    approval = reg._write(path, {"screen": profile.screen})
    selected = source/profile.admission/"selected.ok"
    selected.parent.mkdir()
    recipe.update(approval_sha256=approval, registration_sha256="9"*64)
    (keep/"recipe.json").write_text(json.dumps(recipe))

    def rebuild(root, pin, promotion, *, study):
        assert (root, pin, promotion, study) == (source, approval, recipe["promotion_sha256"], profile.prior)
        return deepcopy(recipe)

    monkeypatch.setattr(reg, "plan", rebuild)
    monkeypatch.setattr(reg, "actors", lambda root, tag: paths if tag == profile.tag else {})
    out = tmp_path/"registration"
    for signed in (reg.APPROVAL, approval):
        selected.write_text(f"{signed}  {path}\n")
        config["keep_pin"] = _receipt(keep, "recipe.json", f"../{profile.seal}/review.ok",
                                      f"../{profile.admission}/selected.ok")
        if signed != approval:
            with pytest.raises(ValueError, match="different buffer admission"):
                reg.build(out, **config, tag=tag)
            assert not out.exists()
    pin, _ = reg.build(out, **config, tag=tag)
    manifest = reg.read(reg.checked_path(out, "registration.json", pin))
    assert manifest["approval_sha256"] == approval and manifest["controller"] == tag
