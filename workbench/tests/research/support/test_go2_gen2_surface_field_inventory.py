"""Synthetic dispatch trees only. No Sim process or physical scene input."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.support import go2_gen2_surface_field_inventory as field
from workbench.research.support.go2_gen2_stage_two_dispatch import physical_inputs


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return field.fingerprint(path)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    worker = tmp_path/"synthetic-worker"
    ex = worker/field.PATHS["research"]
    ex.mkdir(parents=True)
    for group, name in field.PATHS.items():
        if group != "research":
            _write(worker/name, group)
    for name in (field.TRIAL, field.CARRY, "go2_gen2_run.py", "go2_gen2_surface_roles.py",
                 "go2_gen2_surface_rail.py", "go2_gen2_physics.py", "go2_gen2_pitch_support.py"):
        _write(ex/name, "public "+name)
    reference = field.worker_inputs(worker)
    prior = dict(gpu_uuid=next(iter(field.GPUS)), screen="public-reference")
    paths, parents, v15 = {}, {}, {}
    for tag in field.V9:
        paths[tag] = str(tmp_path/(tag+"-v15.npz"))
        v15[tag] = _write(Path(paths[tag]), tag+"15")
        if tag.startswith("dr"):
            old = tmp_path/(tag+"-v9.npz")
            paths["prev"+tag[2:]] = str(old)
            parents[tag] = _write(old, tag+"9")
    monkeypatch.setattr(field, "PARENTS", parents)
    cert = dict(version=15, parents=parents, weights=v15)
    _write(tmp_path/"v2-cert271"/field.RECORD, cert)
    _write(ex/field.RECORD, cert)
    weights = {k: field.fingerprint(Path(p)) for k, p in paths.items()}
    record = dict(stage=3, version=15, registration_sha256="a"*64,
                  weights_sha256=field._digest(weights),
                  panels={name: field._digest(name) for name in field._JOBS})
    ids = dict(registration_sha256=record["registration_sha256"],
               receipt_sha256=_write(ex/field.RECEIPT, record))
    # Use the checked-in Sim helper bytes to detect any stale source pins.
    for name in field.SOURCES:
        (ex/name).write_bytes((field.FIELD_RECEIPT.parent/name).read_bytes())
    for template in ("plain.py", "trial.py"):
        monkeypatch.setitem(field.FIELD, template, _write(ex/field.TRIAL, template))
    calls = []

    def actors(root, tag):
        calls.append(("actors", root, tag))
        return paths

    def specimen(root, tag):
        calls.append(("specimen", root, tag))
        return reference, prior

    monkeypatch.setattr(field, "actors", actors)
    monkeypatch.setattr(field, "specimen", specimen)
    return SimpleNamespace(root=tmp_path, worker=worker, ex=ex, ids=ids, record=record,
                           prior=prior, paths=paths, weights=weights, calls=calls)


def _device(layout, tag="level259s"):
    return field.device(layout.root, tag, layout.worker, **layout.ids)


def test_matches_dispatch_bundle_and_the_specimen_device(layout):
    for tag in ("level259s", "toe259f"):
        script = "trial.py" if tag.startswith("level") else "plain.py"
        _write(layout.ex/field.TRIAL, script)
        paths, device = _device(layout, tag)
        assert layout.calls[-2:] == [("actors", layout.root, tag), ("specimen", layout.root, tag)]
        assert paths == layout.paths and len(paths) == 6
        assert device == dict(layout.prior, controller=tag, weights=layout.weights,
                              screen_bundle=device["screen_bundle"], **layout.ids)
        assert device["gpu_uuid"] == layout.prior["gpu_uuid"]
        inputs = physical_inputs(layout.worker, paths, device)
        assert set(inputs) == set(field.PATHS) | set(paths)
        (layout.worker/"plans").mkdir(exist_ok=True)
        _write(layout.worker/"plans/public.json", "a different synthetic batch")
        assert _device(layout, tag) == (paths, device)


def test_gpu_and_controller_selection(layout):
    with pytest.raises(ValueError, match="identity"):
        _device(layout, "level259x")
    with pytest.raises(ValueError, match="isolated"):
        _device(layout, "reach259s")
    layout.prior["gpu_uuid"] = "GPU-unregistered"
    with pytest.raises(ValueError, match="device"):
        _device(layout)


@pytest.mark.parametrize("part", [key for key in field.PATHS if key != "research"])
def test_reject_physical_changes(layout, part):
    _write(layout.worker/field.PATHS[part], "modified")
    with pytest.raises(ValueError, match="physical"):
        _device(layout)


@pytest.mark.parametrize("filename", [
    *field.SOURCES, field.TRIAL, field.RECORD, field.RECEIPT, "go2_gen2_surface_roles.py",
    "go2_gen2_surface_free_roles.py", "unregistered.py",
])
def test_reject_extra_or_changed_worker_files(layout, filename):
    _write(layout.ex/filename, "replacement")
    with pytest.raises(ValueError, match="isolated"):
        _device(layout)


def test_reject_indirect_worker_sources(layout):
    moved = layout.ex.rename(layout.root/"other")
    layout.ex.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="indirect"):
        _device(layout)


def test_reject_registration_with_changed_binding_even_if_repinned(layout):
    for change in (dict(registration_sha256="b"*64), dict(stage=2), dict(version=9),
                   dict(weights_sha256="a"*64), dict(panels={}),
                   dict(panels=dict.fromkeys(layout.record["panels"], "1"*64))):
        layout.ids["receipt_sha256"] = _write(layout.ex/field.RECEIPT, dict(layout.record, **change))
        with pytest.raises(ValueError, match="field registration|panel receipt"):
            _device(layout)


@pytest.mark.parametrize("branch", ["prev226101", "dr226102", "nom226101"])
def test_reject_changed_weight_bytes_before_and_after_authorization(layout, branch):
    paths, device = _device(layout)
    _write(Path(paths[branch]), "wrong actor")
    with pytest.raises(ValueError, match="checkpoint"):
        _device(layout)
    with pytest.raises(ValueError, match="physical configuration"):
        physical_inputs(layout.worker, paths, device)


def test_reject_missing_parent_actor(layout):
    del layout.paths["prev226101"]
    with pytest.raises(ValueError, match="actor set"):
        _device(layout)
