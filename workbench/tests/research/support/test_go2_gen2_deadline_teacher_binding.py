"""Read only training and public archives. Never import staged worker code."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def binding(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_teacher_binding
    return go2_gen2_deadline_teacher_binding


@pytest.fixture(scope="module")
def base():
    folder = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (folder/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("archived public training sources unavailable")
    return folder


@pytest.mark.parametrize("change", ["module", "add", "drop", "literal", "reader", "duplicate"])
def test_only_one_frozen_literal_can_change(binding, change):
    phase, pins = binding.PHASE, {"rows":["new"]}
    normalized = b"FROZEN = None\n"
    old = {f"worker{i}.py": str(i) for i in range(36)}
    old[phase] = sha256(normalized).hexdigest()
    parent = dict(code=binding.digest(old), modules=old)
    raw = f"FROZEN = {pins!r}\n".encode()
    modules = old | {phase: sha256(raw).hexdigest()}
    binding._code(modules, raw, pins, parent)
    if change == "module":
        modules["worker0.py"] = "changed"
    elif change == "add":
        modules["extra.py"] = "extra"
    elif change == "drop":
        del modules["worker1.py"]
    elif change == "literal":
        pins["rows"] = []
    elif change == "reader":
        raw += b"# unrelated change\n"
    else:
        raw += raw
    modules[phase] = sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="changed"):
        binding._code(modules, raw, pins, parent)


def test_frozen_reader_checks_the_four_panels_from_actual_v10(binding, base, tmp_path, monkeypatch):
    b = binding
    stages, info = b.prepare(base)
    assert set(stages) == {226101, 226102}
    assert info["input_only"] and info["training_only"] and info["inputs"] == b.inputs.PLAN
    assert not any(info[k] for k in ("execute", "train", "promote", "sealed", "full_separation_proven"))
    assert info["sha256"] == b.BINDING == b.digest({k:v for k,v in info.items() if k != "sha256"})
    prior = b.read(base/"v2-frozen1206/inputs.json", b.inputs.PARENT)
    # Materialize the already-verified bytes once. Empty or non-empty prior
    # destinations alike must be preserved, even when hashes would match.
    monkeypatch.setattr(b, "prepare", lambda _: (stages, info))
    dest = tmp_path/"new"
    assert b.stage(base, dest) == info
    with pytest.raises(FileExistsError):
        b.stage(base, dest)
    frozen = b.inputs.frozen
    original_bind = frozen.bind

    def local_bind(path, pin, seed, *, legacy):
        # Map only the signed mount to the local copy of that exact checkpoint.
        tag = f"dr{seed}"
        suffix = Path(f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz")
        assert Path(path) == b.MOUNT/suffix and not legacy and pin == b.V10[seed]
        return original_bind(base/suffix, pin, seed, legacy=False) | {"path": path}

    monkeypatch.setattr(frozen, "bind", local_bind)
    seen_panels, seen_rows, seen_scenes = set(), set(), set()
    for seed, job in ((226101, "120610"), (226102, "120620")):
        tag = f"dr{seed}"
        root, worker = dest/tag, info["workers"][tag]
        assert {x.name for x in root.iterdir()} == {"plans", "role.json", "worker"}
        assert worker["parent_role"] == prior["jobs"][job]["role"]
        role = b.read(root/"role.json", worker["role_sha256"])
        assert role == stages[seed]["role"] and len(role["modules"]) == 37
        assert b.judge._check_code(root,role) == prior["jobs"][job]["code"] == worker["code"]
        expected = prior["jobs"][job]["modules"]
        assert {k for k,v in role["modules"].items() if expected[k] != v} == {b.PHASE}
        pins = b.panels._bound_order(root/"worker"/b.PHASE, role["pins"])
        phase = b.contents(root/"worker"/b.PHASE, worker["phase_sha256"])
        assert phase.replace(f"FROZEN = {pins!r}".encode(), b"FROZEN = None") == Path(frozen.__file__).read_bytes()
        monkeypatch.setattr(frozen, "FROZEN", pins)
        assert list(worker["panels"]) == ["teacher-G","teacher-H"]
        for key, item in worker["panels"].items():
            batch = b.read(root/"plans"/(key+".json"), item["panel_sha256"])
            assert batch == stages[seed]["panels"][key] and len(batch) == 4
            assert item["rows"] == [b.digest(r) for r in batch]
            assert item["scenes"] == [r["scene"] for r in batch]
            assert {r["gen2_carry"]["expected"]["mode"] for r in batch} == {key[-1]}
            assert all(r["deadline_trial"]["training_only"] and r["n"] == 560 for r in batch)
            frozen.check_panel(batch)
            assert frozen.common_plant(batch)["expected"]["mode"] == key[-1]
            with pytest.raises(ValueError, match="unregistered"):
                frozen.check_panel(batch[::-1])
            changed = deepcopy(batch)
            changed[0]["n"] -= 1
            with pytest.raises(ValueError, match="unregistered"):
                frozen.check_panel(changed)
            other = stages[226101 if seed == 226102 else 226102]["panels"][key]
            with pytest.raises(ValueError, match="unregistered"):
                frozen.check_panel(other)
            seen_panels.add(item["panel_sha256"])
            seen_rows.update(item["rows"])
            seen_scenes.update(item["scenes"])
    assert (len(seen_panels), len(seen_rows), len(seen_scenes)) == (4,16,8)
    assert "robot_xml" not in json.dumps(info)


def test_different_worker_mount_cannot_reproduce_the_1206_role(binding, base, tmp_path, monkeypatch):
    b = binding
    monkeypatch.setattr(b, "MOUNT", tmp_path)
    prior = b.read(base/"v2-frozen1206/inputs.json", b.inputs.PARENT)
    with pytest.raises(ValueError, match="changed input"):
        b._sources(base, 226101, prior["jobs"]["120610"])
