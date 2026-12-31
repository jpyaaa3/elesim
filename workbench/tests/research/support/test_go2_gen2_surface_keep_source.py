"""Static checks of pinned Sim sources and synthetic admission branches only."""
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from workbench.research.support import go2_gen2_surface_keep_source as source


_EXP = Path(__file__).resolve().parents[3]/"research/experiments"
_TRIAL = b"""def before_boot(plan):
    from go2_gen2_surface_field_roles import check_panel
    check_panel(plan)
    events.append("model")

def before_servo(case):
    from go2_gen2_surface_field_roles import check_role
    check_role(case, case.get('gen2_screen'))
    events.append("servo")
"""
_CARRY = b'''def validate_role(case, label):
    if case.get("gen2_surface_field"):
        events.append("field")
        return
    events.append("legacy")

def common_plant(trials):
    """Synthetic assembly gate."""
    trials = tuple(trials)
    if any("gen2_grip_sweep" in row for row in trials):
        raise ValueError("legacy sweep guard")
    for row in trials:
        validate_role(row, row.get("gen2_screen"))
        events.append("geometry")
    events.append("assembly")
'''


def _pin(data):
    return sha256(data).hexdigest()


@pytest.fixture
def kit(tmp_path, monkeypatch):
    folder = tmp_path/"experiments"
    folder.mkdir()
    for name in (source.KEEP_ROLES, source.CARRY):
        (folder/name).write_bytes((_EXP/name).read_bytes())
    free = tmp_path/"template"
    free.mkdir()

    def template(path, tag):
        assert path == free and tag == "toe259f"
        return _TRIAL

    monkeypatch.setattr(source, "worker", template)
    monkeypatch.setitem(source.FIELD, "plain.py", _pin(_TRIAL))
    return folder, free


def test_three_outputs_preserve_every_original_controller_instruction(kit, monkeypatch):
    folder, free = kit
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    reads = []
    original = Path.read_bytes

    def observe(path):
        reads.append(path)
        return original(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", observe)
        roots = source.sources(folder, free)
    assert reads.count(folder/source.KEEP_ROLES) == reads.count(folder/source.CARRY) == 1
    assert set(roots) == {source.CARRY, source.KEEP_ROLES, "go2_compound_trial.py"}
    assert roots[source.KEEP_ROLES] == before[source.KEEP_ROLES]
    assert _pin(roots[source.KEEP_ROLES]) == source.ROLES_SHA
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert not list(free.iterdir())
    trial = roots["go2_compound_trial.py"]
    assert trial.count(b"go2_gen2_surface_keep_roles") == 2
    assert trial.replace(b"go2_gen2_surface_keep_roles", b"go2_gen2_surface_field_roles") == _TRIAL

    # Parse the genuine carry module as data. Its geometry, masses, public
    # validation and historical checkpoint paths must stay byte-identical.
    carry = roots[source.CARRY]
    assert carry.count(source._PANEL) == carry.count(source._ROLE) == 1
    assert carry.replace(source._PANEL, b"").replace(source._ROLE, b"") == before[source.CARRY]
    functions = {n.name: n for n in ast.parse(carry).body if isinstance(n, ast.FunctionDef)}
    role = functions["validate_role"].body
    plant = functions["common_plant"].body
    assert isinstance(role[0], ast.If) and isinstance(plant[2], ast.If)
    assert "gen2_keep_roles" in ast.unparse(role[0].test)
    assert "gen2_keep_roles" in ast.unparse(plant[2].test)
    assert "_field(case)" in ast.unparse(role[1].test)
    assert "gen2_grip_sweep" in ast.unparse(plant[3].test)
    assert ast.unparse(plant[1]) == "trials = tuple(trials)"
    assert "validate_role(case, label)" in ast.unparse(functions["validate"])
    assembly = ast.unparse(functions["assembly"])
    assert assembly.index("common_plant(trials)") < assembly.index("check_xml(")


@pytest.mark.parametrize("part", ["folder", "roles", "assembly", "missing", "wrong_roles", "wrong_assembly"])
def test_reject_indirect_or_changed_sources(kit, tmp_path, part):
    folder, free = kit
    if part == "folder":
        folder.symlink_to(folder.rename(tmp_path/"moved"), target_is_directory=True)
    else:
        file = folder/(source.CARRY if part.endswith("assembly") else source.KEEP_ROLES)
        if part == "missing":
            file.unlink()
        elif part.startswith("wrong"):
            file.write_bytes(file.read_bytes()+b"\n")
        else:
            file.symlink_to(file.rename(tmp_path/"moved"))
    with pytest.raises(ValueError):
        source.sources(folder, free)


def test_reject_wrong_template_guard_structure_or_second_patch(kit, monkeypatch):
    output = source.sources(*kit)
    for candidate in (_TRIAL.decode(), b"unverified", output["go2_compound_trial.py"]):
        with pytest.raises(ValueError, match="field trial"):
            source.trial(candidate)
    with pytest.raises(ValueError, match="field assembly"):
        source.carry(output[source.CARRY])
    bad = _TRIAL.replace(b"import check_panel", b"import foreign")
    monkeypatch.setitem(source.FIELD, "plain.py", _pin(bad))
    with pytest.raises(ValueError, match="trial admission"):
        source.trial(bad)
    bad = _CARRY.replace(b"    if case.get", b"    return\n    if case.get")
    monkeypatch.setitem(source.SOURCES, source.CARRY, _pin(bad))
    with pytest.raises(ValueError, match="carry admission"):
        source.carry(bad)


@pytest.mark.parametrize("package", ["", "workbench.research.experiments"])
def test_synthetic_precedence_and_both_worker_import_paths(monkeypatch, package):
    events = []
    row = {"gen2_keep_roles": {}, "gen2_screen": "dr226101"}

    def check_panel(rows):
        assert isinstance(rows, tuple)
        events.append("panel")
        if any("gen2_keep_roles" not in c for c in rows):
            raise ValueError("mixed retention")

    def check_role(case, label):
        assert label == case["gen2_screen"]
        events.append("role")
        if case.get("reject"):
            raise ValueError("changed checkpoint")

    module = (package+"." if package else "")+"go2_gen2_surface_keep_roles"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(check_panel=check_panel, check_role=check_role))
    monkeypatch.setitem(source.SOURCES, source.CARRY, _pin(_CARRY))
    scope = dict(events=events, __package__=package)
    exec(source.carry(_CARRY), scope)
    scope["common_plant"](iter([row]))
    assert events == ["panel", "role", "geometry", "assembly"]
    events.clear()
    with pytest.raises(ValueError, match="mixed retention"):
        scope["common_plant"]([{}, row])
    assert events == ["panel"]
    events.clear()
    with pytest.raises(ValueError, match="changed checkpoint"):
        scope["common_plant"]([dict(row, reject=True)])
    assert events == ["panel", "role"]
    events.clear()
    scope["common_plant"]([{}, {"gen2_surface_field": True}])
    assert events == ["legacy", "geometry", "field", "geometry", "assembly"]
    with pytest.raises(ValueError, match="legacy sweep guard"):
        scope["common_plant"]([{"gen2_grip_sweep": True}])


def test_synthetic_trial_rejection_precedes_model_and_servo(kit, monkeypatch):
    events = []

    def reject(*args):
        events.append(args)
        raise ValueError("unsigned retention")

    monkeypatch.setitem(sys.modules, "go2_gen2_surface_keep_roles",
                        SimpleNamespace(check_panel=reject, check_role=reject))
    scope = dict(events=events)
    exec(source.trial(_TRIAL), scope)
    row = dict(gen2_screen="prev226102", boot=True)
    with pytest.raises(ValueError, match="unsigned retention"):
        scope["before_boot"]([row])
    with pytest.raises(ValueError, match="unsigned retention"):
        scope["before_servo"](row)
    assert events == [([row],), (row, "prev226102")]


@pytest.mark.parametrize("selected", ["toe370", "toe413"])
def test_replacement_selects_only_the_new_plain_worker(kit, monkeypatch, selected):
    def template(path, tag):
        assert path == kit[1] and tag == selected
        return _TRIAL

    monkeypatch.setattr(source, "worker", template)
    assert "go2_compound_trial.py" in source.sources(*kit, tag=selected)
    with pytest.raises(ValueError, match="unknown retention controller"):
        source.sources(*kit, tag="level259f")
