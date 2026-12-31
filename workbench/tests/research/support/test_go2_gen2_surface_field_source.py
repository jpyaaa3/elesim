"""Check worker construction as source bytes, without running any staged kit."""
from hashlib import sha256
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_surface_field_source as source


_ROLE = b"""    from go2_gen2_surface_free_roles import check_role
    check_role(case, case.get('gen2_screen'))
"""
_PANEL = b"""    from go2_gen2_surface_free_roles import check_panel
    check_panel(plan)
"""
_ZERO = b"            bias = np.zeros(12)\n"
_PITCH = b"            bias = pitch_target(sensed,last)\n"


def _pin(raw):
    return sha256(raw).hexdigest()


@pytest.fixture
def templates(tmp_path, monkeypatch):
    folder = tmp_path/"free"
    folder.mkdir()
    for name, bias in (("plain.py", _ZERO), ("trial.py", _PITCH)):
        raw = (b"def run(case):\n" + _ROLE + b"    if case:\n        if case['boot']:\n"
               + bias + b"def main(plan):\n" + _PANEL)
        (folder/name).write_bytes(raw)
        field = raw.replace(b"go2_gen2_surface_free_roles", b"go2_gen2_surface_field_roles")
        monkeypatch.setitem(source._SOURCE, name, _pin(raw))
        monkeypatch.setitem(source.FIELD, name, _pin(field))
    return folder


def test_only_validation_imports_change(templates):
    before = {p.name: p.read_bytes() for p in templates.iterdir()}
    scripts = source.scripts(templates)
    assert set(scripts) == {"trial.py", "plain.py"}
    for name, raw in scripts.items():
        changes = [(a, b) for a, b in zip(before[name].splitlines(), raw.splitlines(), strict=True)
                   if a != b]
        assert changes == [(b"    from go2_gen2_surface_free_roles import "+check,
                            b"    from go2_gen2_surface_field_roles import "+check)
                           for check in (b"check_role", b"check_panel")]
    for suffix in "fs":
        assert source.worker(templates, "level259"+suffix) == scripts["trial.py"]
        for kind in ("reach", "toe"):
            assert source.worker(templates, kind+"259"+suffix) == scripts["plain.py"]
    for invalid in (None, "../level259f", "level", "level259", "level259x", "toe259s-extra"):
        with pytest.raises(ValueError):
            source.worker(templates, invalid)
    assert before == {p.name: p.read_bytes() for p in templates.iterdir()}


def test_pair_is_authenticated_even_when_plain_is_selected(templates, monkeypatch):
    path = templates/"trial.py"
    raw = path.read_bytes()
    path.write_bytes(raw.replace(_PITCH, _ZERO))
    with pytest.raises(ValueError, match="changed free274"):
        source.worker(templates, "toe259f")
    path.write_bytes(raw)
    monkeypatch.setitem(source.FIELD, "trial.py", "f"*64)
    with pytest.raises(ValueError, match="changed field"):
        source.worker(templates, "toe259f")


def test_reject_missing_or_linked_template(templates, tmp_path):
    alias = tmp_path/"linked"
    alias.symlink_to(templates, target_is_directory=True)
    with pytest.raises(ValueError):
        source.scripts(alias)
    path = templates/"plain.py"
    moved = path.rename(tmp_path/path.name)
    with pytest.raises(ValueError):
        source.scripts(templates)
    path.symlink_to(moved)
    with pytest.raises(ValueError):
        source.scripts(templates)


@pytest.mark.parametrize("guard", [_PANEL, _ROLE])
@pytest.mark.parametrize("copies", [0, 2])
def test_both_calls_are_required_exactly_once(templates, monkeypatch, guard, copies):
    path = templates/"trial.py"
    raw = path.read_bytes().replace(guard, guard*copies)
    path.write_bytes(raw)
    monkeypatch.setitem(source._SOURCE, path.name, _pin(raw))
    with pytest.raises(ValueError, match="validation call"):
        source.scripts(templates)


def test_public_templates_match_the_same_control_paths_when_available():
    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1"
    free, public = root/"v2-free274", root/"v2-public272"
    if not free.is_dir() or not public.is_dir():
        pytest.skip("local public source snapshots not installed")
    scripts = source.scripts(free)
    public_pins = {
        "plain.py": "dcde346f6db5125f51b45181f9fccbefa7473b98f5b6156e871d7faae22d0c96",
        "trial.py": "cf4a2284b717436e5f7ec7e90e46f441b51917554ca75afc71ddda1030c51747",
    }
    for name, raw in scripts.items():
        old = (public/name).read_bytes()
        assert _pin(old) == public_pins[name]
        start = old.index(b"    if (not case.get('gen2_probe') or not case.get('analysis_only')")
        end = old.index(b"    floor_return = FloorGap()", start)
        assert len(old[start:end].splitlines()) == 5
        restored = raw.replace(b"go2_gen2_surface_field_roles", b"go2_gen2_surface_free_roles")
        assert restored == (free/name).read_bytes()
        assert restored.replace(_ROLE, old[start:end]).replace(_PANEL, b"") == old
        assert raw.index(b"    check_panel(plan)") < raw.index(b"        prepare_model(ab,plan[0]")
    assert scripts["plain.py"].replace(_ZERO, _PITCH, 1) == scripts["trial.py"]
