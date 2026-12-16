from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from elesim_ui import file_dialog


def test_applescript_escape() -> None:
    assert file_dialog._applescript_escape('a"b\\c') == 'a\\"b\\\\c'


def test_resolve_initial_dir_from_file(tmp_path):
    path = tmp_path / "sample.json"
    path.touch()
    assert file_dialog._resolve_initial_dir(str(path)) == str(tmp_path.resolve())


def test_path_matches_extensions():
    assert file_dialog._path_matches_extensions("/tmp/a.json", (".json",))
    assert not file_dialog._path_matches_extensions("/tmp/a.txt", (".json",))


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("select", [True, False], ids=["selected", "cancelled"])
def test_json_browser_preserves_explicit_config_directory(monkeypatch, tmp_path, platform, select):
    if select:
        initial = tmp_path
    else:
        initial = Path(__file__).resolve().parents[5] / "payload/config/ui/perception"
    selected = str(initial / "example.json") if select else None
    tk, mac = Mock(return_value=selected), Mock(return_value=selected)
    monkeypatch.setattr(file_dialog, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(file_dialog, "_browse_open_file_tk", tk)
    monkeypatch.setattr(file_dialog, "_browse_open_file_macos", mac)
    assert file_dialog.browse_open_file_path(
        title="Pick", initial_dir=str(initial), extensions=(".json",)
    ) == selected
    used, unused = (mac, tk) if platform == "darwin" else (tk, mac)
    used.assert_called_once_with(title="Pick", initial_dir=str(initial), extensions=(".json",))
    unused.assert_not_called()
