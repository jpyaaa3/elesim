"""Check the existing and fresh public brake scenes without a rollout."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.support import go2_gen2_brake_panel as panel


def test_frozen_directions_and_balanced_physical_clocks():
    assert tuple(panel._CASES) == panel.COMMANDS
    old, ticks, spans, halves = zip(*panel._CASES.values())
    assert old == (0, 1, 1, 0, 1, 0, 0, 1)
    assert sum(t % 2 for t in ticks) == 4
    assert len({t//2 % 24 for t in ticks}) == 8
    assert len(set(spans)) == 8
    assert all(421 <= n <= 500 and 15 <= span <= 65 and 2*half <= n
               for n, span, half in zip(ticks, spans, halves, strict=True))


@pytest.fixture(scope="module")
def pair():
    original = next(rows[0] for mode, rows in panel.rail_panels(51, 188, release=423)
                    if mode == "cylinder")
    original.update(name="A-load_arm-WQ-0", split="A", stratum="load_arm")
    original["scene"] = panel.scene_id(original)
    return original, panel._fresh(0, "WQ")


def test_single_physical_assembly_and_distinct_inputs(pair):
    old, new = pair
    seen, sweeps = {old["scene"]}, {old["gen2_probe"]["target_sha256"]}
    panel._compare(old, new, seen, sweeps)
    assert len(seen) == len(sweeps) == 2
    assert not set(new).intersection({"train_block", "robust", "ablate", "gen2_screen"})
    assert new["split"] == "open" and new["key"] == "WQ"
    plant = panel.common_plant(pair)["expected"]
    assert plant["mode"] == "H" and plant["payload"]["mass_kg"] == .5


@pytest.mark.parametrize("reuse", ["scene", "sweep", "command", "label"])
def test_reject_disguised_overlap_or_changed_command(pair, reuse):
    old, new = deepcopy(pair)
    seen, sweeps = set(), set()
    if reuse == "scene":
        seen.add(new["scene"])
        new["name"] = "renamed"
    elif reuse == "sweep":
        sweeps.add(new["gen2_probe"]["target_sha256"])
    elif reuse == "command":
        new["event_stop"]["power"] += .1
    else:
        old["name"] = "A-load_arm-WQ-1"
    with pytest.raises(ValueError):
        panel._compare(old, new, seen, sweeps)


def test_panel_pin_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "build", lambda root: [{"k": 1, "a": 2}])
    pin = panel.write(tmp_path)
    path = tmp_path/"v2-panel782/public.json"
    assert pin == sha256(json.dumps([{"a": 2, "k": 1}]).encode()).hexdigest()
    assert panel._read(path, pin) == [{"a": 2, "k": 1}]
    with pytest.raises(FileExistsError):
        panel.write(tmp_path)
    with pytest.raises(ValueError):
        panel._read(path, "0"*64)
