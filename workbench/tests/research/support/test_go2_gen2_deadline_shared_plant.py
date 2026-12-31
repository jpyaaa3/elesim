"""Public plant grouping, independent of generated artifacts or Sim."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.support import go2_gen2_deadline_shared_plant as plant


def pin(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


@pytest.fixture
def panels(monkeypatch):
    def group(kind, side):
        rows = []
        for index in range(8):
            name = f"{kind}-{side}-{index}"
            cfg = dict(robot_xml=side, static_pose=[1., 2.], certificate={"rail": {}} if side == "weak" else {},
                       expected=dict(model_sha256=side, inertia=[1., 2.], approval_sha256=name, path_sha256=name))
            row = dict(name=name, scene="scene-"+name, split="screen", gen2_carry=cfg,
                       deadline_trial=dict(group=kind, side=side))
            if kind == "impact":
                row["gen2_impacts"] = {"events": [index]}
            rows.append(row)
        monkeypatch.setitem(plant.PINS, f"{kind}-{side}", pin(rows))
        return rows

    return tuple({f"{kind}-{side}": group(kind, side) for side in ("weak", "new")} for kind in ("m2", "impact"))


def test_preserve_cases_and_order(panels):
    expected = deepcopy(panels)
    m2, impact = panels
    result = plant.merge(*panels)
    assert panels == expected and list(result) == ["m2impact-weak", "m2impact-new"]
    for side in ("weak", "new"):
        source = m2["m2-"+side] + impact["impact-"+side]
        assert all(a is b for a, b in zip(source, result["m2impact-"+side], strict=True))


@pytest.mark.parametrize("change", [
    lambda d: d.pop("impact-new"), lambda d: d.update(terrain=[]),
    lambda d: d["impact-weak"].pop(), lambda d: d["impact-new"].reverse(),
    lambda d: d.update({"impact-new": tuple(d["impact-new"])}),
    lambda d: d["impact-weak"][0].update(split="train"),
    lambda d: d["impact-new"][1].update(gen2_terrain={}),
    lambda d: d["impact-weak"][2].update(robust={}),
    lambda d: d["impact-new"][3].update(not_json={1, 2}),
])
def test_reject_changed_inputs(panels, change):
    change(panels[1])
    with pytest.raises(ValueError):
        plant.merge(*panels)


@pytest.mark.parametrize("change", [
    lambda r: r.update(scene="scene-m2-new-1"), lambda r: r.update(name="m2-weak-0"),
    lambda r: r.update(settle=181), lambda r: r["gen2_carry"].update(robot_xml="other"),
    lambda r: r["gen2_carry"].update(static_pose=[1., 3.]),
    lambda r: r["gen2_carry"]["expected"].update(inertia=[2., 1.]),
    lambda r: r["gen2_carry"]["certificate"].pop("rail"),
])
def test_reject_duplicate_or_wrong_plant_even_if_resealed(panels, monkeypatch, change):
    rows = panels[1]["impact-weak"]
    change(rows[-1])
    monkeypatch.setitem(plant.PINS, "impact-weak", pin(rows))
    with pytest.raises(ValueError, match="duplicate|assemblies"):
        plant.merge(*panels)
