"""Synthetic inputs only. No sampling of development scenes or actor files."""
import json

import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.support.go2_gen2_stage_two_development import COMMANDS, scene_id
from workbench.research.support.go2_gen2_surface_history import check_fresh, paired_maps, training_inputs
from workbench.research.support.go2_gen2_surface_schedule import SEEDS, UPDATES


def case(n, key="WQ", mu=.7, **extra):
    spec = dict(normal=[1., 0.], offset_m=0., before=mu, after=mu)
    row = dict(n=n, key=key, gen2_surface=spec, **extra)
    return dict(row, scene=scene_id(row))


def test_nominal_removes_map_and_collapses_mirrors(tmp_path):
    training = tmp_path/"v2-audit231"
    training.mkdir()
    pins = {}
    for k, seed in enumerate(SEEDS):
        for block in UPDATES:
            n = block.budget//(2*block.pairs)-300
            rows = [case(n, "WQ" if k else "WE", .66+len(pins)*.01+i*.001,
                         stratum=block.stratum, tail=300) for i in range(block.pairs)]
            f = training/f"{seed}-{block.name}.json"
            f.write_text(json.dumps(rows))
            pins[str(f.relative_to(tmp_path))] = fingerprint(f)
    index = tmp_path/"v2-bank242/history.json"
    index.parent.mkdir()
    index.write_text(json.dumps(pins))
    pin = fingerprint(index)
    result = training_inputs(tmp_path, pin)
    assert len(result["dr"]) == 104
    assert len(result["nom"]) == len({b.budget//b.pairs for b in UPDATES})
    assert sum(map(len, result["nominal_repeats"].values())) == 104
    assert not result["shared"]
    assert set(result["excluded"]) == set(result["nom"]) | set(result["dr"])
    f.write_text("[]")
    with pytest.raises(ValueError, match="fingerprint"):
        training_inputs(tmp_path, pin)
    index.write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        training_inputs(tmp_path, fingerprint(index))


def test_gripper_only_friction_changes():
    def plans(mu):
        return [[case(i, key=k, mu=mu, gen2_grip_sweep=True, analysis_only=True, promote=False,
                      path="D2", gen2_carry=dict(expected=dict(mode="G", payload=dict(mass_kg=kg))))
                 for i, k in enumerate(COMMANDS, 350)] for kg in (.25, .5)]

    study, control = plans(.9), plans(.8)
    assert len(paired_maps(study, control)) == 32
    with pytest.raises(ValueError, match="both gripper"):
        paired_maps(study[:1], control)
    with pytest.raises(ValueError, match="incomplete"):
        paired_maps([study[0][::-1], study[1]], control)
    control[1][5]["n"] += 1
    control[1][5]["scene"] = scene_id(control[1][5])
    with pytest.raises(ValueError, match="unmatched"):
        paired_maps(study, control)


def test_reject_mirror_even_with_new_label_or_role():
    rows = {s: [case(i, split=s) for i in range(n, n+96)] for s, n in (("A", 20), ("B", 130))}
    reserved = [case(19)["scene"]]
    assert len(check_fresh(rows, reserved)["B"]) == 96
    with pytest.raises(ValueError, match="reused"):
        check_fresh(rows, [case(20, "WE")["scene"]])
    rows["B"][3] = case(20, "WE", split="B", name="other", gen2_screen="base")
    with pytest.raises(ValueError, match="reused"):
        check_fresh(rows, reserved)
