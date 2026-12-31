"""Use temporary actors and synthetic rows only, with deliberately repeated directions."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_keep_roles as keep
from workbench.research.experiments import go2_gen2_surface_roles as public


def _case(i, group=None):
    row = dict(name=f"synthetic-WQ-{i}", key="WQ", n=420+i, path="D2", arm_diagnostics=True,
               gen2_terminal="angular135", tail=220 if group in (None, "switch") else 300)
    if group is not None:
        row.update(stratum=group, split="A", gen2_first=True)
    if group in ("load", "load_arm"):
        row.update(gen2_carry=dict(expected=dict(mode="G"), certificate=dict(path_samples=901+i)))
    if group in ("load_arm", "arm_switch"):
        row.update(dynamic=True, domain="gen2-arm", release_arm_servo=True,
                   gen2_probe=dict(arm="axis" if group == "load_arm" else "sweep"),
                   gen2_dynamic_support="carriage")
    else:
        row.update(gen2_ideal=True, gen2_walk_support="gravity")
    if group == "arm_switch":
        row.update(gen2_restart="stand", switch=[[99, [0., 0., 0.]], [319, [.8, 0., .8]]])
    if group == "switch":
        row.update(switch=[[160, [.8, 0., 0.]]])
    if i % 2:
        row["gen2_stage_two"] = True
    return row


@pytest.fixture
def actors(tmp_path, monkeypatch):
    paths, parents, weights = {}, {}, {}
    for i, tag in enumerate(public.V9):
        w = np.full(actor.SHAPE, (i+1)*.01)
        paths[tag] = tmp_path/f"{tag}-v15.npz"
        weights[tag] = actor.save(paths[tag], w, w*0., updates=15)
        if tag.startswith("dr"):
            old = tmp_path/f"{tag}-v9.npz"
            paths["prev"+tag[2:]] = old
            parents[tag] = actor.save(old, -w, w*0., updates=9)
    receipt = tmp_path/public.V15_RECEIPT.name
    receipt.write_text(json.dumps(dict(version=15, parents=parents, weights=weights)))
    monkeypatch.setattr(public, "V9", dict(public.V9, **parents))
    monkeypatch.setattr(public, "V15_RECEIPT", receipt)
    monkeypatch.setattr(keep, "KEEP_RECEIPT", tmp_path/keep.KEEP_RECEIPT.name)
    return paths


def _receipt(*batches):
    panels = {f"keep3-{i:03d}": public._digest([public._digest(c) for c in cases])
              for i, cases in enumerate(batches)}
    pins, _ = public._actors(15)
    receipt = dict(stage=3, version=15, registration_sha256="c"*64,
                   weights_sha256=public._digest(pins), panels=panels)
    keep.KEEP_RECEIPT.write_text(json.dumps(receipt))
    return receipt


@pytest.mark.parametrize("group", [None, "switch", "arm_switch", "load", "load_arm"])
def test_repeated_directions_retain_the_exact_original_scene(group, actors):
    cases = [_case(i, group) for i in range(3)]
    before = deepcopy(cases)
    _receipt(cases)
    rows = json.loads(json.dumps(keep.expand(cases, actors, trial="keep3-000")))
    assert len(rows) == len({r["name"] for r in rows}) == 27 and cases == before
    keep.check_panel(rows)
    keep.check_panel([dict(row, boot=True) for row in rows])
    for i, original in enumerate(cases):
        by_role = {r["gen2_screen"]: r for r in rows[9*i:9*i+9]}
        assert set(by_role) == {"base", "off226101", "off226102", *actors}
        for tag, row in by_role.items():
            assert row["gen2_stage_two"] is True and row["name"] == tag+"-"+original["name"]
            keep.check_role(dict(row, boot=True), tag)
            spec = row.copy()
            proof = spec.pop("gen2_keep_roles")
            assert proof["name"] == original["name"] and proof["index"] == i
            assert proof["added_stage_two"] is ("gen2_stage_two" not in original)
            if proof["added_stage_two"]:
                del spec["gen2_stage_two"]
            spec["name"] = proof["name"]
            del spec["gen2_screen"]
            if tag != "base":
                branch = "dr"+tag[3:] if tag.startswith("off") else tag
                assert spec.pop("robust")["path"] == str(actors[branch])
            if tag.startswith("off"):
                assert spec.pop("ablate") == "off"
            assert spec == original
            assert public._digest(spec) == proof["rows"][i]


def test_all_panel_sizes_and_mixed_order_rejection(actors):
    panels = [[_case(i) for i in range(n)] for n in range(1, 9)]
    _receipt(*panels)
    expanded = []
    for i, cases in enumerate(panels):
        rows = keep.expand(cases, actors, trial=f"keep3-{i:03d}")
        assert len(rows) == 9*(i+1)
        keep.check_panel(rows)
        expanded.append(rows)
    rows = expanded[1]
    for invalid in ([], rows[:-1], rows[:9], rows[9:]+rows[:9], [rows[1], rows[0], *rows[2:]],
                    [*expanded[0], *rows[9:]], [dict(rows[0], boot=True), *rows[1:]]):
        with pytest.raises(ValueError):
            keep.check_panel(invalid)
    for invalid in ([], panels[1][::-1], panels[0], panels[-1]+[_case(8)]):
        with pytest.raises(ValueError):
            keep.expand(invalid, actors, trial="keep3-001")
    duplicate = [_case(0), dict(_case(1), name=_case(0)["name"])]
    _receipt(duplicate)
    with pytest.raises(ValueError):
        keep.expand(duplicate, actors, trial="keep3-000")


def test_reject_foreign_authority_even_if_pinned(actors):
    source = _case(0)
    for change in (dict(train_block=0), dict(train_parent={}), dict(split="train"), dict(branch="dr"),
                   dict(training_only=True), dict(gen2_stream={}), dict(gen2_static=True),
                   dict(gen2_stage_three=False), dict(gen2_surface={}), dict(gen2_surface_field=True),
                   dict(gen2_grip_sweep=True), dict(gen2_field_roles={}), dict(gen2_keep_roles={}),
                   dict(gen2_surface_roles={}), dict(gen2_free_roles={}), dict(gen2_screen="base"),
                   dict(gen2_stage_two=1), dict(gen2_stage_two=False), dict(boot=True), dict(ablate="off"),
                   dict(robust={}), dict(path="A"), dict(promote=False), dict(name="../row"),
                   dict(gen2_carry={}), dict(tail=300), dict(gen2_dynamic_support="carriage")):
        cases = [dict(source, **change)]
        _receipt(cases)
        with pytest.raises(ValueError):
            keep.expand(cases, actors, trial="keep3-000")


def test_reject_role_swaps_or_rewritten_scene_during_replay(actors):
    cases = [_case(0), _case(1)]
    _receipt(cases)
    rows = keep.expand(cases, actors, trial="keep3-000")
    first = {c["gen2_screen"]: c for c in rows[:9]}
    row = first["dr226101"]
    proof = row["gen2_keep_roles"]
    keep.check_role(row, "dr226101")
    for change in (dict(gen2_stage_two=False), dict(boot=False), dict(boot=1), dict(n=100),
                   dict(name=rows[10]["name"]), dict(gen2_screen="base"), dict(ablate="off"),
                   dict(robust=first["prev226101"]["robust"]), dict(robust=first["dr226102"]["robust"]),
                   *(dict(gen2_keep_roles=dict(proof, **v)) for v in
                     (dict(index=1), dict(index=False), dict(name=cases[1]["name"]),
                      dict(added_stage_two=False), dict(added_stage_two=1), dict(trial="keep3-001"),
                      dict(rows=proof["rows"][::-1]), dict(registration_sha256="f"*64),
                      dict(weights_sha256="e"*64), dict(version=15.), dict(extra=None)))):
        with pytest.raises(ValueError):
            keep.check_role(dict(row, **change), "dr226101")
    with pytest.raises(ValueError):
        keep.check_role(dict(first["base"], robust=row["robust"]), "base")
    with pytest.raises(ValueError):
        keep.check_role(dict(first["off226101"], ablate=None), "off226101")
    with pytest.raises(ValueError):
        keep.check_role(row, "nom226101")
    proof["rows"].reverse()
    assert proof != first["base"]["gen2_keep_roles"]
    with pytest.raises(ValueError):
        keep.check_panel(rows)


def test_only_frozen_receipts_and_real_checkpoint_order(actors, tmp_path):
    cases = [_case(1)]
    record = _receipt(cases)
    pin = record["panels"]["keep3-000"]
    for patch in (dict(version=9), dict(stage=2), dict(extra=True), dict(weights_sha256="d"*64),
                  dict(registration_sha256="short"), dict(panels={"keep3-00": pin}),
                  dict(panels={"keep3-000": pin, "keep3-001": pin})):
        keep.KEEP_RECEIPT.write_text(json.dumps(dict(record, **patch)))
        with pytest.raises(ValueError):
            keep.expand(cases, actors, trial="keep3-000")
    _receipt(cases)
    for paths in (dict(actors, prev226101=actors["dr226101"]),
                  dict(actors, off226101=actors["dr226101"])):
        with pytest.raises(ValueError):
            keep.expand(cases, paths, trial="keep3-000")
    rows = keep.expand(cases, actors, trial="keep3-000")
    path = actors["dr226101"]
    other = tmp_path/"copy"/path.name
    other.parent.mkdir()
    other.write_bytes(path.read_bytes())
    off = next(r for r in rows if r["gen2_screen"] == "off226101")
    off["robust"]["path"] = str(other)
    with pytest.raises(ValueError):
        keep.check_panel(rows)
    off["robust"]["path"] = str(path)
    target = keep.KEEP_RECEIPT.rename(tmp_path/"other.json")
    keep.KEEP_RECEIPT.symlink_to(target)
    with pytest.raises(ValueError):
        keep.check_panel(rows)
