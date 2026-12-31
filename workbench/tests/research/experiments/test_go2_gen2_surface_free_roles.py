"""Use the original unloaded scenes and small, temporary actor checkpoints."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_free_roles as free
from workbench.research.experiments import go2_gen2_surface_roles as loaded
from workbench.research.support import go2_gen2_surface_unloaded as plan


@pytest.fixture
def weights(tmp_path, monkeypatch):
    paths, parents, weights = {}, {}, {}
    for i, key in enumerate(loaded.V9):
        values = np.full(actor.SHAPE, (i+1)/100.)
        paths[key] = tmp_path/f"{key}-v15.npz"
        weights[key] = actor.save(paths[key], values, np.zeros_like(values), updates=15)
        if key.startswith("dr"):
            old = tmp_path/f"{key}-v9.npz"
            paths["prev"+key[2:]] = old
            parents[key] = actor.save(old, -values, np.zeros_like(values), updates=9)
    proof = tmp_path/loaded.V15_RECEIPT.name
    proof.write_text(json.dumps(dict(version=15, parents=parents, weights=weights)))
    monkeypatch.setattr(loaded, "V9", dict(loaded.V9, **parents))
    monkeypatch.setattr(loaded, "V15_RECEIPT", proof)
    return paths


@pytest.fixture(scope="module")
def cases():
    return {kind: plan.materialize(kind) for kind in plan.STRATA}


@pytest.mark.parametrize("stratum", plan.STRATA)
@pytest.mark.parametrize("index", range(4))
def test_public_panels_preserve_original_physics(cases, weights, stratum, index):
    original = cases[stratum][8*index:8*index+8]
    before = deepcopy(original)
    rows = json.loads(json.dumps(free.expand(original, weights), allow_nan=False))
    assert len(rows) == len({r["name"] for r in rows}) == 72
    assert original == before
    free.check_panel(rows)
    free.check_panel([dict(r, boot=True) for r in rows])
    for i, source in enumerate(original):
        group = {r["gen2_screen"]: r for r in rows[9*i:9*i+9]}
        assert set(group) == {"base", "off226101", "off226102", *weights}
        assert "robust" not in group["base"]
        for name, row in group.items():
            assert row["name"] == name+"-"+source["name"]
            assert all(row[k] == v for k, v in source.items() if k != "name")
            assert row["analysis_only"] is True and row["promote"] is False
            assert row["gen2_free_roles"]["index"] == index
            assert ("ablate" in row) == name.startswith("off")
            if name in weights:
                assert row["robust"]["path"] == str(weights[name])
        for seed in ("226101", "226102"):
            assert group["off"+seed]["robust"] == group["dr"+seed]["robust"]
            assert group["off"+seed]["ablate"] == "off"
            assert group["prev"+seed]["robust"]["sha256"] == loaded.V9["dr"+seed]


def test_only_eight_registered_rows_in_the_original_order(cases, weights):
    panel = cases["friction"][:8]
    for batch in (panel[:-1], panel[::-1], panel[1:]+panel[:1], cases["friction"],
                  [cases["friction_reverse"][0], *panel[1:]],
                  [dict(panel[0], train_block=0), *panel[1:]]):
        with pytest.raises(ValueError):
            free.expand(batch, weights)
    rows = free.expand(panel, weights)
    other = free.expand(cases["friction"][8:16], weights)
    for trials in ([], rows[:-1], [rows[1], *rows[1:]], rows[::-1],
                   [other[0], *rows[1:]], [dict(rows[0], boot=True), *rows[1:]]):
        with pytest.raises(ValueError):
            free.check_panel(trials)


def test_unregistered_authority_or_input_is_rejected(cases, weights):
    rows = free.expand(cases["friction_reverse"][:8], weights)
    group = {r["gen2_screen"]: r for r in rows[:9]}
    row = group["dr226101"]
    proof = row["gen2_free_roles"]
    free.check_role(dict(row, boot=True), "dr226101")
    for change in (dict(boot=False), dict(split="A"), dict(train_block=0), dict(promote=True),
                   dict(analysis_only=False), dict(n=row["n"]+1), dict(scene="0"*64), dict(switch=[]),
                   dict(gen2_surface={}), dict(gen2_carry={}), dict(gen2_surface_roles={}),
                   dict(gen2_screen="nom226101"), dict(physical={}), dict(ablate="off"),
                   dict(name="base"), dict(robust=group["dr226102"]["robust"]),
                   *(dict(gen2_free_roles=dict(proof, **d)) for d in
                     (dict(index=False), dict(version=9), dict(seed=0), dict(stratum="friction"),
                      dict(rows=proof["rows"][::-1]), dict(weights_sha256="0"*64), dict(extra=0)))):
        with pytest.raises(ValueError):
            free.check_role(dict(row, **change), "dr226101")
    with pytest.raises(ValueError):
        free.check_role(dict(group["base"], robust=row["robust"]), "base")
    with pytest.raises(ValueError):
        free.check_role(dict(group["off226101"], ablate="disabled"), "off226101")
    with pytest.raises(ValueError):
        free.check_role(row, "prev226101")
    row["gen2_surface"]["normal"][0] = 5
    assert group["base"]["gen2_surface"] == cases["friction_reverse"][0]["gen2_surface"]
    with pytest.raises(ValueError):
        free.check_panel(rows)


def test_bind_receipt_and_exact_files_for_all_roles(cases, weights, tmp_path):
    batch = cases["friction"][:8]
    with pytest.raises(ValueError):
        free.expand(batch, dict(weights, prev226101=weights["dr226101"]))
    with pytest.raises(ValueError):
        free.expand(batch, dict(weights, off226101=weights["dr226101"]))
    rows = free.expand(batch, weights)
    off = next(r for r in rows if r["gen2_screen"] == "off226101")
    src = weights["dr226101"]
    alternate = tmp_path/"other"/src.name
    alternate.parent.mkdir()
    alternate.write_bytes(src.read_bytes())
    off["robust"]["path"] = str(alternate)
    with pytest.raises(ValueError, match="checkpoint path"):
        free.check_panel(rows)
    off["robust"]["path"] = str(src)
    src.write_bytes(weights["nom226101"].read_bytes())
    with pytest.raises(ValueError, match="checkpoint"):
        free.check_role(off, "off226101")
    loaded.V15_RECEIPT.unlink()
    with pytest.raises(ValueError, match="receipt"):
        free.expand(batch, weights)
