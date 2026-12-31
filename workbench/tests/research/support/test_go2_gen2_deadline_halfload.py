"""Input-only isolation checks for the public 994 H restart contrast."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_halfload as half


ARCHIVE = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"


@pytest.mark.parametrize("field", ["seed","probe","switch","surface","certificate","contact_mode"])
def test_unchanged_projection_includes_donor_and_episode_fields(field):
    row = dict(seed=226102, gen2_probe={"q":[[1.]]}, switch=[[170,[0.,0.,0.]]],
               gen2_carry=dict(expected={}, robot_xml="assembly", certificate={"contact":"yes"}),
               gen2_surface={"before":.8}, scene="before",
               deadline_trial=dict(group="restart", donor="donor", source=dict(n=450,scene="source")))
    new = deepcopy(row)
    new.update(scene="after", gen2_carry=dict(new["gen2_carry"], expected={"mass":.75}, robot_xml="new"))
    new["deadline_trial"]["donor"] = "second"
    new["deadline_trial"]["source"]["scene"] = "updated"
    assert half._fixed(row) == half._fixed(new)
    if field == "seed":
        new["seed"] += 1
    elif field == "probe":
        new["gen2_probe"]["q"][0][0] = 2.
    elif field == "switch":
        new["switch"][0][0] += 1
    elif field == "surface":
        new["gen2_surface"]["before"] = .7
    elif field == "certificate":
        new["gen2_carry"]["certificate"]["contact"] = "no"
    else:
        new["deadline_trial"]["source"]["n"] += 1
    assert half._fixed(row) != half._fixed(new)


def test_changed_public_panel_not_read_as_input(tmp_path):
    folder = tmp_path/half.SOURCE
    folder.mkdir()
    (folder/"screen.json").write_text("{}")
    with pytest.raises(ValueError,match="unregistered"):
        half.panels(tmp_path)


@pytest.mark.parametrize("seed", half.SEEDS)
def test_actor_and_off_use_same_policy_without_altering_source(seed):
    source = dict(name="screen-restart-WQ", split="screen")
    spec = dict(path=f"/run/dr{seed}-v10.npz", sha256=half.V10[seed])
    actor, off = [half._bind(source,r,spec) for r in ("actor","off")]
    assert actor["robust"] == off["robust"] == spec
    assert actor["name"] == "actor-screen-restart-WQ" and "ablate" not in actor
    assert off["name"] == "off-screen-restart-WQ" and off["ablate"] == "off"
    assert source == dict(name="screen-restart-WQ", split="screen")


@pytest.fixture(scope="module")
def public_inputs():
    if not (ARCHIVE/half.SOURCE/"screen.json").is_file():
        pytest.skip("optional archived public restart panel unavailable")
    return half._original(ARCHIVE), half.panels(ARCHIVE/half.SOURCE)


def test_only_mass_changes_and_original_clocks_remain_valid(public_inputs):
    old, panels = public_inputs
    new = panels["restart"]
    assert len(new) == 8 and half.digest(new) == half.RESTART
    assert {r["key"] for r in new} == set(half.KEYS)
    assert {r["scene"] for r in old}.isdisjoint(r["scene"] for r in new)
    for a,b in zip(old,new,strict=True):
        assert "robust" not in b and "ablate" not in b and "train_block" not in b
        assert b["deadline_trial"]["group"] == "restart" and b["seed"] == 226102
        assert half.family(a) == half.family(b)
        assert half._motion(a) == half._motion(b)
        assert half.criteria(a) == half.criteria(b) == half.RANDOM
        assert half._fixed(a) == half._fixed(b)
        assert a["gen2_carry"]["certificate"] == b["gen2_carry"]["certificate"]
        assert a["gen2_carry"]["expected"]["payload"]["mass_kg"] == 1.
        assert b["gen2_carry"]["expected"]["payload"]["mass_kg"] == .75
        np.testing.assert_array_equal(half.frozen._targets(half.frozen.original(a)),
                                      half.frozen._targets(half.frozen.original(b)))
        with pytest.raises(ValueError,match="mixed assemblies"):
            half.frozen.carry.common_plant([half.frozen.original(a), half.frozen.original(b)])


def test_reproducible_and_tamper_evident_registration(public_inputs,tmp_path):
    assert half.register(ARCHIVE,tmp_path) == half.PROOF
    proof = half.verify(ARCHIVE/half.SOURCE,tmp_path)
    assert proof["count"] == 8 and proof["ticks_per_role"] == 7223
    assert not proof["executed"] and not proof["promote"] and not proof["prior_matched"]
    (tmp_path/"proof.json").write_text("{}")
    with pytest.raises(ValueError,match="unregistered"):
        half.verify(ARCHIVE,tmp_path)


@pytest.mark.parametrize("seed", half.SEEDS)
def test_original_994_worker_accepts_only_matched_v10_roles(public_inputs,tmp_path,monkeypatch,seed):
    from workbench.research.support import go2_gen2_deadline_panels as driver

    old, panels = public_inputs
    tag = f"dr{seed}"
    checkpoint = ARCHIVE/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
    template = ARCHIVE/"v2-dev994"/tag/"worker"
    if not template.is_dir() or not checkpoint.is_file():
        pytest.skip("optional public v10 template and actor unavailable")
    actors = [dict(checkpoint=checkpoint,pin=half.V10[seed],variant=v) for v in ("actor","off")]
    driver.stage(template, tmp_path, panels, actors)
    roles = json.loads((tmp_path/"role.json").read_bytes())
    rows = json.loads((tmp_path/"plans/restart.json").read_bytes())
    monkeypatch.setattr(half.frozen,"FROZEN",roles["pins"])
    monkeypatch.setattr(half,"panels",lambda root: panels)
    assert half.verify_bound(ARCHIVE,rows,seed) == half.digest(rows)
    assert half.frozen.common_plant(rows)["expected"]["model_sha256"] == half.MODELS[.75]
    assert all(len(half.frozen.arm_targets(row)) > 0 for row in rows)
    official = json.loads((template.parent/"plans/restart.json").read_bytes())
    controls = [r for r in official if not r["name"].startswith("legacy-")]
    assert len(controls) == len(rows) == 16
    for row, original in zip(rows,controls,strict=True):
        assert row["name"] == original["name"]
        spec = dict(original["robust"],path=str(checkpoint))
        assert row["robust"] == spec
        assert half._fixed(row) == half._fixed(dict(original,robust=spec))
    for edit in ["off","swap","mass","actor"]:
        changed = deepcopy(rows)
        if edit == "off":
            changed[1].pop("ablate")
        elif edit == "swap":
            changed[:2] = reversed(changed[:2])
        elif edit == "mass":
            changed[0]["gen2_carry"] = old[0]["gen2_carry"]
        else:
            for row in changed:
                row["robust"]["anchor"][0] += .01
        with pytest.raises(ValueError):
            half.verify_bound(ARCHIVE,changed,seed)

