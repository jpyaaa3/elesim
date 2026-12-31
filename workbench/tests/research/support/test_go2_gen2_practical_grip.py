"""Dry checks for the isolated G500 training inputs. Never run a rollout."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil

import pytest

from workbench.research.experiments.go2_gen2_credit_clock import contract
from workbench.research.experiments.go2_gen2_phase_roles import check_role
from workbench.research.experiments.go2_gen2_run import initialize
from workbench.research.experiments.go2_gen2_surface_phase_path import trajectory
from workbench.research.support import go2_gen2_practical_grip as grip
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM
from workbench.research.support.go2_gen2_surface_schedule import _nominal, digest


WORKBENCH = Path(__file__).resolve().parents[3]
ROOT = WORKBENCH/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
PHASE = ROOT/"v2-phase790"
PARENTS = {tag: ROOT/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
           for tag in grip.V10}


@pytest.fixture(scope="module")
def planned():
    if not ROOT.exists():
        pytest.skip("the audited phase790 inputs and v10 actors are local research evidence")
    return grip.plans(PHASE, PARENTS)


def test_missing_or_counterfeit_parent_is_rejected_before_assembly(tmp_path):
    with pytest.raises(ValueError, match="parents"):
        grip.plans(tmp_path, {})
    paths = {tag: tmp_path/(tag+"-v10.npz") for tag in grip.V10}
    for path in paths.values():
        path.write_bytes(b"substitute")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        grip.plans(tmp_path, paths)
    with pytest.raises(ValueError, match="wrong practical grip parent"):
        grip.plans(tmp_path, dict(paths, dr226101=paths["nom226101"]))


def test_no_alternate_source_or_short_batch(tmp_path):
    (tmp_path/"226101-grip.json").write_text("[]")
    with pytest.raises(ValueError, match="changed practical grip input"):
        grip.verify_batch([dict(branch="dr226101")]*24, phase790=tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        grip.verify_batch([])


def test_four_branches_retain_the_actual_v10_parents_and_paired_drives(planned):
    pins = grip.verify_plans(planned, PHASE, PARENTS)
    assert pins == {tag: digest(rows) for tag, rows in planned.items()}
    assert grip.V10 == json.loads((ROOT/"v2-pair787/status.json").read_bytes())["weights"]
    for tag, rows in planned.items():
        assert grip.verify_batch(rows, phase790=PHASE) == pins[tag]
        assert len(rows) == 24
        assert sum(c["n"]+c["tail"] for c in rows[:16]) == 12720
        assert len({c["robust"]["noise"] for c in rows}) == 12
        for i, (pos, neg) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            assert pos["scene"] == rows[2*(i % 8)]["scene"]
            assert pos["train_parent"] == dict(branch=tag, updates=10, sha256=grip.V10[tag])
            assert pos["robust"]["sign"] == 1 and pos["robust"]["sigma"] == .12
            assert neg == dict(pos, name=neg["name"], robust=dict(pos["robust"], sign=-1))
        with pytest.raises(ValueError):
            contract(rows[0])
        with pytest.raises(ValueError):
            check_role(rows[0], tag)
    for seed in ("226101", "226102"):
        raw = json.loads((PHASE/f"{seed}-grip.json").read_bytes())
        dr, nom = planned["dr"+seed], planned["nom"+seed]
        assert sum("gen2_brake_sweep" in c for c in dr[:16:2]) == 4
        for i, (loaded, control) in enumerate(zip(dr, nom, strict=True)):
            assert loaded["robust"] == control["robust"]
            assert grip.original(loaded) == raw[(i//2) % 8]
            assert control == dict(_nominal(loaded), **{k: control[k] for k in
                                   ("name", "branch", "train_parent", "parent_source")})
        assert grip.practical_clock(nom[0], FLAT) == FLAT
        with pytest.raises(ValueError, match="nominal"):
            grip.original(nom[0])
        with pytest.raises(ValueError, match="criteria"):
            grip.practical_clock(dr[0], FLAT)


def test_unchanged_physics_for_mounted_and_replayed_episodes(planned, tmp_path):
    rows = deepcopy(planned["dr226101"])
    parent = PARENTS["dr226101"]
    assert initialize(rows, tmp_path, parent) == (10, grip.V10["dr226101"])
    with pytest.raises(ValueError):
        grip.verify_batch(rows)
    row = dict(rows[2], boot=True, training_limit=123)
    source = grip.original(row)
    assert len(trajectory(source)) == row["n"] + source["gen2_brake_sweep"]["post_ticks"] + 1
    assert grip.practical_clock(row, RANDOM) == RANDOM
    assert "train_parent" not in source and "robust" not in source
    mounted = tmp_path/"parent.npz"
    moved = mounted.rename(tmp_path/"actor.npz")
    with pytest.raises(ValueError):
        grip.original(row)
    assert grip.original(row, replay_parent=moved) == source
    assert grip.practical_clock(row, RANDOM, replay_parent=moved) == RANDOM
    with pytest.raises(ValueError):
        grip.original(row, replay_parent=PARENTS["dr226102"])
    mounted.write_bytes(b"tampered mount")
    with pytest.raises(ValueError):
        grip.original(row, replay_parent=moved)
    row["robust"]["path"] = str(moved)
    assert grip.original(row) == source
    for invalid in (0, True, row["n"]+301):
        with pytest.raises(ValueError):
            grip.practical_clock(dict(row, training_limit=invalid), RANDOM)


def test_unsigned_retimed_or_inference_rows_cannot_claim_training(planned):
    rows = planned["dr226101"]
    case = rows[2]
    for edit in (dict(train_parent=dict(case["train_parent"], updates=11)),
                 dict(gen2_practical_grip=False), dict(pair_index=True), dict(split="open"),
                 dict(gen2_screen="dr226101"), dict(gen2_brake_only=True), dict(promote=False),
                 dict(gen2_brake_sweep=dict(case["gen2_brake_sweep"], start=0)),
                 dict(robust=dict(case["robust"], sign=True)),
                 dict(robust=dict(case["robust"], sigma=0.))):
        with pytest.raises(ValueError):
            grip.original(dict(case, **edit))
    with pytest.raises(ValueError):
        grip.practical_clock(grip.original(case), RANDOM)
    with pytest.raises(ValueError):
        grip.verify_batch(rows[:16]+rows[:8])
    with pytest.raises(ValueError):
        grip.verify_batch(rows[1:]+rows[:1])
    with pytest.raises(ValueError):
        grip.verify_plans(dict(planned, dr226101=planned["dr226102"]), PHASE, PARENTS)


def test_flat_worker_uses_its_adjacent_pinned_inputs(planned, tmp_path, monkeypatch):
    local = tmp_path/"phase790"
    local.mkdir()
    for name in grip.INPUTS:
        shutil.copyfile(PHASE/name, local/name)
    module = shutil.copyfile(grip.__file__, tmp_path/"go2_gen2_practical_grip.py")
    for package in ("experiments", "support"):
        monkeypatch.syspath_prepend(str(WORKBENCH/"research"/package))
    spec = spec_from_file_location("practical_standalone", module)
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    from go2_gen2_criteria import criteria
    rows = planned["dr226101"]
    assert worker.verify_batch(rows) == digest(rows)
    assert worker.practical_clock(rows[0], criteria(rows[0])).name == "random"
    assert worker.original(rows[0]) == grip.original(rows[0])
    (local/"summary.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed practical grip input"):
        worker.verify_batch(rows)
