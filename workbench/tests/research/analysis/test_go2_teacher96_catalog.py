"""Public teacher inputs only. No physics, generated fixtures or protected cases."""
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_catalog as tc


def test_fixed_inventory_distinguishes_same_name_and_keeps_full_pilot():
    groups = tc._inventory()
    by_rank = {int(row["rank"]): row for panel in groups.values()
               for events in panel.values() for row, _ in events}
    assert len(groups) == 10 and sorted(by_rank) == list(range(1, 97))
    assert len({r["sha256"] for r in by_rank.values()}) == 40
    assert len({r["source"] for r in by_rank.values()}) == 35
    assert len({by_rank[i]["sha256"] for i in tc.PILOT}) == 12
    assert by_rank[24]["source"] == by_rank[83]["source"]
    assert by_rank[24]["sha256"] != by_rank[83]["sha256"]


def _record():
    z = {k: np.zeros((7, 1)) for k in tc.WRITES}
    z.update({k: np.zeros(1) for k in tc.INITIAL})
    z.update(robust_phase=np.array(["walk"]*7), rows=np.zeros((8, 59)),
             held_ticks=np.arange(-3, 8), held_samples=np.zeros((11, 4)), g2_support=np.zeros((11, 3)),
             rl_options=np.array([[2, 0], [4, 0]]), rl_early=np.array([True, False]),
             rl_index=np.array([[-1], [0], [1], [1]]))
    return z


def test_prefix_hash_ignores_later_frames_and_action_at_branch_point():
    z = _record()
    original = tc.prefix_digest(z, 4)
    z["write"][4] += .1
    z["held_samples"][8] += .3
    z["rows"][5] += .4
    z["rl_options"][1, 1] += 3
    z["rl_index"][2] = -1
    z["rl_early"][1] = True
    z["robust_phase"] = np.array(["walk"]*4 + ["transition"]*3)
    assert tc.prefix_digest(z, 4) == original


@pytest.mark.parametrize(("name", "index"), [
    ("write", 3), ("rl_index", 1), ("rows", 4), ("held_samples", 7),
    ("held_samples", 0), ("rl_early", 0), ("robust_targets", 2), ("arm_measured", 3),
])
def test_prefix_includes_prep_and_branch_state_and_last_motor_write(name, index):
    z = _record()
    original = tc.prefix_digest(z, 4)
    z[name][index] = 1 - z[name][index]
    assert tc.prefix_digest(z, 4) != original


@pytest.mark.parametrize("tick", [-1, 8, 4.0, True])
def test_impossible_branch_is_not_truncated(tick):
    with pytest.raises(ValueError, match="invalid prefix tick"):
        tc.prefix_digest(_record(), tick)


def test_physical_seed_does_not_select_the_checkpoint_and_anchor_must_match():
    tag = "dr226102"
    rel = Path("jobs-brake780-dr226102/optimized/work/trials/results/dr226102-v10.npz")
    w = np.arange(210., dtype=float).reshape((7, 30))
    spec = dict(mode="gen2", path=str("/original"/rel), sha256=tc.WEIGHTS[tag],
                deadline="steer-translate-v1", anchor=w[2].tolist())
    case = dict(split="screen", seed=226101, robust=spec, deadline_trial=dict(group="m2", side="weak"))
    checkpoints = {tag: (rel, w)}
    assert tc._bind(case, checkpoints) == tag
    spec["anchor"][0] += .001
    with pytest.raises(ValueError, match="wrong screen actor"):
        tc._bind(case, checkpoints)
    spec["path"] = "/other/dr226102-v10.npz"
    with pytest.raises(ValueError, match="wrong checkpoint path"):
        tc._bind(case, checkpoints)


def test_changed_configuration_rejected(tmp_path):
    yaml = tmp_path/"config.yaml"
    yaml.write_bytes(b"dt: 0.01")
    spec = {".": dict(bytes=8, sha256=tc.digest(yaml.read_bytes()))}
    tc._verify_tree(yaml, spec)
    yaml.write_bytes(b"dt: 0.02")
    with pytest.raises(ValueError, match="changed input"):
        tc._verify_tree(yaml, spec)
