"""Candidate holdout isolation, reproducibility and physical coordinate semantics."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from elesim_sim.rl.configs.loader import ConfigError, load_config
from elesim_sim.rl.goal_dataset import PARTITIONS, digest, grouped_rows, make_manifest
from elesim_sim.rl.hugmap import HugmapGoals
from elesim_sim.rl.scene import resolve_bundle_dir


@pytest.fixture(scope="module")
def data():
    cfg = load_config(overrides=["start_pose.hugmap.min_bend_deg=0"]).resolved_for_curriculum()
    bank = HugmapGoals(cfg, resolve_bundle_dir(cfg), "cpu")
    return cfg, bank, make_manifest(bank)


def load_bank(data, tmp_path, partition="train", manifest=None):
    cfg, _, default = data
    path = tmp_path / "split.json"
    path.write_text(json.dumps(manifest or default))
    h = dataclasses.replace(cfg.start_pose.hugmap, dataset_path=str(path), partition=partition)
    cfg = dataclasses.replace(cfg, start_pose=dataclasses.replace(cfg.start_pose, hugmap=h))
    return HugmapGoals(cfg, resolve_bundle_dir(cfg), "cpu")


def test_split_is_reproducible_but_holdouts_change_with_seed(data):
    _, bank, manifest = data
    assert make_manifest(bank) == manifest
    other = make_manifest(bank, seed=99)
    assert manifest["partitions"]["train"] == other["partitions"]["train"]
    assert manifest["partitions"]["test"] != other["partitions"]["test"]


def test_placements_angles_and_mirrors_never_leak(data):
    owners = {}
    for partition, items in data[2]["partitions"].items():
        for item in items:
            for key in (item["group_id"], item["row_key"], tuple(item["row"][:3]),
                        tuple(item["row"][3:5])):
                assert owners.setdefault(key, partition) == partition
    assert all(data[2]["partitions"][p] for p in PARTITIONS)


def test_duplicate_alternatives_and_cross_diameter_angles_form_one_component():
    rows = np.array([[100,1,2,10,-90,.1], [100,1,2,20,-80,.2],
                     [110,3,4,20,-80,.3], [110,5,6,30,-70,.2]])
    assert sorted(map(sorted, grouped_rows(rows))) == [[0,1,2], [3]]


def test_train_sampler_uses_representatives_even_on_first_rung(data, tmp_path):
    bank = load_bank(data, tmp_path)
    radii = torch.tensor(list(bank.cfg.object.radius_choices())).repeat_interleave(128)
    _, _, ids = bank.sample(radii, randomise=False, generator=torch.Generator().manual_seed(22))
    assert len(ids.unique()) > 30
    assert {bank.conditions[i]["id"] for i in ids} <= {
        x["id"] for x in data[2]["partitions"]["train"]}
    assert (bank.goals[:,1] > 0).any() and (bank.goals[:,1] < 0).any()


@pytest.mark.parametrize("partition", PARTITIONS)
def test_partition_preserves_total_angles_and_mirror_coordinates(data, tmp_path, partition):
    bank = load_bank(data, tmp_path, partition)
    np.testing.assert_allclose(np.degrees(bank.goals[:,2:].numpy())*5,
                               bank.rows[:,3:5], atol=3e-5)
    # Each adjacent pair is the same candidate at opposite Roll.
    torch.testing.assert_close(bank.positions[::2,0], bank.positions[1::2,0])
    torch.testing.assert_close(bank.positions[::2,1], -bank.positions[1::2,1])
    torch.testing.assert_close(bank.positions[::2,2], bank.positions[1::2,2])


def test_corruption_and_rehashed_leakage_are_both_rejected(data, tmp_path):
    value = json.loads(json.dumps(data[2]))
    value["seed"] += 1
    with pytest.raises(ConfigError, match="digest"):
        load_bank(data, tmp_path, manifest=value)
    value = json.loads(json.dumps(data[2]))
    item = dict(value["partitions"]["train"][0], id="forged-id")
    value["partitions"]["test"].append(item)
    value["sha256"] = digest({k:v for k,v in value.items() if k != "sha256"})
    with pytest.raises(ConfigError, match="leaks"):
        load_bank(data, tmp_path, manifest=value)


def test_smallest_diameter_still_has_three_disjoint_splits(data):
    tiny = next(s for s in data[2]["strata"] if s["diameters_mm"] == [200])
    assert (tiny["train"], tiny["validation"], tiny["test"]) == (6,2,4)


def test_evaluation_counts_immediate_retention_failure_without_timeout():
    from elesim_sim.rl.eval import EpisodeTracker, classify
    tracker = EpisodeTracker(4, "cpu")
    reasons = {name: torch.tensor(values) for name, values in dict(
        success=[False,True,False,False], collision=[False,False,True,False],
        topple=[False]*4, retention=[True,False,False,False],
        simulation_error=[False,False,False,True]).items()}
    ok, failed, _ = classify(SimpleNamespace(script=object()), tracker, reasons,
                              torch.zeros(4,dtype=torch.bool), torch.arange(4))
    assert ok == 1 and failed["retention"] == 1 and failed["simulation_error"] == 1
    assert ok + sum(failed.values()) == 4


def test_terminal_transition_survives_reset_and_home_evaluation_cannot_retreat():
    from elesim_sim.rl.eval import EpisodeTracker
    from elesim_sim.rl.envs.wrap_env import WrapGraspEnv
    tracker = EpisodeTracker(1,"cpu")
    transition = {k:torch.tensor([True]) for k in
                  ("touched","wrap_attempted","support","go2","housing","floor")}
    transition["phi"] = torch.tensor([2.5])
    tracker.update_transition(transition)
    assert tracker.touched.item() and tracker.phi_max.item() == 2.5
    env = SimpleNamespace(cfg=load_config(), _start_pose_frozen=False)
    WrapGraspEnv.freeze_start_pose_at_home(env)
    for _ in range(1000):
        WrapGraspEnv._note_start_pose_outcome(env, torch.tensor([True]),torch.tensor([False]))
    assert env._start_t_lo == env._start_t_hi == 0
