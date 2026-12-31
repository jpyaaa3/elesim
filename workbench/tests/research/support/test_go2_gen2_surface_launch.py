"""Launch registration must not skip review or mix training branches."""
import json

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.support import go2_gen2_surface_launch as launch
from workbench.research.support.go2_gen2_surface_schedule import digest, scenes, signed


@pytest.mark.parametrize("seed", launch.SEEDS)
@pytest.mark.parametrize("field", [None, "first248", "smooth248"])
def test_same_start_then_distinct_verified_successors(tmp_path, seed, field):
    jobs = launch.tasks(seed, 0, field=field)
    parent = tmp_path/f"dr{seed}-v9.npz"
    save(parent, np.ones(SHAPE), np.zeros(SHAPE), 9)
    plans = signed(scenes(seed, 0), seed, 0, {b:parent for b in jobs})
    entries = {}
    for index, (b, name) in enumerate(jobs.items()):
        work = tmp_path/name
        work.mkdir()
        p = work/"d2.json"
        launch.register(p, plans[b])
        plan = launch.launch_plan(work, p, parent, digest(plans[b]))
        assert plan.inputs["parent"] == str(parent) and plan.inputs["cases"] == str(p)
        assert len(plan.stages) == 1 and plan.stages[0].gpu
        with pytest.raises(FileExistsError):
            launch.register(p, plans[b])
        p.write_text(p.read_text()+"\n")
        with pytest.raises(ValueError):
            launch.launch_plan(work, p, parent, digest(plans[b]))
        folder = tmp_path/("jobs-"+name)/"optimized/work/trials/results"
        folder.mkdir(parents=True)
        successor = folder/(b+"-v10.npz")
        sha = save(successor, np.ones(SHAPE)*(index+1), np.zeros(SHAPE), 10)
        entries[b] = dict(output=sha, gradient=dict(sha256=sha, effective=20, steps=10880),
                          account=dict(executed_ticks=10880))
    path = tmp_path/f"{seed}-floor.json"
    path.write_text(json.dumps(dict(seed=seed, update=0, training_only=True, promote=False,
                                    promotion_sha256="approved", branches=entries)))
    parents = launch.predecessor(tmp_path, tmp_path, seed, "approved", field=field)
    reverse = signed(scenes(seed, 1), seed, 1, parents)
    assert len({rows[0]["train_parent"]["sha256"] for rows in reverse.values()}) == 2
    with pytest.raises(ValueError):
        launch.predecessor(tmp_path, tmp_path, seed, "different", field=field)
    parents[f"dr{seed}"].write_bytes(parents[f"nom{seed}"].read_bytes())
    with pytest.raises(ValueError):
        launch.predecessor(tmp_path, tmp_path, seed, "approved", field=field)


@pytest.mark.parametrize("seed", launch.SEEDS)
def test_field_workers_and_promotion_must_stay_together(tmp_path, seed):
    ids = [name for prefix in (None, "first248", "smooth248")
           for update in (0, 1)
           for name in launch.tasks(seed, update, field=prefix).values()]
    assert len(ids) == len(set(ids)) == 12
    with pytest.raises(ValueError, match="unknown braking"):
        launch.tasks(seed, 0, field="unregistered")
    with pytest.raises(ValueError, match="unexpected selection"):
        launch.inputs(tmp_path, tmp_path, seed, 0, approval_pin="x")
    with pytest.raises(ValueError, match="approved field"):
        launch.inputs(tmp_path, tmp_path, seed, 0, field="first248")
    with pytest.raises(ValueError, match="approved field"):
        launch.inputs(tmp_path, tmp_path, seed, 0, field="smooth248", dry=True, approval_pin="x")
    with pytest.raises(ValueError, match="actual parents"):
        launch.inputs(tmp_path, tmp_path, seed, 1, field="first248", dry=True)


def test_field_must_check_both_workers_before_signing_plans(tmp_path, monkeypatch):
    from workbench.research.support import go2_gen2_surface_admission as gate

    seen = []

    def inconsistent(root, worker, device, prefix, pin):
        seen.append((worker, device, prefix, pin))
        return dict(source="bow223", physical_sha256=worker.name)

    monkeypatch.setattr(gate, "admit_field", inconsistent)
    seed = launch.SEEDS[1]
    with pytest.raises(ValueError, match="mismatched installations"):
        launch.inputs(tmp_path, tmp_path, seed, 0, field="smooth248", approval_pin="a"*64)
    assert seen == [(tmp_path / job, 2, "smooth248", "a"*64)
                    for job in launch.tasks(seed, 0, field="smooth248").values()]


def test_no_early_grasp_or_unregistered_seed():
    with pytest.raises(ValueError):
        launch.tasks(launch.SEEDS[0], 2)
    with pytest.raises(ValueError):
        launch.tasks(0, 0)
