"""Exercise a new worker run, including local batch zero and global revision three."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_brake_refit as check
from workbench.research.experiments import go2_robust_brake_refit as reg
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_train import train
from workbench.tests.research.analysis import test_go2_robust_varied_audit as fixture


@pytest.mark.parametrize("seed,folders", [(1216201, ("xb01", "xb02")), (1216202, ("xb03", "xb04"))])
def test_no_single_parent_registration(tmp_path, seed, folders):
    assert reg.jobs(seed, "xb") == folders
    for job in folders:
        checks = tmp_path/job/"checks"
        checks.mkdir(parents=True)
        (checks/"unpaired-replay.json").write_text("{}")
    (tmp_path/folders[0]/"checks/training.json").write_text("{}")
    with pytest.raises(ValueError, match="paired XB"):
        reg.plan_pair(tmp_path, seed)


def test_continuation_changes_only_name_v2_and_provenance():
    base = fixture._small_plan("0"*64)[2:]
    source = deepcopy(base)
    hashes = {"xb01": "1"*64, "xb02": "2"*64}
    plan = reg._continuation(base, "3"*64, hashes)
    assert source == base
    for a, b in zip(source, plan, strict=True):
        assert b == dict(a, name=a["name"]+"-refit", xb_reports=hashes,
                         robust=dict(a["robust"], sha256="3"*64))


@pytest.mark.parametrize("field", [0, 1])
def test_walking_weights_remain_exact_even_below_replay_tolerance(field):
    w = np.zeros(context.SHAPE)
    v = np.zeros_like(w)
    after = [w.copy(), v.copy(), 3]
    after[0][3, 1] = .25
    assert check.verify_refit((w, v, 2), after, after[:2]) == 1
    after[field][35, 2] = 1.e-15
    with pytest.raises(ValueError, match="changed walking"):
        check.verify_refit((w, v, 2), after, after[:2])
    with pytest.raises(ValueError, match="V2 to V3"):
        check.verify_refit((w, v, 1), after, after[:2])


def test_worker_new_checkpoint_credit_restart_and_input_binding(tmp_path, monkeypatch):
    # The synthetic fixture supplies only one intervention pair. No model or GPU.
    initial = tmp_path/"initial.npz"
    w = np.zeros(context.SHAPE)
    w[0, 0] = .02
    w[3, 0] = -.01
    v = w.copy()
    sha = context.save(initial, w, v, 2)
    plan = reg._continuation(fixture._small_plan(sha)[2:], sha, {})
    folder = tmp_path/"xr02"
    out = folder/"results"
    out.mkdir(parents=True)
    for c in plan:
        c["train_block"] = 0
        c["robust"]["path"] = str(initial)
    tag = plan[0]["branch"]
    digest = check.digest(plan)

    def run(case):
        packet = fixture._packet(case, initial, digest)
        np.savez(out/(case["name"]+".npz"), **packet)

    train(plan, out, run, digest)
    train(plan, out, lambda case: pytest.fail("repeated accepted trajectory"), digest)
    row, = check.read(out/(tag+".json"))
    assert row["batch"] == 0 and row["from_sha256"] == sha
    assert not (out/(tag+"-v1.npz")).exists()
    after = context.load(out/(tag+"-v3.npz"), row["to_sha256"])
    monkeypatch.setattr(check.audit.sensors, "domain_checks", lambda z, c: ({}, []))

    def trial(i, source):
        return check._trial(folder, source, row["trajectories"][i], 540-i*270,
                            row, initial, fixture.sample().feet[0], w, v, {})

    batch = []
    for i, c in enumerate(plan):
        executed, _, data, record = trial(i, c)
        assert record["local_block"] == 0 and record["block"] == 2
        batch.append((executed, data))
    a, b, _ = context.improve(batch, w, v)
    check.verify_refit((w, v, 2), after, (a, b))
    assert check.shadow(batch, w, a)["pairs"] == 1
    with pytest.raises(ValueError, match="diverged"):
        trial(0, dict(plan[0], noise_seed=9876))
    wrong = dict(row, plan_hash="b"*64)
    with pytest.raises(ValueError, match="stale"):
        check._trial(folder, plan[0], row["trajectories"][0], 540, wrong, initial,
                     fixture.sample().feet[0], w, v, {})
    credit = out/(plan[0]["name"]+".credit.npz")
    with np.load(credit, allow_pickle=False) as z:
        fields = dict(z)
    fields["reward"][7] += .001
    np.savez(credit, **fields)
    with pytest.raises(ValueError, match="reward"):
        trial(0, plan[0])
