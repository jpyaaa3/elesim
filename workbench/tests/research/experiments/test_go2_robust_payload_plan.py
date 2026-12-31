from collections import Counter

import pytest

from workbench.research.experiments.go2_robust_payload_plan import BUDGET, SEEDS, batches, model_key


@pytest.mark.parametrize("seed", SEEDS)
def test_paired_payload(seed):
    def plan(dr):
        groups = batches(seed, dr, "a"*64, {"accepted": True})
        assert len(groups) == (7 if dr else 1)
        rows = []
        for assembly, trials in groups.items():
            budget = sum(c["n"]+c["tail"] for c in trials if not c["train_reserve"])
            assert {c["train_budget"] for c in trials} == {budget}
            assert all(model_key(c) == assembly and c["split"] == "train" for c in trials)
            for a, b in zip(trials[::2], trials[1::2], strict=True):
                assert a["robust"]["sign"] == 1 and b["robust"]["sign"] == -1
                assert a["robust"]["noise"] == b["robust"]["noise"]
                assert a["physical_hash"] == b["physical_hash"]
                assert a["train_slot"] == b["train_slot"]
                if not a["train_reserve"]:
                    rows.extend([a, b])
        assert sum(c["n"]+c["tail"] for c in rows) == BUDGET
        return sorted(rows, key=lambda c: c["train_slot"])

    dr, nominal = plan(True), plan(False)
    assert Counter(model_key(c)[0] for c in dr) == {4.5:32, 4.525:32, 4.625:32, 4.725:32}
    assert Counter(c["family"] for c in dr) == {3:32, 4:32, 5:32, 8:32}
    for c, control in zip(dr, nominal, strict=True):
        for field in ("command_hash", "seed", "noise_seed", "robust", "train_slot"):
            assert c[field] == control[field]
        assert not control["dynamic"] and not control["events"]
        assert c["dynamic"] == (c["family"] == 5)
        if c["family"] == 8:
            assert c["events"][0]["trigger"] in ("transfer", "brake")


def test_missing_arm_clearance():
    with pytest.raises(ValueError, match="certificate"):
        batches(SEEDS[0], True, "a"*64, {})
