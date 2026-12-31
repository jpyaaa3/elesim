"""Migration is restricted to fixed public panels, regardless of exact pass counts."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_migration as migration


@pytest.mark.parametrize("number", ["120610","120620","120611","120612","120621","120622"])
def test_rehost_scope(number):
    spec = migration.spec(number)
    assert list(spec["groups"].values()) == ["m2-weak","m2-new"]
    assert spec["board"] == 1 and spec["seed"] == 226100+int(number[4])
    assert all(migration.bench.TRIAL.fullmatch(name) for name in spec["groups"])
    assert spec["roles"] == ("controls" if number[-1] == "0" else "reference")


@pytest.mark.parametrize("number", ["120510", "120600", "120613", "120630", "120610b0", "../120610"])
def test_no_other_kit(number):
    with pytest.raises(ValueError):
        migration.spec(number)


def batches():
    return {key: {i:dict(scene=i, checkpoint="fixed", updates=10, key="WQ",
                        ticks=20, passed=False, fault="body_envelope",
                        evidence=dict(code="x", name=f"{key}{i}", plan="p", engine="e", hash=str(i)))
                  for i in range(16)} for key in ("parent","off")}


def test_reproduced_failure_is_still_a_failure():
    records = batches()
    trial = deepcopy(records)
    trial["parent"][0]["fault"] = ""
    trial["off"][0]["evidence"]["hash"] = "drift"

    def source(field, row):
        x = row["evidence"]["hash"] == "drift"
        return nullcontext({k:np.array([x and k=="write",np.nan]) for k in (
            "write","rows","rl_sensors","robust_targets","arm_measured","rl_index")})

    rows = migration.compare_controls(Path("."), records, trial, source)
    assert len(rows) == 32
    assert sum(r["outcome_equal"] for r in rows) == 31
    assert [r["changed"] for r in rows if r["changed"]] == [["write"]]
    trial["parent"][0]["evidence"]["plan"] = "changed"
    with pytest.raises(ValueError, match="plan"):
        migration.compare_controls(Path("."), records, trial, source)
