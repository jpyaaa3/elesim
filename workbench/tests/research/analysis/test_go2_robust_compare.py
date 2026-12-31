import json
from itertools import permutations

import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.analysis.go2_robust_compare import evaluation_plan, matched_pair


def _report(kind):
    return dict(role=kind+"-23", stats=dict(seed=23, randomized=kind=="dr", teacher=False,
                steps=200, update_opportunities=2, updates=2, valid=6, initialization="a"*64,
                architecture="b"*64))


@pytest.mark.parametrize("field,value", [("steps", 201), ("update_opportunities", 3),
    ("initialization", "different"), ("architecture", "other"), ("teacher", True),
    ("randomized", True), ("updates", 0), ("seed", 24)])
def test_matched_pair(field, value):
    left, right = _report("dr"), _report("nominal")
    right["stats"][field] = value
    if field == "seed":
        right["role"] = f"nominal-{value}"
    with pytest.raises(ValueError):
        matched_pair(left, right)


def test_evaluation_pairs_use_final_checkpoint_and_balance_order(tmp_path):
    zero, output = tmp_path/"zero", tmp_path/"comparison"
    for d in (zero, output):
        (d/"plans").mkdir(parents=True)
    cases = [dict(parent=str(i), robust=dict(mode="zero"), name=f"ref-{i}",
                  split="development", mu=.8+i/100) for i in range(6)]
    (zero/"plans/zero.json").write_text(json.dumps(cases))
    for kind in ("dr", "nominal"):
        job = tmp_path/kind
        (job/"checks").mkdir(parents=True)
        (job/"results").mkdir()
        report = _report(kind)
        p = job/"results"/(report["role"]+"-v2.npz")
        p.write_bytes(kind.encode())
        report["stats"]["actor"] = fingerprint(p)
        report["files"] = {str(p.relative_to(tmp_path)): fingerprint(p)}
        (job/"checks/training.json").write_text(json.dumps(report))
    args = output, zero, tmp_path/"dr", tmp_path/"nominal"
    plan = evaluation_plan(*args)
    assert len(plan) == 18
    orders = []
    for ref in cases:
        rows = [c for c in plan if c["parent"] == ref["parent"]]
        assert all(c["mu"] == ref["mu"] for c in rows)
        orders.append(tuple(c["name"].split("-")[-1] for c in rows))
        masked, = [c for c in rows if c.get("ablate") == "off"]
        assert masked["robust"]["sha256"] == fingerprint(output/"plans/dr.npz")
    assert set(orders) == set(permutations(("dr", "nominal", "off")))
    (output/"plans/nominal.npz").write_bytes(b"stale")
    with pytest.raises(ValueError, match="different staged"):
        evaluation_plan(*args)
