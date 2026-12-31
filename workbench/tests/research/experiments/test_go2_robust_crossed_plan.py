"""Check actual head indices, intervention pairs, clock budget and handedness."""
from collections import Counter
import json

import numpy as np

from workbench.research.experiments.go2_robust_context import head, FEATURES, _common
from workbench.research.experiments.go2_robust_crossed_plan import crossed, FAMILIES, SEEDS
from workbench.tests.research.experiments.test_go2_robust_context_plan import development, INITIAL


def index(case):
    f = np.zeros(len(FEATURES))
    x, y, w = case["cmd"]
    f[1:6] = [max(x, 0), max(-x, 0), abs(y), abs(w), np.sign(w)*y]
    spec = case["robust"]
    ch = spec["explore"]
    if ch == 4:
        f[-4:-1] = [(spec["occurrence"]+1)/4,1,-1]
    else:
        f[-1] = spec["occurrence"]
    return head(ch, f), case["family"]


def test_every_feedback_head_gets_all_four_families(tmp_path):
    p = tmp_path/"jg05/plans/jg05.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(development()))
    allocations = []
    for seed in SEEDS:
        nominal, dr = [crossed(tmp_path, seed, mode, INITIAL) for mode in (False, True)]
        assert len(nominal) == len(dr) == 576
        for a,b in zip(nominal, dr, strict=True):
            assert all(a[k] == b[k] for k in ("n","key","cmd","robust","train_slot",
                       "train_budget","train_block","family","train_reserve","noise_seed"))
        for a,b in zip(dr[::2], dr[1::2], strict=True):
            assert _common(a) == _common(b)
            assert a["robust"]["sign"] == 1 and b["robust"]["sign"] == -1
        assert len(set(c["robust"]["noise"] for c in dr)) == 288
        for j in (0, 1):
            cases = [c for c in dr if c["train_block"] == j]
            assert {c["train_budget"] for c in cases} == {
                sum(c["n"]+220 for c in cases if not c["train_reserve"])}
        for reserve in (False, True):
            rows = [c for c in dr[::2] if c["train_reserve"] == reserve]
            assert Counter(index(c) for c in rows) == {(i,f):1 for i in range(36) for f in FAMILIES}
            assert Counter(c["n"] for c in rows) == dict.fromkeys(range(350,398),3)
            assert set(Counter((c["family"], c["delay"]) for c in rows).values()) == {12}
            if not reserve:
                allocations.append({index(c):c for c in rows})
    for idx, a in allocations[0].items():
        b = allocations[1][idx]
        assert a["train_budget"] == b["train_budget"]
        x, y, w = a["cmd"]
        assert b["cmd"] == [x,-y,-w]
