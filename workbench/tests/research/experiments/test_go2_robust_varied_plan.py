"""Command-matched, exposure-balanced training on one inertial plant."""
from collections import Counter, defaultdict
import json

import pytest

from workbench.research.experiments.go2_robust_context import _common
from workbench.research.experiments.go2_robust_domain import Excitation, model_key, timestamps
from workbench.research.experiments.go2_robust_plan import SEEDS
from workbench.research.experiments.go2_robust_varied_plan import varied
from workbench.tests.research.experiments.test_go2_robust_context_plan import development, INITIAL


@pytest.mark.parametrize("seed", SEEDS)
def test_varied(tmp_path, seed):
    file = tmp_path/"jg05/plans/jg05.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(development()))
    nominal, dr = [varied(tmp_path, seed, mode, INITIAL) for mode in (False, True)]
    assert len(nominal) == len(dr) == 432
    assert dr == varied(tmp_path, seed, True, INITIAL)
    assert json.loads(json.dumps(dr, allow_nan=False)) == dr
    counts, impulses = defaultdict(Counter), Counter()
    for branch in (nominal, dr):
        for a, b in zip(branch[::2], branch[1::2], strict=True):
            assert _common(a) == _common(b)
            assert a["robust"]["sign"] == -b["robust"]["sign"]
            assert model_key(a) == (4.5, 0., 0.)
            Excitation(a)
    for a, b in zip(nominal[::2], dr[::2], strict=True):
        for k in ("key","cmd","n","train_budget","train_slot","train_block","robust",
                  "noise_seed","seed","family","train_reserve","event_stop","guarded_landing"):
            assert a[k] == b[k]
        assert not a["events"] and a["suite"] == "E1" and a["group"] == "H"
        assert a["gyro_sigma"] == 0 and a["physical"]["leg_gain"] == [1.]*4
        assert (timestamps(a)[-1] == a["n"]+220).all()
        assert b["suite"] == "E2"
        f = b["family"]
        stamps = timestamps(b)
        assert (stamps[:, 0] != stamps[:, 3]).any() == (f == 7)
        assert (len(set(b["physical"]["leg_gain"])) > 1) == (f == 7)
        assert (len(set(b["physical"]["foot_friction"])) == 4) == (f == 6)
        assert (b["pose"] == "capture") == (f == 1)
        assert b["dynamic"] == (f == 2)
        assert b.get("arm_diagnostics", False) == b["release_arm_servo"] == (f == 2)
        ch = b["robust"]["explore"]
        counts[b["train_reserve"], ch][f, b["delay"]] += 1
        for ev in b["events"]:
            if ev["type"] == "push":
                impulses[f,ev["trigger"]] += 1
    assert len(counts) == 14
    assert all(len(c) == 12 and len(set(c.values())) == 1 for c in counts.values())
    assert len(impulses) == 6 and set(impulses.values()) == {18}
