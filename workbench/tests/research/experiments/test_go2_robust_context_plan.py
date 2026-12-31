"""Context policy assignments, using only synthetic development inputs in memory."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.research.experiments.go2_repair_evaluation import controller
from workbench.research.experiments.go2_robust_context_plan import contextual
from workbench.research.experiments.go2_robust_plan import DIRECTIONS, SEEDS
from workbench.research.experiments.go2_robust_routes import fixed_support


INITIAL = "a" * 64


def development():
    names = ("N-settle-X1-AQ", "N-lead-X1-AQ", "N-settle-X1-SE",
             "N-random-X2-DE", "N-random-X2-SE", "N-random-X2-SQ")
    rows = []
    for i, name in enumerate(names):
        _, _, domain, key = name.split("-")
        moving = domain == "X2"
        rows.append(dict(condition=name, key=key, split="development", path="D2",
                         domain=domain, pose="home" if moving else "capture", dynamic=moving,
                         seed=100+i, noise_seed=200+i, n=360+2*i, gain=.97, mu=.95+i*.01,
                         push=.3, delay=2, gyro_sigma=.01, arm_certificate={"accepted": True},
                         robust={"mode": "zero"}, parent="development", reflect=False,
                         scales=[99.] * 3, cmd=[0.] * 3, switch=[[90, [0.] * 3]],
                         observation_lead="admit", timed_settle=True, floor_return=True))
    return rows


def schedule(seed, randomized, source=None):
    root = Path("in-memory")
    data = development() if source is None else source
    with patch.object(Path, "read_text", autospec=True, return_value=json.dumps(data)) as read:
        rows = contextual(root, seed, randomized, INITIAL)
        read.assert_called_once_with(root / "jg05/plans/jg05.json")
    assert rows == json.loads(json.dumps(rows, allow_nan=False))
    return rows


@pytest.mark.parametrize("seed", SEEDS)
def test_matched_controller_and_actual_commands(seed):
    nominal, randomized = schedule(seed, False), schedule(seed, True)
    expected = {c["seed"]: c for c in development()}
    for a, b in zip(nominal, randomized, strict=True):
        assert a["branch"] == f"nominal-{seed}" and b["branch"] == f"dr-{seed}"
        assert a["name"].removeprefix(a["branch"]) == b["name"].removeprefix(b["branch"])
        for k in ("train_block", "train_budget", "train_slot", "train_reserve", "key",
                  "n", "seed", "noise_seed", "robust"):
            assert a[k] == b[k]
        assert a["robust"]["mode"] == "context"
        assert a["robust"]["sha256"] == INITIAL
        assert a["robust"]["path"] == "/trial/plans/initial.npz"
        spec = a["robust"]
        extra = {"window"} if spec["explore"] in (1, 2) and spec["occurrence"] else set()
        assert set(spec) == {"mode", "sha256", "path", "explore", "occurrence", "noise", "sign"} | extra
        assert a["pose"] == "home" and not a["dynamic"] and "arm_certificate" not in a
        assert a["gain"] == a["mu"] == 1.
        assert a["push"] == a["delay"] == a["gyro_sigma"] == 0.
        anchor = expected[b["seed"]]
        for k in ("n", "pose", "dynamic", "arm_certificate"):
            assert b[k] == anchor[k]
        assert "train_push_axis" not in a
        if b["key"] in ("AQ", "DE") and b["seed"] in (100, 103):
            for k in ("gain", "mu", "push", "delay", "gyro_sigma"):
                assert b[k] == anchor[k]
            assert b["train_push_axis"] == ("+y" if b["seed"] == 100 else "-y")
        else:
            assert .93 <= b["mu"] <= 1.07 and .95 <= b["gain"] <= 1.025
            assert .004 <= b["gyro_sigma"] <= .012 and b["delay"] in (1, 2)
            assert .50 <= b["push"]*1.9803112030029297 <= .90
        assert b.get("release_arm_servo", False) == b["dynamic"]
        baseline = fixed_support(controller({"key": a["key"]}, "D2"))
        for row in (a, b):
            assert row["split"] == "train" and not row["film"]
            assert not {"parent", "observation_lead", "timed_settle", "floor_return"} & row.keys()
            assert all(row[k] == v for k, v in baseline.items() if k != "film")
            u = commanded(row, row["n"] + 220)
            assert (u[:row["n"]] == velocity(row["key"])).all()
            assert not u[row["n"]:].any()


@pytest.mark.parametrize("seed", SEEDS)
def test_primary_pairs_and_bounded_reserve(seed):
    rows = schedule(seed, True)
    assert len({r["name"] for r in rows}) == len(rows) == 432
    assert len({r["robust"]["noise"] for r in rows}) == 216
    assert [r["train_block"] for r in rows] == [0] * 240 + [1] * 192
    decisions = ({(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)},
                 {(3, 0), (4, 0), (5, 0), (6, 0)})
    for block, count in enumerate((60, 48)):
        group = [r for r in rows if r["train_block"] == block]
        budget = sum(r["n"] + 220 for r in group[:2 * count])
        assert {r["train_budget"] for r in group} == {budget}
        samples = defaultdict(list)
        for i, (plus, minus) in enumerate(zip(group[::2], group[1::2], strict=True)):
            spec = plus["robust"]
            assert plus["train_slot"] == i and plus["train_reserve"] is (i >= count)
            assert spec["sign"] == 1 and plus["name"].endswith(f"-b{block}-p{i}-s1")
            assert minus == dict(plus, name=plus["name"][:-1] + "0", robust=dict(spec, sign=-1))
            if not plus["train_reserve"]:
                samples[spec["explore"], 0 if spec["explore"] == 4 else spec["occurrence"]].append(plus)
        assert set(samples) == decisions[block]
        for cases in samples.values():
            fresh = [r for r in cases if not (r["key"] in ("AQ", "DE") and r["seed"] in (100, 103))]
            assert len({r["mu"] for r in fresh}) == len(fresh) == 8
            assert Counter(r["train_push_axis"] for r in fresh) == dict.fromkeys(("+x","-x","+y","-y"),2)
            assert Counter(r["key"] for r in cases) == Counter(DIRECTIONS) + Counter(AQ=2, DE=2)
            assert {r["seed"] for r in cases} == set(range(100, 106))
            for key in ("AQ", "DE"):
                assert {100, 103} <= {r["seed"] for r in cases if r["key"] == key}


def test_sampling_uses_seed_and_named_development_inputs():
    src = development()
    mixed = [dict(src[0], robust={"mode": "binary"}), *reversed(src)]
    first = schedule(SEEDS[0], True)
    assert first == schedule(SEEDS[0], True, mixed)
    other = schedule(SEEDS[1], True)
    assert [c["key"] for c in first] != [c["key"] for c in other]
    assert [c["train_budget"] for c in first] == [c["train_budget"] for c in other]
    for block in (0, 1):
        def counts(plan):
            return Counter((c["robust"]["explore"],
                            c["robust"]["occurrence"] if c["robust"]["explore"] != 4 else 0,
                            c["n"]) for c in plan if c["train_block"] == block and not c["train_reserve"])
        assert counts(first) == counts(other)
    with pytest.raises(ValueError):
        schedule(SEEDS[0], True, src[:-1] + [src[0]])
    with pytest.raises(ValueError):
        schedule(SEEDS[0], True, src[:-1] + [dict(src[-1], split="other")])
    with pytest.raises(ValueError):
        schedule(SEEDS[0], False, [dict(src[0], arm_certificate={"accepted": False}), *src[1:]])
    with patch.object(Path, "read_text") as read:
        with pytest.raises(ValueError):
            contextual(Path("."), 0, True, INITIAL)
        with pytest.raises(ValueError):
            contextual(Path("."), SEEDS[0], False, "")
        read.assert_not_called()


@pytest.mark.parametrize("seed", SEEDS)
def test_window_and_landing_balance_are_independent_of_a_usable_basis(seed):
    rows = schedule(seed, True)
    for reserve in (False, True):
        pairs = [r for r in rows if r["train_reserve"] == reserve and r["robust"]["sign"] == 1]
        for ch in (1, 2):
            windows = defaultdict(list)
            for row in pairs:
                spec = row["robust"]
                if spec["explore"] != ch or not spec["occurrence"]:
                    continue
                a, b = spec["window"]
                assert b == a+48
                windows[row["key"]].append((0, 112, row["n"]-48).index(a))
            assert Counter(i for bands in windows.values() for i in bands) == {0: 4, 1: 4, 2: 4}
            assert all(sorted(windows[key]) == [0, 1, 2] for key in ("AQ", "DE"))
            for key, mirror in (("WQ", "WE"), ("SQ", "SE"), ("AE", "DQ")):
                assert windows[key] != windows[mirror]
        swing = [r for r in pairs if r["robust"]["explore"] == 4]
        assert Counter(r["robust"]["occurrence"] for r in swing) == dict.fromkeys(range(4), 3)
        assert {(r["key"], r["seed"], r["robust"]["occurrence"]) for r in swing
                if r["key"] in ("AQ", "DE") and r["seed"] in (100, 103)} == {
            (key, anchor, slot) for key in ("AQ", "DE") for anchor, slot in ((100, 1), (103, 3))}
