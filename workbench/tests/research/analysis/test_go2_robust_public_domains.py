"""Public development comparisons must preserve the full physical registration."""
from copy import deepcopy

from workbench.research.analysis.go2_robust_public_domains import expand


def test_control_masks_without_replacing_the_actor_or_the_physics():
    actors = {a: dict(mode="context", sha256=h*64) for a, h in (("dr","a"), ("nominal","b"))}
    cases = [dict(name=f"case-{i}", robust={"mode":"zero"}, events=[{"tick": i+30}],
                  physical={"com_mm":[0., -7.68]}, n=364+i) for i in range(7)]
    originals = deepcopy(cases)
    rows = expand(cases, actors)
    assert cases == originals and len(rows) == 3*len(cases)
    orders = set()
    for i, c in enumerate(cases):
        group = rows[3*i:3*i+3]
        labels = tuple(t["name"].split("--")[-1] for t in group)
        orders.add(labels)
        assert set(labels) == {"off", "dr", "nominal"}
        for row, label in zip(group, labels, strict=True):
            expected = dict(c, name=c["name"]+"--"+label, command_history=True,
                            guarded_landing=True, robust=actors["nominal" if label=="nominal" else "dr"])
            if label == "off":
                expected["ablate"] = "off"
            assert row == expected
    assert len(orders) == 6


def test_training_support_uses_same_controller_for_all_three_arms():
    actors = {k: dict(mode="context", sha256=k*64) for k in ("dr", "nominal")}
    case = dict(name="public", path="D2", event_stop={"mode": "transfer"},
                joint_response={"variable": True}, robust={"mode": "zero"},
                physical={"delay_ticks": 1}, events=[{"type": "boundary"}])
    before = deepcopy(case)
    rows = expand([case], actors, training_support=True)
    assert case == before
    assert len(rows) == 3
    for row in rows:
        assert row["guarded_landing"] and row["command_history"]
        assert row["impact_decay"] and row["mirror_slow"]
        assert row["joint_response"] == dict(variable=True, reverse_pivot="history")
        assert row["events"] == before["events"] and row["physical"] == before["physical"]
    assert rows[0]["ablate"] == "off" and rows[0]["robust"] == rows[1]["robust"]
