"""Read-only preflight for the Go2 compound-command experiment. No simulator or updates."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "workbench/evidence/generated"
MODEL = ROOT / "payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/diagonal_cts.pt"


def audit_archive(folder, report, directions):
    with (DATA / folder / report).open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r.get("group", "after") == "after"]
    keys = {(r["key"], int(r["seed"])) for r in rows}
    assert len(keys) == len(rows)
    assert keys == {(k, s) for k in directions for s in range(1214001, 1214006)}
    print(folder, "pass / stand / completed tracking windows / median linear % / median yaw %")
    for key in directions:
        cases = [r for r in rows if r["key"] == key]
        ratios = []
        for case in cases:
            path = DATA / folder / "results" / f"{key}-{case['seed']}.npz"
            with np.load(path, allow_pickle=False) as a:
                r, cmd, stages = a["rows"], a["cmd"], a["stages"]
                assert int(a["seed"]) == int(case["seed"])
                assert np.array_equal(r[:, 0], np.arange(len(r))) and np.isfinite(r).all()
                assert not ({"q", "dq", "action", "tau", "history", "joint_target"} & set(a.files))
                axis = int(cmd[1] != 0)
                pair = None
                if len(r) > 350:
                    yaw = np.unwrap(np.deg2rad(r[150:351, 6]))
                    dx, dy = np.diff(r[150:351, 1:3], axis=0).T
                    angle = (yaw[1:] + yaw[:-1]) / 2
                    distance = (dy*np.cos(angle) - dx*np.sin(angle) if axis
                                else dx*np.cos(angle) + dy*np.sin(angle))
                    pair = (50 * distance.sum()/cmd[axis], 50 * (yaw[-1]-yaw[0])/cmd[2])
                    np.testing.assert_allclose(pair, [float(case[k]) for k in ("linear_pct", "yaw_pct")])
                    ratios.append(pair)
                else:
                    assert not case["linear_pct"] and not case["yaw_pct"]
                stand = np.flatnonzero((stages == "stand") & (r[:, 0] > 350))
                ready = len(stand) >= 50 and np.all(stages[stand[0]:] == "stand") and not str(a["fault"])
                passed = (pair is not None and ready and all(90 <= p <= 110 for p in pair)
                          and np.max(abs(r[:, 4:6])) <= 10 and not r[:, 7].any()
                          and not (a["steps"] >= 0).any())
                assert str(ready) == case["stand"] and str(passed) == case["passed"], path
        print(key, sum(r["passed"] == "True" for r in cases),
              sum(r["stand"] == "True" for r in cases), len(ratios),
              *(round(median(values), 2) for values in zip(*ratios)))


def check_actor():
    import torch
    from workbench.research.experiments.go2_cts_actor import CTSActor

    torch.set_num_threads(1)
    with np.load(DATA / "cts-clone-bLldAX5f/out/examples.npz", allow_pickle=False) as a:
        h = torch.from_numpy(a["history"]).reshape(-1, 5, 45)
        target = torch.from_numpy(a["original"]).reshape(-1, 12)
    model = CTSActor.from_export(MODEL).eval()
    exported = torch.jit.load(str(MODEL), map_location="cpu").eval()
    with torch.inference_mode():
        def predict(x):
            latent = exported.student_encoder(x.flatten(1))
            return exported.actor(torch.cat((latent, x[:, -1]), dim=-1))

        old = predict(h)
        clone = model(h, torch.zeros(len(h), 6))
        errors = [(x - target).abs().max().item() for x in (old, clone)]
        print("actor", sha256(MODEL.read_bytes()).hexdigest(), "examples", len(h), "max errors", errors)
        assert max(errors) < 1e-5
        for key, vx, vy in (("W", .8, 0), ("S", -.8, 0), ("A", 0, .35), ("D", 0, -.35)):
            x = h.clone()
            x[:, -1, 6:9] = torch.tensor([2*vx, 2*vy, .2])
            left = predict(x)
            x[:, -1, 8] = -.2
            diff = .25 * (left - predict(x))
            assert torch.isfinite(diff).all() and diff.abs().amax(dim=1).min() > 1e-6
            print(key, "yaw sign swap, joint target RMS difference (rad)", diff.square().mean().sqrt().item())


if __name__ == "__main__":
    audit_archive("go2-compound-gpu0-20261214", "metrics.csv", "WQ WE SQ SE AQ AE DQ DE".split())
    audit_archive("go2-turn-stop-20261214-b", "comparison.csv", "WQ WE SQ SE".split())
    check_actor()
