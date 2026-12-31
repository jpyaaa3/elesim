"""Exercise the real points writer with synthetic tapes and a canned optimizer."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_points as points
from workbench.research.experiments import go2_teacher96_worker as worker

ROOT = Path(__file__).resolve().parents[4]
INVENTORY = ROOT/"workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv"


@pytest.fixture
def capture(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT/"payload/runtime/docker/sim/app"))
    from workbench.research.experiments import go2_teacher96_solver as solver
    # The canned writer uses the imported optimizer's identity. Production
    # result validation still requires the original pinned XLA revision.
    monkeypatch.setattr(points.forces, "COST_REVISION", solver._digest(solver.pympc_jax.__file__))

    class Tape:
        def __init__(self, base, rec):
            self.rank = int(rec["rank"])
            self.event = int(rec["tick"])
            n = self.event+1
            self.fb = np.zeros((n, 52))
            self.fb[:, 12:16] = 49.
            self.phase = np.full(n, "walk", dtype="U16")
            self.phase[-1] = rec["controller_phase"]
            self.mu = np.full((n, 4), .8)
            if self.rank == 2:  # odd origin with one support, earlier decision valid
                self.fb[-1, 13:16] = 0.
            if self.rank == 3:  # no same or preceding authority
                self.fb[-50:, 13:16] = 0.
            self.active, self.ramp = solver.support_trace(self.fb, self.phase)

        def sample(self, k):
            sample = SimpleNamespace(
                contacts=np.repeat(self.active[k, :, None], 12, axis=1).astype(float),
                support_loads=self.ramp[k], com_position=np.zeros(3), com_velocity=np.zeros(3),
                inertia_body=np.eye(3), mass_kg=20., angular_velocity_body=np.zeros(3),
                rpy=np.zeros(3), desired_com_position=np.zeros(3), desired_com_velocity=np.zeros(3),
                desired_rpy=np.zeros(3), desired_angular_velocity_body=np.zeros(3),
                hip_offsets_com_body=np.zeros((4, 3)), feet_world=np.tile([0., 0., -.3], (4, 1)),
                support_torque_maps=np.zeros((12, 4, 6, 3)), support_torque_offsets=np.zeros((12, 4, 6)),
                support_torque_limits=np.full((12, 4, 6), 20.))
            return sample, self.rank == 7 and k == self.event

    original = solver.evaluate

    def evaluate(tape, k, queries):
        d = original(tape, k, ())
        if not queries or d["status"][0] != "packets_only":
            return d
        d["valid"][:] = True
        d["status"][:] = "finite"
        d["finite_fraction"][0, :2] = .25
        d["finite_fraction"][1] = .5
        for j in range(2):
            force = d["forces"][j]
            force[:] = 0.
            force[..., 2] = d["contacts"]*(45.+4*j)
            # Horizontal box satisfied, Euclidean cone exceeded on budget 0.
            if not j:
                force[0, 0, :2] = 21.
            d["first"][j] = force[0]
            d["cone_excess_n"][j] = np.max(np.linalg.norm(force[..., :2], axis=-1)-.55*force[..., 2])
        d["cost"][:] = points.forces.rescore({k: np.asarray(v)[None] for k, v in d.items()})[0]
        return d

    monkeypatch.setattr(solver, "Tape", Tape)
    monkeypatch.setattr(solver, "evaluate", evaluate)
    monkeypatch.setattr(solver, "make_queries", lambda _: (["fixture"], dict(jax="fixture", device_kind="host")))

    def create(name, ranks="1,2,3,5,7"):
        folder = tmp_path/name
        folder.mkdir()
        worker.points(["--base", str(tmp_path), "--inventory", str(INVENTORY), "--out", str(folder),
                       "--ranks", ranks])
        return folder

    return create


def _modify(folder, key, value):
    path = folder/"points-002.npz"
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    receipt = json.loads((folder/"receipt.json").read_text())
    meta, entry = json.loads(str(d["metadata"])), receipt["results"][0]
    if key in meta:
        meta[key] = entry[key] = value
        d["metadata"] = json.dumps(meta)
    else:
        d[key].flat[0] = value
    np.savez_compressed(path, **d)
    entry["sha256"] = sha256(path.read_bytes()).hexdigest()
    (folder/"receipt.json").write_text(json.dumps(receipt))


def test_odd_origin_is_not_replaced_and_same_tick_stored_only_once(capture):
    summary, rows, files = points.analyze(".", [capture("primary")], INVENTORY)
    assert len(rows) == 96 and len(files) == summary["collected"] == 5
    assert summary["decision_kinds"] == dict(preceding=3, unavailable=1, same=1, missing=91)
    assert summary["event"]["queries"] == 5 and summary["decision"]["queries"] == 4
    assert summary["shared_event_decision_states"] == 1 and summary["unique_states"] == 8
    assert summary["event"]["paired"] == 2 and summary["decision"]["paired"] == 4
    assert summary["event"]["low_first_cone_n_exceeded"] == 2
    assert summary["event"]["high_first_cone_n_exceeded"] == 0
    assert summary["unique_cost_audit"]["plans"] == 10
    assert rows[0]["event_odd"] and rows[0]["event_paired"] and not rows[0]["event_eligible"]
    assert rows[1]["event_tick"] == 501 and rows[1]["decision_tick"] == 500
    assert rows[1]["event_low_status"] == "insufficient_support" and rows[1]["decision_paired"]
    assert rows[2]["decision_tick"] is None and not rows[2]["event_paired"]
    assert rows[4]["decision_tick"] == rows[4]["event_tick"] and rows[4]["event_eligible"]
    assert rows[6]["event_low_status"] == "overspeed" and rows[6]["lag_ticks"] == 2
    assert not summary["applied"] and summary["training_labels"] == 0


def test_cli_keeps_96_rows_and_repeated_inputs_are_counted_once(capture, tmp_path):
    folder, duplicate = capture("primary", "2"), capture("copy", "2")
    out = tmp_path/"report"
    args = ["--base", ".", "--inventory", str(INVENTORY), "--results", str(folder),
            "--results", str(duplicate), "--out", str(out)]
    points.main(args)
    with (out/"points.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    s = json.loads((out/"summary.json").read_text())
    assert len(rows) == 96 and rows[0]["decision_kind"] == "missing"
    assert rows[1]["event_paired"] == "False" and rows[1]["decision_paired"] == "True"
    assert s["repeated_rank_files"] == 1 and s["repeated_packets"] == 2
    assert s["decision"]["queries"] == 1 and s["event"]["insufficient_support"] == 1
    assert (out/"report.md").is_file()
    with pytest.raises(SystemExit):
        points.main(args)
    with pytest.raises(ValueError, match="duplicate result"):
        points.analyze(".", [folder, folder], INVENTORY)


@pytest.mark.parametrize("key,value,error", [
    ("decision", 498, "clock"), ("eligible", True, "clock"), ("tick", 500, "clock"),
    ("source", "0"*64, "source"), ("optimizer_sha256", "1"*64, "scorer"),
    ("contacts", 0., "contacts"), ("loads", .1, "loads"), ("rpy", .1, "rpy"),
    ("key", 99, "key"), ("status", "finite", "validity")])
def test_wrong_state_or_eligibility_cannot_pass_with_a_fresh_receipt(capture, key, value, error):
    folder = capture("bad", "2")
    _modify(folder, key, value)
    with pytest.raises(ValueError, match=error):
        points.analyze(".", [folder], INVENTORY)


def test_independent_replay_catches_cost_or_cone_corruption(capture):
    for name, field in (("cost", "cost"), ("cone", "cone_excess_n"), ("first", "first")):
        folder = capture(name, "2")
        path = folder/"points-002.npz"
        with np.load(path, allow_pickle=False) as z:
            d = dict(z)
        d[field][1, 0] = 500.
        np.savez_compressed(path, **d)
        receipt = json.loads((folder/"receipt.json").read_text())
        receipt["results"][0]["sha256"] = sha256(path.read_bytes()).hexdigest()
        (folder/"receipt.json").write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="cost|cone|solution"):
            points.analyze(".", [folder], INVENTORY)


def test_missing_and_modified_evidence_not_accepted(capture):
    folder = capture("bad", "2")
    path = folder/"points-002.npz"
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="hash"):
        points.analyze(".", [folder], INVENTORY)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        points.analyze(".", [folder], INVENTORY)
