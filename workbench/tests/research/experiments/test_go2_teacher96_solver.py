"""Teacher96 packet physics, causal clocks and paired XLA diagnostics."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_teacher96_solver as teacher


def test_inventory_selects_pinned_ranks_and_fails_closed(tmp_path):
    source = (Path(__file__).resolve().parents[3] / "evidence/curated/planning"
              / "go2_wrench_map/teacher96_inventory.csv")
    records = teacher.inventory(source, "5,2,24")
    assert [r["rank"] for r in records] == ["5", "2", "24"]
    with pytest.raises(ValueError, match="distinct ranks"):
        teacher.inventory(source, "2,2")
    altered = tmp_path / "altered.csv"
    altered.write_bytes(source.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="inventory"):
        teacher.inventory(altered)
    with pytest.raises(ValueError, match="outside public"):
        teacher.Tape(tmp_path, dict(relative_to_bound320=str(source)))


def test_two_ticks_place_leg_and_ramp_are_causal():
    fb = np.zeros((14, 52))
    fb[:, 12:16] = 60.
    phase = np.full(len(fb), "walk", dtype="<U10")
    phase[6] = "place_FL"
    fb[2, 43+2] = .031
    fb[3, 14] = 5.
    active, ramp = teacher.support_trace(fb, phase)
    assert not active[0].any() and active[1].all()
    assert not active[2, 1] and not active[3:5, 2].any()
    assert (active[6] == [False, True, True, True]).all()
    np.testing.assert_allclose(ramp[:, 0], np.r_[0., np.arange(1, 6)/6., 0., np.arange(1, 7)/6., 1.])
    # Reconstructing each prefix independently must give the same masks.
    for end in range(1, len(fb)):
        mask, load = teacher.support_trace(fb[:end], phase[:end])
        np.testing.assert_array_equal(mask, active[:end])
        np.testing.assert_array_equal(load, ramp[:end])


def test_replan_catches_transient_odd_change_and_resets_clock():
    fb = np.zeros((30, 52))
    active = np.ones((30, 4), bool)
    phase = np.full(30, "walk", dtype="<U10")
    phase[5] = "transfer"  # Gone again at the next even tick.
    active[15, 0] = False
    fb[21:, 0] = .8
    assert list(teacher.replan_ticks(fb, phase, active, 2, 30)) == [2, 6, 14, 16, 22]
    with pytest.raises(ValueError, match="clock"):
        list(teacher.replan_ticks(fb, phase, active, 3, 30))


def test_composite_preserves_body_inertia_under_rotation_and_translation():
    mass = np.array([3., 1.])
    xyz = np.array([[0., 0., 0.], [1., 0., 0.]])
    centers = np.array([[0., 0., 0.], [1., 0., 0.]])
    tensors = np.stack([np.eye(3), np.eye(3)])
    rot = Rotation.from_euler("xyz", [.5, -.3, 1.2]).as_matrix()
    com, inertia = teacher.composite(xyz @ rot.T + 3., np.stack([rot]*2), centers, tensors, mass)
    np.testing.assert_allclose(com, rot @ [.5, 0., 0.]+3.)
    np.testing.assert_allclose(inertia, np.diag([2., 5., 5.]), atol=1.e-12)


def test_motor_world_axes_and_joint_major_speed_derating():
    xyz, feet = np.zeros((12, 3)), np.tile([0., 0., -.3], (4, 1))
    joints = (np.arange(12).reshape(4, 3), np.tile(np.eye(3), (4, 1, 1)),
              np.full((4, 3), 20.), np.full((4, 3), 30.))
    dq = np.zeros(12)
    dq[6] = 15.  # RL thigh
    args = (joints, xyz, np.tile(np.eye(3), (12, 1, 1)), feet, dq, np.ones(4, bool))
    (maps, offsets, limits), overspeed = teacher.motor_maps(*args)
    assert not overspeed
    np.testing.assert_allclose(maps[0, 2, 1], [.3, 0., 0.])
    assert offsets[0, 2, 1] == -7.5 and limits[0, 2, 1] == 9.
    assert limits[0, 1, 2] == 18.
    dq[6] = 30.
    assert teacher.motor_maps(*args)[1]


def _sample():
    z = np.zeros(3)
    com = np.array([0., 0., .3])
    feet = np.array([[.2, .1, .02], [.2, -.1, .02], [-.2, .1, .02], [-.2, -.1, .02]])
    h = teacher.H
    return teacher.PyMpcInput(
        com, z, z, z, feet, com, z, z, z, feet, np.ones((4, h)), 20., np.eye(3),
        simulation_time_s=.1, support_loads=np.ones(4),
        support_torque_maps=np.zeros((h, 4, 6, 3)), support_torque_offsets=np.zeros((h, 4, 6)),
        support_torque_limits=np.full((h, 4, 6), 20.))


def test_audit_separates_box_cone_motor_and_load():
    s = _sample()
    f = np.tile([5., 5., 10.], (teacher.H, 4, 1))
    loads = np.ones((teacher.H, 4))
    valid, excess = teacher.audit(s, f, loads)
    assert valid and excess > 0
    s.support_torque_maps[0, 2, 1, 2] = 3.
    assert not teacher.audit(s, f, loads)[0]
    loads[0, 2] = .5
    assert teacher.audit(s, f, loads)[0]
    s.contacts[1, -1] = 0.
    assert not teacher.audit(s, f, loads)[0]


def test_actual_xla_optimizer_cpu_smoke(monkeypatch):
    # No installation and no GPU when run as part of host tests.
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jax = pytest.importorskip("jax")
    device = jax.devices("cpu")[0]
    sample = _sample()
    queries = [teacher.Query(jax, device, 64, n) for n in (2, 3)]
    tape = SimpleNamespace(phase=["hold"], mu=[np.full(4, .7)], sample=lambda k: (sample, False))
    result = teacher.evaluate(tape, 0, queries)
    assert result["valid"].all()
    np.testing.assert_array_equal(result["first"], result["forces"][:, 0])
    assert np.isfinite(result["finite_fraction"]).sum(axis=1).tolist() == [2, 3]
    repeat = teacher.evaluate(tape, 0, queries)
    np.testing.assert_array_equal(repeat["forces"], result["forces"])
    sample.contacts[:] = 0
    skipped = teacher.evaluate(tape, 0, queries)
    assert (skipped["status"] == "insufficient_support").all() and not skipped["valid"].any()


def test_packets_only_cli_writes_atomic_derived_file_and_refuses_replace(tmp_path, monkeypatch):
    sample = _sample()
    tape = SimpleNamespace(phase=np.array(["hold"]*6), mu=np.full((6, 4), .7),
                           active=np.ones((6, 4), bool), fb=np.zeros((6, 52)),
                           sample=lambda k: (sample, False))
    record = dict(rank="5", sha256="x", local_begin="0", local_end_exclusive="6")
    monkeypatch.setattr(teacher, "inventory", lambda *args: [record])
    monkeypatch.setattr(teacher, "Tape", lambda *args: tape)
    monkeypatch.setattr(teacher, "make_queries", lambda *args: pytest.fail("JAX requested"))
    args = ["--base", str(tmp_path), "--inventory", "unused", "--output", str(tmp_path),
            "--packets-only", "--limit-queries", "1"]
    teacher.main(args)
    with np.load(tmp_path/"rank-005.npz", allow_pickle=False) as z:
        assert z["forces"].shape == (1, 2, 12, 4, 3)
        assert np.isnan(z["first"]).all()
        assert (z["status"] == "packets_only").all() and not z["valid"].any()
        assert not json.loads(str(z["metadata"]))["applied"]
    with pytest.raises(SystemExit):
        teacher.main(args)
