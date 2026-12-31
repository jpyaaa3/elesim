"""The live trial evaluator must see exactly the published sensor snapshots."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.tests.system.measure_slam_step import _WalkTruth, summarize


def _sample(t):
    return SimpleNamespace(capture_time_s=t, sim_time_s=t-1., sim_step=100, epoch=1,
                           root_pos=(0., 0., .3), root_quat_wxyz=(1., 0., 0., 0.),
                           robot_joint_positions=(.4,), arm_q=(0., 0., 0., 0.))


def _scan(seq=2, t=2.):
    return SimpleNamespace(seq=seq, ts=t, raw_time_s=t, source_id="sim", source_boot_id="boot",
                           body_from_lidar=np.eye(4), calibration_id="radar")


def test_failed_writes_do_not_create_ground_truth(tmp_path):
    truth = _WalkTruth("sim", "boot", ["joint"])
    truth.rendered(_sample(1.))
    truth.rendered(_sample(2.))
    truth.published(_scan())
    assert not list(tmp_path.iterdir())
    truth.save(tmp_path, [{"seq": 1, "ok": False}, {"seq": 2, "ok": True}])
    value = json.loads((tmp_path/"truth.json").read_text())
    assert value["robot_joint_names"] == ["joint"]
    assert [r["capture_time_s"] for r in value["samples"]] == [2.]


@pytest.mark.parametrize("change", [
    dict(source_id="foreign"), dict(source_boot_id="earlier"),
    dict(seq=2), dict(raw_time_s=2.), dict(ts=2.), dict(calibration_id="new"),
    dict(body_from_lidar=np.zeros((4, 4))),
])
def test_evaluator_rejects_mismatched_pairing(tmp_path, change):
    truth = _WalkTruth("sim", "boot", ["joint"])
    truth.rendered(_sample(2.))
    truth.published(_scan())
    truth.rendered(_sample(3.))
    second = _scan(3, 3.)
    vars(second).update(change)
    truth.published(second)
    with pytest.raises(AssertionError, match="ground truth"):
        truth.save(tmp_path, [{"seq": 2, "ok": True}])


def test_one_publish_per_snapshot(tmp_path):
    truth = _WalkTruth("sim", "boot", ["joint"])
    truth.rendered(_sample(2.))
    truth.published(_scan())
    truth.published(_scan(3, 3.))
    with pytest.raises(AssertionError, match="ground truth"):
        truth.save(tmp_path, [{"seq": 2, "ok": True}])


def test_walk_solve_is_summarized_only_on_solver_ticks():
    rows = [dict(phase="on", start_lag=0., late_at_end=0., work=5.) for _ in range(3)]
    rows[0].update(go2_pympc_solve=4.)
    rows[2].update(go2_pympc_solve=12., work=13.)
    result = summarize(rows, {"on": ({"t": 1.}, {"t": 1.03})})["on"]
    assert result["steps"] == 3
    assert result["ms"]["go2_pympc_solve"]["p50"] == 8.
    assert result["ms"]["work"]["over_10ms"] == 1


@pytest.mark.parametrize("override", [
    dict(steps=599), dict(fixed=False), dict(inspection_room=True),
    dict(rgb_only=True), dict(lidar_hz=4.9), dict(steps=800, lidar_hz=15.),
])
def test_straight_inspection_requires_room_depth_and_complete_capture_budget(override):
    from workbench.tests.system.measure_slam_step import _inspection_schedule

    args = SimpleNamespace(control="vent", fixed=True, steps=600, lidar_hz=15.,
                           inspection_room=False, rgb_only=False)
    assert _inspection_schedule(args)
    assert not _inspection_schedule(SimpleNamespace(control="walk"))
    with pytest.raises(ValueError):
        _inspection_schedule(SimpleNamespace(**{**vars(args), **override}))


def test_count_only_robot_to_imported_contact_pairs():
    from workbench.tests.system.measure_slam_step import _FixtureContacts

    rows = dict(geom_a=np.array([2, 8, 0, 4, 11]), geom_b=np.array([8, 4, 2, 3, 8]))
    collider = SimpleNamespace(get_contacts=lambda **flags: rows)
    solver = SimpleNamespace(n_envs=0, collider=collider)
    robot = SimpleNamespace(_solver=solver, geom_start=2, geom_end=5)
    room = SimpleNamespace(_solver=solver, geom_start=8, geom_end=11)
    app = SimpleNamespace(sim_scene=SimpleNamespace(mover=SimpleNamespace(entity=robot)),
                          imported_scene_entities={"room": room})
    contacts = _FixtureContacts(app)
    assert contacts.count() == 2
    rows["geom_b"] = np.array([1])
    with pytest.raises(ValueError):
        contacts.count()
    room.geom_end = room.geom_start
    with pytest.raises(ValueError):
        _FixtureContacts(app)


def test_collision_handle_is_required_for_textured_vent():
    from workbench.tests.system.measure_slam_step import _FixtureContacts, _inspection_schedule

    with pytest.raises(ValueError, match="vent"):
        _inspection_schedule(SimpleNamespace(control="walk", painted=True))
    solver = SimpleNamespace(n_envs=0)
    robot = SimpleNamespace(_solver=solver, geom_start=2, geom_end=5,
                            links=[SimpleNamespace(idx=1, name="FL_foot"),
                                   SimpleNamespace(idx=2, name="camera")])
    collision = SimpleNamespace(_solver=solver, geom_start=5, geom_end=8)
    scene = dict(environment_collision=collision, environment_visual=object())
    app = SimpleNamespace(sim_scene=SimpleNamespace(mover=SimpleNamespace(entity=robot)),
                          imported_scene_entities=scene)
    probe = _FixtureContacts(app)
    assert probe.fixture == (collision,)
    scene["environment_inspection"] = object()
    probe = _FixtureContacts(app)
    assert probe.fixture == (collision,)
    rows = dict(geom_a=np.array([3, 6, 2]), geom_b=np.array([5, 2, 7]),
                link_a=[1, 0, 2], link_b=[0, 1, 0],
                position=[[.19, .08, 0.], [.84, .16, 0.], [.19, .08, 0.]])
    solver.collider = SimpleNamespace(get_contacts=lambda **_: rows)
    assert probe.count() == 2
    assert [r["foot_floor"] for r in probe.details] == [True, False, False]
    rows["force"] = [[3., 4., 0.], [0., 0., -6.], [0., 0., 0.]]
    assert probe.count(terrain=True) == 2
    assert [r["force_norm"] for r in probe.details] == [5., 6., 0.]
    rows["force"][1][0] = np.nan
    with pytest.raises(ValueError, match="contact force"):
        probe.count(terrain=True)
    collision.geom_end = collision.geom_start
    with pytest.raises(ValueError, match="collision"):
        _FixtureContacts(app)


def test_opt_in_thread_usage_reports_cpu_and_faults():
    import resource
    from workbench.tests.system.measure_slam_step import _thread_usage

    if not hasattr(resource, "RUSAGE_THREAD"):
        pytest.skip("no thread accounting")
    before, after = _thread_usage(), _thread_usage()
    assert set(before) == {"user_ms", "kernel_ms", "minor", "major", "voluntary", "involuntary"}
    assert all(after[k] >= before[k] >= 0 for k in before)


@pytest.mark.parametrize(("inspection", "matched", "expected"), [
    (False, False, 30.), (False, True, 9.), (True, False, 9.), (True, True, 9.),
])
def test_virtual_wrist_rate_choice(inspection, matched, expected):
    from workbench.tests.system.measure_slam_step import _wrist_rate

    settings = SimpleNamespace(lidar_hz=9., match_wrist_rate=matched)
    assert _wrist_rate(settings, 30., inspection) == expected


@pytest.mark.parametrize("profile", [False, True])
def test_pacing_lag_uses_actual_wait_start_and_tail_until_next_start(monkeypatch, profile):
    from workbench.tests.system import measure_slam_step as step

    scene = SimpleNamespace(sim_step_count=1, _sim_wall_start_s=2., sim_time_s=lambda dt: dt)
    args = SimpleNamespace(profile_thread=profile, steps=1)
    timing = step._Timing(SimpleNamespace(sim_scene=scene), args, [None] * 4, SimpleNamespace(exitcode=None))
    timing.phase, timing.ticks, timing.deadline = "on", 1, 10.
    timing.stop = SimpleNamespace(set=lambda: None)
    timing.stamps["on"] = []
    timing.last = 2.0002
    timing.usage = {} if profile else None
    monkeypatch.setattr(timing, "_counters", lambda now: {})
    times = iter([2.0101, 2.0104])
    monkeypatch.setattr(step, "_thread_usage", lambda: {})
    monkeypatch.setattr(step, "time", SimpleNamespace(perf_counter=lambda: next(times), thread_time=lambda: 0.))
    timing.section("pacing", 2.005)
    timing.rows.append(timing.current)
    with pytest.raises(KeyboardInterrupt):
        timing.reset_loop()
    row = timing.rows[-1]
    assert row["late_before_pacing"] == pytest.approx(-5.)
    assert row["pacing"] == pytest.approx(5.1)
    assert row["interval"] == pytest.approx(10.2)
    assert timing.pacing_return is None
    if profile:
        assert row["late_after_pacing"] == pytest.approx(.1)
        assert row["pacing_to_next_start"] == pytest.approx(.3)
    else:
        assert "late_after_pacing" not in row and "pacing_to_next_start" not in row


def test_step_setup_includes_mapping_admission(monkeypatch):
    from workbench.tests.system import measure_slam_step as step

    scene = SimpleNamespace(sim_step_count=900, _sim_wall_start_s=1., sim_time_s=lambda dt: 900*dt,
                            go2=None)
    args = SimpleNamespace(profile_thread=True, steps=600)
    tracked = SimpleNamespace(is_set=lambda: True)
    timing = step._Timing(SimpleNamespace(sim_scene=scene), args, [None, None, tracked, None],
                          SimpleNamespace(exitcode=None))
    timing.phase, timing.ticks, timing.deadline = "admission", 100, 20.
    samples = iter([10., 10.0006])
    monkeypatch.setattr(step, "time", SimpleNamespace(perf_counter=lambda: next(samples),
                                                     thread_time=lambda: 1.))
    monkeypatch.setattr(step, "_thread_usage", lambda: {})
    monkeypatch.setattr(timing, "_counters", lambda now: {})
    timing.reset_loop()
    assert timing.current["phase"] == "on"
    assert timing.current["loop_setup"] == pytest.approx(.6)
    assert timing.last == 10.


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_contact_witness_preserves_scalar_edges_and_force_reduction(dtype):
    from workbench.tests.system.measure_slam_step import _FixtureContacts

    solver = SimpleNamespace(n_envs=0)
    robot = SimpleNamespace(_solver=solver, geom_start=2, geom_end=5,
                            links=[SimpleNamespace(idx=1, name="FL_foot")])
    collision = SimpleNamespace(_solver=solver, geom_start=5, geom_end=8)
    app = SimpleNamespace(sim_scene=SimpleNamespace(mover=SimpleNamespace(entity=robot)),
                          imported_scene_entities=dict(environment_collision=collision,
                                                       environment_visual=object()))
    probe = _FixtureContacts(app)
    points = np.array([[.6, 0., 0.], [0., -.6, 0.], [0., 0., .01], [.5, .5, -.009]], dtype=dtype)
    force = np.random.default_rng(68).normal(size=(4, 3)).astype(dtype)[::-1]
    rows = dict(geom_a=[3, 5, 3, 5], geom_b=[6, 3, 6, 3],
                link_a=[1, 0, 1, 0], link_b=[0, 1, 0, 1], position=points, force=force)
    expected = [bool(abs(x) < .60 and abs(y) < .60 and abs(z) < .01) for x, y, z in points]
    assert probe.count(terrain=True, raw=rows) == expected.count(False)
    assert [row["foot_floor"] for row in probe.details] == expected
    assert [row["force_norm"] for row in probe.details] == [float(np.linalg.norm(v)) for v in force]


def test_profile_calls_preserves_arguments_accumulates_and_restores(monkeypatch):
    import resource
    from workbench.tests.system import measure_slam_step as step

    stats = iter(SimpleNamespace(ru_nvcsw=i*3, ru_nivcsw=i) for i in range(4))
    clock = iter([1., 1.002, 2., 2.003])
    cpu = iter([.1, .101, .2, .202])
    target = SimpleNamespace(read=lambda x, *, offset: x + offset)
    original = target.read
    timing = step._Timing(SimpleNamespace(sim_scene=None), SimpleNamespace(), [None]*4, None)
    with monkeypatch.context() as ctx, timing.probes:
        ctx.setattr(step, "time", SimpleNamespace(perf_counter=lambda: next(clock),
                                                  thread_time=lambda: next(cpu)))
        ctx.setattr(resource, "getrusage", lambda who: next(stats))
        timing._profile_call(target, "read", "terrain")
        assert target.read(1, offset=2) == 3
        assert target.read(2, offset=3) == 5
    assert target.read is original
    assert timing.current["calls"]["terrain"] == pytest.approx(
        dict(count=2, wall_ms=5., cpu_ms=3., voluntary=6, involuntary=2))


@pytest.mark.parametrize("interrupted", [False, True])
def test_thread_accounting_closes_once_at_boundary_or_shutdown(monkeypatch, tmp_path, interrupted):
    from workbench.tests.system import measure_slam_step as step

    scene = SimpleNamespace(sim_step_count=1, _sim_wall_start_s=2., sim_time_s=lambda dt: dt)
    args = SimpleNamespace(profile_thread=True, steps=1, output=tmp_path)
    stop = SimpleNamespace(set=lambda: None)
    timing = step._Timing(SimpleNamespace(sim_scene=scene), args, [None, None, None, stop],
                          SimpleNamespace(exitcode=None))
    timing.phase, timing.ticks, timing.deadline = "on", 1, 10.
    timing.stamps["on"] = []
    timing.last, timing.started_cpu = 2., 1.
    timing.usage = {"voluntary": 3}
    wall = iter([2.0101, 2.0102, 2.0104])
    cpu, counts = iter([1.004]), iter([{"voluntary": 8}])
    monkeypatch.setattr(step, "time", SimpleNamespace(perf_counter=lambda: next(wall),
                                                     thread_time=lambda: next(cpu)))
    monkeypatch.setattr(step, "_thread_usage", lambda: next(counts))
    monkeypatch.setattr(timing, "_counters", lambda now: {})
    timing.section("pacing", 2.005)
    timing.report_if_due()
    if not interrupted:
        with pytest.raises(KeyboardInterrupt):
            timing.reset_loop()
    timing.close()
    row, = json.loads((tmp_path/"steps.json").read_text())["rows"]
    assert row["thread_cpu"] == pytest.approx(4.)
    assert row["usage"] == {"voluntary": 5}
    assert row["work"] == pytest.approx(5.1)
    if interrupted:
        assert "interval" not in row
    else:
        assert row["interval"] == pytest.approx(10.4)


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("ticks", [0, 1, 123456])
def test_wait_timestamps_have_one_simulation_deadline(monkeypatch, profile, ticks):
    from workbench.tests.system import measure_slam_step as step

    reads = []

    def sim_time(dt):
        reads.append(dt)
        return ticks * dt

    start = 3272039.980001
    scene = SimpleNamespace(sim_step_count=ticks, _sim_wall_start_s=start, sim_time_s=sim_time)
    args = SimpleNamespace(profile_thread=profile)
    timing = step._Timing(SimpleNamespace(sim_scene=scene), args, [None] * 4, None)
    deadline = start + ticks * .01
    timing.last = deadline - .0099
    timing.usage = {} if profile else None
    wait_start, wake, end = deadline - .0023, deadline + .00015, deadline + .00018
    times = iter((wake, end))
    monkeypatch.setattr(step, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    timing.section("pacing", wait_start)
    timing.report_if_due()
    row, = timing.rows
    assert reads == ([.01] if ticks else [])
    assert row["work"] == pytest.approx((end-timing.last-(wake-wait_start))*1000.)
    for name, stamp in (("late_before_pacing", wait_start), ("late_after_pacing", wake),
                        ("late_at_end", end)):
        if name == "late_after_pacing" and not profile:
            assert name not in row
            continue
        expected = (stamp-start-ticks*.01)*1000. if ticks else 0.
        assert row[name] == pytest.approx(expected, abs=1e-8)
