"""No DDS, leases or graphics on the sensor process in the SLAM rendering trial."""
import json
import multiprocessing
import time

import pytest

from workbench.tests.system import slam_step_panel as probe


_SOURCE, _BOOT = "sim_slam_step_test", "boot-test"


def _sample(i, **changes):
    x = i*.1
    return dict(source=_SOURCE, boot=_BOOT, mode="lidar", modes=["lidar"],
                phase="tracking", age_s=.08, heading_reference="initial_body", level="unverified",
                frames=i, revision=i, pose=[x, .05, 0., .04],
                points=[[j/20, y, .2, 133, 156, 175] for j in range(-20, 21) for y in (-.5, .5)],
                path=[[0., 0., 0.], [x/2, .01, 0.], [x, .05, 0.]]) | changes


def test_bounded_copy_latest_only_and_no_wait(monkeypatch):
    ctx = multiprocessing.get_context("spawn")
    feed = probe._Feed(ctx, _SOURCE, _BOOT)
    now = 1.
    monkeypatch.setattr(probe.time, "perf_counter", lambda: now)
    assert feed.latest(0) is None
    with feed._lock:
        assert not feed.submit(_sample(1))
        assert feed.latest(0) is None
    assert not feed.submit(_sample(1, points=[]))
    assert feed.submit(_sample(1))
    assert not feed.submit(_sample(2))
    now += .11
    newest = _sample(3)
    assert feed.submit(newest)
    newest["points"].clear()
    assert feed.latest(0) == (2, now, _sample(3))
    assert feed.latest(2) is None
    now += .11
    for invalid in (_sample(4, points=_sample(3)["points"]*30),
                    _sample(4, path=[[0., 0., 0.]]*513), _sample(4, mode="stereo"),
                    _sample(4, reason="x"*(256 << 10)), _sample(4, age_s=float("nan"))):
        with pytest.raises(ValueError):
            feed.submit(invalid)
    assert feed.latest(2) is None


def test_identity_is_checked_on_both_sides_even_during_throttle():
    feed = probe._Feed(multiprocessing.get_context("spawn"), _SOURCE, _BOOT)
    assert feed.submit(_sample(1))
    for wrong in ({"source": "robot"}, {"boot": "other"}):
        with pytest.raises(ValueError, match="source or boot"):
            feed.submit(_sample(2, **wrong))
    feed.boot = "other"
    with pytest.raises(ValueError, match="source or boot"):
        feed.latest(0)


def test_summary_requires_live_draws_and_new_revisions_in_measured_window():
    valid = dict(source=_SOURCE, boot=_BOOT, t=1., phase="tracking", revision=1, stale=False,
                 points=42, path_edges=4, path_pixels=3, arrow_pixels=85)
    report = dict(scope="rendering-only", completed=True, capped=False, renderer="test",
                  source=_SOURCE, boot=_BOOT, draws=[valid, dict(valid, revision=2)])
    stamps = {"on": [{"t": 1.}, {"t": 2.}]}
    assert probe._summary(report, stamps)["revisions"] == 2
    for change in (dict(t=2.), dict(t=.9), dict(phase="lost"), dict(revision=1), dict(stale=True),
                   dict(points=0), dict(path_edges=0), dict(arrow_pixels=0)):
        report["draws"][1] = dict(valid, revision=2) | change
        with pytest.raises(AssertionError, match="live map"):
            probe._summary(report, stamps)
    report["draws"][1] = dict(valid, boot="other", revision=2)
    with pytest.raises(RuntimeError, match="mismatched"):
        probe._summary(report, stamps)


def _produce(feed):
    for i in range(3, 9):
        feed.submit(_sample(i, phase="lost" if i == 5 else "tracking"))
        time.sleep(.13)


def test_spawned_egl_slam_tab_pngs_from_independent_observer(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("imgui")
    pytest.importorskip("OpenGL")
    pytest.importorskip("glfw")
    pytest.importorskip("elesim_ui")
    monkeypatch.setenv("__EGL_VENDOR_LIBRARY_FILENAMES", "/unused/sim-only.json")
    ctx = multiprocessing.get_context("spawn")
    with probe.Panel(ctx, tmp_path, _SOURCE, _BOOT) as panel:
        start = time.perf_counter()
        producer = ctx.Process(target=_produce, args=(panel.feed,))
        producer.start()
        try:
            producer.join(10.)
            assert producer.exitcode == 0
        finally:
            if producer.is_alive():
                producer.terminate()
                producer.join(2.)
        summary = panel.report({"on": [dict(t=start), dict(t=time.perf_counter())]})
    assert panel.child.exitcode == 0
    assert summary["scope"] == "rendering-only" and summary["visible_paths"] > 0
    report = json.loads((tmp_path/summary["report"]).read_text())
    assert report["renderer"] and report["completed"]
    draws = report["draws"]
    assert 2 <= len(draws) <= 6
    for row in draws:
        assert row["sample_t"] <= row["t"]
        assert (row["source"], row["boot"]) == (_SOURCE, _BOOT)
        assert row["arrow_pixels"] and row["path_edges"] == 2
        assert row["stale"] == (row["phase"] == "lost")
        image = cv2.imread(str(tmp_path/"panel"/row["file"]))
        assert image.shape == (832, 576, 3)
        assert cv2.countNonZero(cv2.inRange(image, (48, 188, 247), (64, 204, 255))) > 0
    with pytest.raises(FileExistsError):
        with probe.Panel(ctx, tmp_path, _SOURCE, _BOOT):
            pass
