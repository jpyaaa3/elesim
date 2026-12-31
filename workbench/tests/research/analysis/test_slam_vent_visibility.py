"""Geometric checks for the independent fixed-base duct evaluator."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from elesim_pilot.slam.export import InspectionMesh, export_environment
from workbench.research.analysis import slam_vent_visibility as vent


@pytest.mark.parametrize("low, floor, area_m2", [
    (vent._LOW, .29, 1.9718), (vent._RAISED, .36, 1.766),
])
def test_geometric_shadow_matches_analytical_floor_side_and_cap_areas(low, floor, area_m2):
    points, labels = vent._reference(low)
    hidden = vent._hidden(points, low)
    assert np.all(points[labels == "floor", 2] == floor)
    assert hidden[labels == "floor"].all()
    assert not hidden[labels == "ceiling"].any()
    # The lower lip casts a wedge on both vertical walls plus a band on
    # the cap. This area does not depend on a single measured laser beam.
    slope = (floor - .273175) / (.84 - .28945)
    area = 1.30 * .34 + slope * (1.30**2 + .34*1.30)
    assert hidden.sum() * vent._STEP**2 == pytest.approx(area, abs=.0002)
    assert len(points) * vent._STEP**2 == pytest.approx(area_m2)
    z = floor + slope * 1.30
    assert vent._hidden(np.array([[2.14, 0., z-.001], [2.14, 0., z+.001]]), low).tolist() == [True, False]


def test_exact_coverage_handles_large_faces_edges_and_corners():
    triangles = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
    probes = np.array([[.25, .25, .049], [.8, .6, .051], [.7, -.04, 0.],
                       [-.04, -.04, 0.], [1.03, 1.03, 0.], [1.04, 1.04, 0.], [7., 7., 1.]])
    expected = [True, False, True, False, True, False, False]
    assert vent._covered(probes, triangles).tolist() == expected
    assert vent._covered(probes, triangles[:, ::-1]).tolist() == expected
    assert not vent._covered(probes, triangles[:0]).any()
    rng = np.random.default_rng(56)
    random_faces = rng.normal(0., .2, size=(40, 3, 3))
    points = rng.normal(0., .2, size=(80, 3))
    exhaustive = vent._close(np.repeat(points, len(random_faces), axis=0),
                             np.tile(random_faces, (len(points), 1, 1))).reshape(len(points), -1)
    np.testing.assert_array_equal(vent._covered(points, random_faces), exhaustive.any(axis=1))


def test_area_weighted_precision_does_not_count_faces_as_equal_votes():
    floor = np.array([[1., -.10, .29], [1.2, -.10, .29], [1., .10, .29]])
    fleck = (floor - floor[0]) * .1 + [1., 0., .5]
    triangles = np.stack([floor, fleck])
    result = vent._precision(triangles, np.array([False, True]))
    assert result["faces"] == 2 and result["p95_m"] == pytest.approx(0.)
    assert result["hidden_hit_fraction"] == pytest.approx(100/101)
    assert result["hidden_hit_area_m2"] == pytest.approx(.02)
    assert result["observed_hidden_hit_area_m2"] == 0.
    assert vent._precision(triangles[:0], np.empty(0, bool))["p95_m"] is None
    # There is no front wall across the aperture.
    _, distance = vent._nearest_wall(np.array([[.84, 0., .475]]))
    assert distance[0] == pytest.approx(.17)


def _write(path, info):
    path.write_text(json.dumps(info))


def _pair(root, *, inspection=True, motion=0., height=.37, yaw=False, origin_error=0.):
    # A single ceiling triangle and one floor triangle are enough to
    # distinguish aperture coverage from unrelated room geometry.
    transform = np.eye(4)
    transform[2, 3] = .32
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = motion
    if yaw:
        poses[1, :2, :2] = [[0., -1.], [1., 0.]]
    times = np.array([1., 1.1])
    vertices = np.array([[1., -.1, .34], [1.2, -.1, .34], [1., .1, .34]])
    faces = np.array([[0, 1, 2]])
    uv = np.array([[[.1, .1], [.8, .1], [.8, .9]]])
    atlas = np.full((16, 16, 3), [10, 80, 90], np.uint8)
    digest = "b"*64
    alignment = "operator-xyz-yaw-unverified"
    summary = dict(original=digest, world_from_map=transform.tolist(), alignment=alignment,
                   icp_points=3072, inspection=dict(faces=int(inspection)))
    map_dir = root/"full/map"
    map_dir.mkdir(parents=True)
    seq = np.array([2**63+10, 2**63+13], np.uint64)
    np.savez(map_dir/"estimate.npz", bodies=poses, points=vertices, seq=seq)
    origins = np.tile([.28945, 0., -.046825], (3, 1))
    origins[-1] = poses[1, :3, :3] @ origins[-1] + poses[1, :3, 3]
    origins[-1, 2] += origin_error
    np.savez(map_dir/"rays.npz", origins=origins, timestamps=times)
    _write(map_dir/"report.json", dict(sensor_digest=digest))
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in map_dir.iterdir()}
    provenance = dict(mode="rgbd", sensor_digest=digest, report_sha256=hashes["report.json"],
                      rays_sha256=hashes["rays.npz"], estimate_sha256=hashes["estimate.npz"])
    extra = InspectionMesh(vertices - [0., 0., height], faces, atlas, uv, np.array([True]), provenance)
    for key in ("full", "blind"):
        env = root/key/"environment"
        manifest = export_environment(env/"bundle", vertices, faces, atlas, uv, np.array([False]),
                                      world_from_map=transform, trajectory=poses, timestamps=times,
                                      calibration_id="vent", sensor="lidar", alignment=alignment,
                                      inspection=extra if inspection and key == "full" else None)
        data = json.loads(manifest.read_text())
        info = dict(revision=sha256(manifest.read_bytes()).hexdigest(),
                    collision_sha256=data["files"]["collision"]["sha256"],
                    sensor_digest=digest if key == "full" else "a"*64)
        _write(env/"report.json", dict(info, input_sha256=hashes))
        summary[key] = info
    _write(root/"comparison.json", summary)


@pytest.mark.parametrize("inspection", [False, True])
@pytest.mark.parametrize("raised", [False, True])
def test_cli_pair_visibility_and_axial_profile(tmp_path, inspection, raised, capsys):
    pair, output = tmp_path/"pair", tmp_path/"score"
    height = .30 if raised else .37
    _pair(pair, inspection=inspection, height=height)
    args = ["--pair", str(pair), "--output", str(output)]
    if raised:
        args.append("--raised")
    vent.main(args)
    report = json.loads((output/"report.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert "drift" not in report and not (output/"drift.csv").exists()
    assert report["raised"] == raised
    assert report["aperture_m"] == dict(front=.84, cap=2.14, low_y=-.17, high_y=.17,
                                         low_z=.36 if raised else .29, high_z=.66,
                                         width=.34, height=height)
    if inspection:
        assert report["inspection"]["p95_m"] == pytest.approx(0.)
        assert report["inspection"]["hidden_hit_fraction"] == pytest.approx(1.)
    shadow = report["coverage"]["hidden"]
    assert shadow["samples"] == (31128 if raised else 20290)
    assert shadow["blind"]["samples"] == shadow["map_points"]["samples"] == 0
    assert (shadow["full"]["samples"] > 0) == inspection
    assert shadow["added"]["samples"] == shadow["full"]["samples"]
    assert report["coverage"]["hidden_floor_inset"]["area_m2"] == pytest.approx(.288)
    assert report["coverage"]["hidden_ceiling"]["full"]["fraction"] is None
    assert shadow["full"]["longest_any_m"] == pytest.approx(.30 if inspection else 0.)
    with (output/"profile.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 260 and sum(int(r["full"]) for r in rows) == shadow["full"]["samples"]
    with pytest.raises(FileExistsError):
        vent.main(args)
    with pytest.raises(ValueError, match="outside"):
        vent.main(["--pair", str(pair), "--output", str(pair/"result")])


def test_rejects_moving_reference_and_tampered_map(tmp_path):
    _pair(tmp_path, motion=.05)
    with pytest.raises(ValueError, match="fixed Go2"):
        vent.measure(tmp_path)
    (tmp_path/"full/map/estimate.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="map differs"):
        vent.measure(tmp_path)
    with pytest.raises(ValueError, match="map differs"):
        vent.measure(tmp_path, noisy=True)


@pytest.mark.parametrize("raised", [True, False])
def test_noisy_reports_each_capture_without_moving_the_reference(tmp_path, raised, capsys):
    pair, pristine, output = tmp_path/"pair", tmp_path/"pristine", tmp_path/"output"
    height = .30 if raised else .37
    _pair(pristine, height=height)
    _pair(pair, motion=.012, height=height)
    before = {p: sha256(p.read_bytes()).digest() for p in pair.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="fixed Go2"):
        vent.measure(pair, raised=raised)
    args = ["--pair", str(pair), "--output", str(output), "--noisy"]
    if raised:
        args.append("--raised")
    vent.main(args)
    report = json.loads((output/"report.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["noisy"] and not report["drift"]["strict_gate_passed"]
    # Only the estimated trajectory changed. The original cloud, geometry
    # and physical aperture must produce exactly the same scores.
    baseline, _ = vent.measure(pristine, raised=raised)
    for key in ("inspection", "coverage", "emitter_world_m", "aperture_m"):
        assert report[key] == baseline[key]
    assert report["max_estimated_origin_offset_m"] == pytest.approx(.012)
    metrics = report["drift"]
    assert metrics["tracked"] == 2 and metrics["body_over_grid"] == metrics["emitter_over_grid"] == 1
    assert metrics["emitter_offset_m"]["rmse"] == pytest.approx(.012/np.sqrt(2))
    assert metrics["emitter_offset_m"]["peak_seq"] == 2**63+13
    assert metrics["body_translation_m"]["p95"] == pytest.approx(.012*.95)
    assert metrics["body_rotation_deg"]["max"] == pytest.approx(0.)
    with (output/"drift.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["seq"]) for row in rows] == [2**63+10, 2**63+13]
    assert [float(row["timestamp_s"]) for row in rows] == [1., 1.1]
    assert float(rows[1]["elapsed_s"]) == pytest.approx(.1)
    assert float(rows[1]["estimated_x_m"]) == pytest.approx(.28945+.012)
    assert float(rows[1]["reference_z_m"]) == pytest.approx(.273175)
    assert float(rows[1]["delta_x_m"]) == pytest.approx(.012)
    assert before == {p: sha256(p.read_bytes()).digest() for p in pair.rglob("*") if p.is_file()}


def test_noisy_rotates_emitter_lever_and_keeps_frame_denominator(tmp_path):
    _pair(tmp_path, yaw=True)
    report, _ = vent.measure(tmp_path, noisy=True)
    drift = report["drift"]
    assert drift["tracked"] == 2
    assert drift["body_translation_m"]["max"] == 0.
    assert drift["body_rotation_deg"]["max"] == pytest.approx(90.)
    assert drift["emitter_offset_m"]["max"] == pytest.approx(.28945*np.sqrt(2))
    assert drift["emitter_offset_m"]["rmse"] == pytest.approx(.28945)
    assert not drift["strict_gate_passed"]


def test_noisy_retains_original_gate_status_and_input_validation(tmp_path):
    _pair(tmp_path/"small", motion=.002)
    score, _ = vent.measure(tmp_path/"small", noisy=True)
    assert score["drift"]["strict_gate_passed"]
    _pair(tmp_path/"invalid", motion=.02, origin_error=.01)
    with pytest.raises(ValueError, match="inconsistent with estimated"):
        vent.measure(tmp_path/"invalid", noisy=True)
    with pytest.raises(ValueError, match="frame IDs"):
        vent._drift(np.array([5, 5]), np.array([1., 1.1]), np.stack([np.eye(4)]*2),
                    np.zeros((2, 3)), np.eye(4))
