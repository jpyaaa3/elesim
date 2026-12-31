"""Offline review must preserve the map frame, classifications and original photos."""
import hashlib
import json
import sys

import cv2
import numpy as np
import pytest

from workbench.research.analysis import slam_inspection as review


def _session(tmp_path):
    result = tmp_path / "result"
    result.mkdir()
    inspection = tmp_path / "inspection"
    photos = inspection / "photos"
    photos.mkdir(parents=True)
    np.savez_compressed(result / "estimate.npz", points=[[3., 5., 1.], [3., 5., .9]], other=[1])
    transform = np.array([[0., -1., 0., 3.], [1., 0., 0., 4.],
                          [0., 0., 1., 1.], [0., 0., 0., 1.]])
    cameras = np.tile(np.eye(4), (2, 1, 1))
    cameras[:, :3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
    cameras[1, 0, 3] = .1
    data = dict(points=np.array([[1., 0., 0.], [1.5, .1, .1], [1.2, .1, .1]]),
                rgb=np.tile(np.array([255, 17, 34], dtype=np.uint8), (3, 1)),
                cameras=cameras, map_from_local=transform, seq=np.array([2, 18]),
                added=np.array([False, True, False]), support=np.array([2, 3, 1]))
    for seq in data["seq"]:
        image = np.zeros((24, 32, 3), np.uint8)
        image[:12] = [seq, 20, 190]
        image[12:] = [170, 180, seq]
        assert cv2.imwrite(str(photos / f"{seq}.png"), image)
    np.savez_compressed(inspection / "inspection.npz", **data)
    return result, inspection, data


def _contains(image, bgr):
    return np.any(np.all(image == bgr, axis=2))


def test_cli_transforms_once_retains_rgb_and_samples_recorded_frames(tmp_path, monkeypatch):
    result, inspection, _ = _session(tmp_path)
    data = review.Inspection.load(result, inspection)
    np.testing.assert_allclose(data.wrist[0], [3, 5, 1])
    np.testing.assert_allclose(data.cameras[1, :3, 3], [3, 4.1, 1])
    np.testing.assert_allclose(data.cameras[1, :3, 2], [0, 1, 0])
    output = tmp_path / "review.png"
    monkeypatch.setattr(sys, "argv", ["review", str(result), str(inspection), str(output)])
    review.main()
    page = cv2.imread(str(output))
    assert page.shape == (review.HEIGHT, review.WIDTH, 3)
    assert _contains(page[170:475, 910:], (34, 17, 255))
    for panel in (page[605:905, :900], page[605:905, 900:]):
        for color in (review.LIDAR, review.WRIST, review.ADDED):
            assert _contains(panel, color)
    for i, seq in enumerate((2, 18)):
        assert tuple(page[1050, 465+870*i]) == (seq, 20, 190)
        assert tuple(page[1230, 465+870*i]) == (170, 180, seq)
    with pytest.raises(FileExistsError):
        review.main()


def test_lidar_keeps_priority_where_points_project_to_same_pixel(tmp_path):
    result, inspection, _ = _session(tmp_path)
    data = review.Inspection.load(result, inspection)
    panel = np.zeros((301, 822, 3), np.uint8)
    review._overlap(panel, data, data.lidar, [0, 1], np.array([3., 5.]), 140.)
    assert tuple(panel[150, 411]) == review.LIDAR
    assert _contains(panel, review.ADDED)


def test_photos_only_has_no_accepted_overlay_even_with_vertical_camera(tmp_path):
    result, inspection, data = _session(tmp_path)
    data.update(points=np.empty((0, 3)), rgb=np.empty((0, 3), np.uint8),
                cameras=np.eye(4)[None], seq=np.array([18]), added=np.empty(0, bool))
    np.savez(inspection / "inspection.npz", **data)
    output = tmp_path / "photos.png"
    review.render(result, inspection, output)
    page = cv2.imread(str(output))
    assert not _contains(page[605:905], review.ADDED)
    assert tuple(page[1050, 900]) == (18, 20, 190)


@pytest.mark.parametrize("key,value", [
    ("points", np.array([[1., np.nan, 1.]])),
    ("points", np.array([[1e12, 2., 1.]])),
    ("points", np.arange(9)),
    ("rgb", np.zeros((3, 3), float)),
    ("added", np.array([1, 0, 1])),
    ("added", np.array([True])),
    ("map_from_local", np.diag([-1., 1., 1., 1.])),
    ("cameras", np.tile(np.ones((4, 4)), (2, 1, 1))),
    ("seq", np.array([0, 0])),
    ("seq", np.array([1, 0], dtype=np.uint32)),
    ("seq", np.array([1, 2], dtype=object)),
])
def test_reject_inconsistent_geometry_and_archive_fields(tmp_path, key, value):
    result, inspection, data = _session(tmp_path)
    data[key] = value
    np.savez(inspection / "inspection.npz", **data)
    with pytest.raises(ValueError):
        review.Inspection.load(result, inspection)


def test_reject_oversized_photo_before_decode(tmp_path, monkeypatch):
    result, inspection, _ = _session(tmp_path)
    photo = inspection / "photos/2.png"
    contents = bytearray(photo.read_bytes())
    contents[16:20] = (2**31).to_bytes(4, "big")
    photo.write_bytes(contents)
    monkeypatch.setattr(cv2, "imdecode", lambda *args: pytest.fail("unsafe decode"))
    with pytest.raises(ValueError, match="bounded"):
        review.render(result, inspection, tmp_path / "out.png")
    assert not (tmp_path / "out.png").exists()


def test_report_mode_and_parent_digest_prevent_mixing_different_maps(tmp_path):
    result, inspection, _ = _session(tmp_path)
    digest = hashlib.sha256((result / "estimate.npz").read_bytes()).hexdigest()
    report = dict(source="synthetic-duct", mode="stereo", parent_sha256={"estimate.npz": digest})
    (inspection / "report.json").write_text(json.dumps(report))
    assert review._label(result, inspection) == "SLAM    /    SYNTHETIC    /    STEREO"
    np.savez(result / "estimate.npz", points=[[0., 0., 0.]])
    with pytest.raises(ValueError, match="different parent"):
        review.render(result, inspection, tmp_path / "review.png")


def test_movie_frustum_reprojects_to_sensor_corners_in_each_rotated_pose(tmp_path):
    result, inspection, _ = _session(tmp_path)
    data = review.Inspection.load(result, inspection)
    matrix = np.array([[25., 0., 15.5], [0., 26., 11.5], [0., 0., 1.]])
    matrices = np.stack((matrix, matrix))
    corners = review._frusta(data.cameras, matrices, 32, 24)
    for pose, points in zip(data.cameras, corners):
        optical = (points - pose[:3, 3]) @ pose[:3, :3]
        np.testing.assert_allclose(optical[:, 2], .12)
        uv = optical @ matrix.T
        np.testing.assert_allclose(uv[:, :2]/uv[:, 2:], [[0, 0], [31, 0], [31, 23], [0, 23]], atol=1e-8)
    pages = list(review._movie_frames(data, inspection / "photos", "test", np.array([1., 1.25]), matrices))
    assert len(pages) == 2
    for page, seq in zip(pages, data.seq):
        assert page.shape == (900, 1600, 3)
        assert tuple(page[200, 320]) == (seq, 20, 190)
    assert not np.array_equal(pages[0][160:440, 740:], pages[1][160:440, 740:])


def test_movie_rejects_invalid_intrinsics_before_rendering(tmp_path):
    result, inspection, values = _session(tmp_path)
    np.savez(inspection / "inspection.npz", **values, stamps=[1., 1.25], intrinsics=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="intrinsics"):
        review.animate(result, inspection, tmp_path / "review.mp4")
    assert not (tmp_path / "review.mp4").exists()


def test_movie_rejects_unsupported_timing_instead_of_inventing_motion(tmp_path):
    result, inspection, values = _session(tmp_path)
    np.savez(inspection / "inspection.npz", **values, stamps=[1., 1.], intrinsics=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="uniformly timed"):
        review.animate(result, inspection, tmp_path / "review.mp4")
