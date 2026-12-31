"""Small exact distances, intersection edge cases and immutable paired exports."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from elesim_pilot.slam.export import export_environment
from workbench.research.analysis import slam_vent_base_error as score
from workbench.tests.research.analysis.test_slam_vent_visibility import _pair


def test_nearest_triangle_accounts_for_edges_corners_and_winding():
    tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    reference = np.stack([tri, tri[::-1] + [0., 0., 2.]])
    queries = np.array([[.2, .2, .4], [.7, .7, 0.], [1.3, -.4, 0.], [-.3, .2, .4],
                        [.1, .1, 2.1], [.5, .5, 0.]])
    distance, nearest = score._nearest(queries, reference)
    np.testing.assert_allclose(distance, [.4, np.sqrt(.08), .5, .5, .1, 0.], atol=1e-12)
    np.testing.assert_array_equal(nearest, [0, 0, 0, 0, 1, 0])
    shifted, _ = score._nearest(queries + 5., reference[:, ::-1] + 5.)
    np.testing.assert_allclose(shifted, distance, atol=1e-12)
    with pytest.raises(ValueError, match="nondegenerate"):
        score._nearest(queries, np.zeros((1, 3, 3)))


def test_map_point_votes_and_surface_area_votes_are_distinct():
    reference = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
    floor = np.array([[0., 0., 0.], [.5, 0., 0.], [0., .5, 0.]])
    mesh = np.stack([floor, floor*.2 + [0., 0., .09]])
    points = np.array([[0., 0., .05], [0., 0., .049], [0., 0., .09]])
    result, _, _ = score._score(points, mesh, reference)
    cloud, surface = result["map_points"], result["base_mesh"]
    assert cloud["samples"] == 3 and cloud["at_least_5cm_points"] == 2
    assert cloud["p50_m"] == .05 and cloud["at_least_5cm_fraction"] == pytest.approx(2/3)
    assert surface["faces"] == 2 and surface["samples"] == 6
    assert surface["area_m2"] == pytest.approx(.13)
    assert surface["at_least_5cm_area_m2"] == pytest.approx(.005)
    assert surface["at_least_5cm_fraction"] == pytest.approx(1/26)
    assert surface["p50_m"] == surface["p95_m"] == 0.
    assert surface["p99_m"] == pytest.approx(.09)
    assert result["crossing"]["any"]["faces"] == 0


def test_intersections_require_a_shared_segment_in_both_interiors():
    reference = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
    through = np.array([[0., -.1, -.1], [0., -.1, .2], [0., .1, .1]])
    # Close to a corner of the bounding box. Both planes straddle the
    # opposite triangles but the actual plane-cut intervals are disjoint.
    disjoint = through + [1.75, 1.5, 0.]
    touching = through + [0., 0., .1]
    coplanar = reference[0] * .1
    vertex = through.copy()
    vertex[2, 2] = 0.
    edge = vertex.copy()
    edge[0, 2] = 0.
    triangles = np.stack([through, disjoint, touching, coplanar, vertex, edge, through*.01])
    for mesh in (triangles, triangles[:, ::-1]):
        extent, witness = score._crossings(mesh, reference)
        np.testing.assert_allclose(extent, [.1, 0., 0., 0., .1, 0., .001])
        np.testing.assert_array_equal(witness, [0, -1, -1, -1, 0, -1, 0])
    # A second crossing on the same face must not double the count.
    repeated = np.concatenate([reference, reference[:, ::-1]])
    report, _, _ = score._score(np.zeros((1, 3)), triangles, repeated)
    crossing = report["crossing"]
    assert crossing["any"]["faces"] == 3
    assert crossing["any"]["face_fraction"] == pytest.approx(3/7)
    assert crossing["at_least_5mm"]["faces"] == crossing["at_least_5cm"]["faces"] == 2
    assert crossing["any"]["whole_face_area_fraction"] < 1.
    assert crossing["max_two_sided_extent_m"] == pytest.approx(.1)
    shifted = np.concatenate([reference, reference + [0., 0., .01]])
    extent, witness = score._crossings(through[None], shifted)
    assert extent[0] == pytest.approx(.11) and witness[0] == 1


def _reference(root):
    # The paired ceiling is at world z=.66. Its .32 m placement must be
    # applied once to the integrated map points and never again to the OBJ.
    return export_environment(
        root, np.array([[0., -1., .72], [2., -1., .72], [1., 1., .72]]), np.array([[0, 1, 2]]),
        np.full((16, 16, 3), 90, np.uint8), np.array([[[.1, .1], [.8, .1], [.8, .9]]]),
        np.zeros(1, bool), world_from_map=np.eye(4), trajectory=np.eye(4)[None],
        sensor="lidar", alignment="synthetic-world-identity", scene_id="synthetic_painted_vent",
        calibration_id="synthetic-painted-vent-v1")


def test_cli_scores_only_lidar_geometry_with_no_alignment_or_wrist(tmp_path, capsys):
    root, target = tmp_path/"pair", tmp_path/"measured"
    _pair(root, motion=.01)
    scene = _reference(tmp_path/"painted-room")
    before = {file: sha256(file.read_bytes()).digest() for file in tmp_path.rglob("*") if file.is_file()}
    args = ["--pair", str(root), "--reference", str(scene), "--output", str(target)]
    score.main(args)
    report = json.loads((target/"report.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["reference_revision"] == sha256(scene.read_bytes()).hexdigest()
    assert report["reference_faces"] == report["base_mesh"]["faces"] == 1
    for method in ("base_mesh", "map_points"):
        assert report[method]["at_least_5cm_fraction"] == 1.
        assert report[method]["p95_m"] == pytest.approx(.06)
    with (target/"points.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        assert len(rows) == 3
        assert all(float(row["z_m"]) == pytest.approx(.66) for row in rows)
    with (target/"faces.csv").open(newline="") as stream:
        face, = csv.DictReader(stream)
        assert float(face["distance_2_m"]) == pytest.approx(.06)
    assert all(sha256(file.read_bytes()).digest() == digest for file, digest in before.items())
    with pytest.raises(FileExistsError):
        score.main(args)
    for path in (root, scene.parent):
        with pytest.raises(ValueError, match="outside"):
            score.main([*args[:-1], str(path/"metrics")])


def test_reference_and_paired_map_provenance_checked_before_scoring(tmp_path):
    root = tmp_path/"pair"
    _pair(root)
    with pytest.raises(ValueError, match="painted vent"):
        score.measure(root, root/"full/environment/bundle/scene.json")
    scene = _reference(tmp_path/"painted-room")
    (root/"full/map/estimate.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="map differs"):
        score.measure(root, scene)
