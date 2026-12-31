"""Local input, virtual camera and lossless PNG checks for the live pair."""
import json

import cv2
import numpy as np
import pytest

from elesim_sim.simulation.lidar_geometry import _obj
from elesim_sim.simulation.scene_artifact import verify_scene_revision
from workbench.research.experiments.slam import vent_live_pair
from workbench.tests.research.experiments.test_slam_vent_live_pair import DATA, _session
from workbench.tests.system import render_slam_live_pair as render
from workbench.tests.system.slam_step_vent import vent_room


@pytest.mark.parametrize("advance", [True, False])
def test_only_matching_replays_and_no_invented_inspection(tmp_path, advance):
    session, pair = tmp_path/"session", tmp_path/"pair"
    _session(session, advance=advance)
    original = vent_live_pair.run(session, pair, DATA)
    specs, summary = render._inputs(pair)
    assert summary == original
    assert not verify_scene_revision(*specs["blind"]).inspection_file
    assert bool(verify_scene_revision(*specs["full"]).inspection_file) == advance
    with pytest.raises(ValueError, match="outside"):
        render.run(pair, pair/"output")

    comparison = pair/"comparison.json"
    summary["world_from_map"][2][3] = 0.
    comparison.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="fixed-base"):
        render._inputs(pair)
    comparison.write_text(json.dumps(original))
    report = pair/"blind/environment/report.json"
    report.write_text(json.dumps(json.loads(report.read_text()) | {"boot": "different"}))
    with pytest.raises(ValueError, match="sessions"):
        render._inputs(pair)


def test_virtual_views_frame_mouth_and_reach_end_cap(tmp_path):
    spec = vent_room(tmp_path, DATA)
    artifact = verify_scene_revision(spec.scene_manifest, spec.scene_revision)
    mesh = _obj(next(obj.mesh_file for obj in artifact.objects if obj.object_id == "duct"))
    assert render.SIZE == (1280, 720)
    for view, pos in render.VIEWS.items():
        center = np.array(pos)
        np.testing.assert_allclose(mesh(center, np.array([[1., 0., 0.]])), [2.14-pos[0]])
        if view == "inside":
            assert pos[0] == .84
            continue
        half_height = (.84-pos[0])*np.tan(np.deg2rad(render.FOV/2))
        assert .185 < half_height and .17 < half_height*16/9


def test_native_camera_orientation_color_depth_and_comparison(tmp_path):
    class Camera:
        def set_pose(self, pos, lookat, up):
            self.pos = pos
            np.testing.assert_allclose(np.subtract(lookat, pos), [1., 0., 0.])
            assert up == (0., 0., 1.)

        def render(self, **kwargs):
            assert kwargs == dict(rgb=True, depth=True, force_render=True)
            rgb = np.zeros((720, 1280, 3), np.uint8)
            rgb[0, 0] = [50, 80, 120]
            depth = np.zeros((720, 1280), np.float32)
            depth[0, :5] = [1.073, np.inf, .001, np.nan, 10.]
            return rgb, depth, None, None

        def get_transform(self):
            x, y, z = self.pos
            return [[0., 0., -1., x], [-1., 0., 0., y], [0., 1., 0., z], [0., 0., 0., 1.]]

    camera = Camera()
    image, mm, _ = render._capture(camera, render.VIEWS["inside"])
    assert image[0, 0].tolist() == [120, 80, 50]
    assert mm[0, 0] == 1073 and np.count_nonzero(mm) == 1
    for name in ("blind", "full"):
        folder = tmp_path/name
        folder.mkdir()
        for view in render.VIEWS:
            render._save(folder/f"{view}.png", image if name == "full" else np.zeros_like(image))
            render._save(folder/f"{view}-mm.png", mm if name == "full" else np.zeros_like(mm))
    depth = cv2.imread(str(tmp_path/"full/inside-mm.png"), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(depth, mm)
    for stats in render._compare_views(tmp_path).values():
        assert stats["new_hits"] == stats["visible_additions"] == 1
    camera.get_transform = lambda: np.eye(4)
    with pytest.raises(RuntimeError, match="pose"):
        render._capture(camera, render.VIEWS["inside"])


def test_matching_dolly_stops_at_entry():
    positions = render._dolly(120)
    np.testing.assert_allclose(positions[[0, -1]], [render.VIEWS["front"], render.VIEWS["inside"]])
    assert (np.diff(positions[:, 0]) > 0.).all()
    assert np.max(positions[:, 0]) <= .84
    for count in (1, 181):
        with pytest.raises(ValueError, match="camera"):
            render._dolly(count)
