"""The visual replay uses recorded motion and the current mounted Sim assembly."""
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_sim.config import load_app_config
from workbench.research.experiments.slam import vent_robot as robot


def _session(root, change=None):
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(robot._DATA/"models/arm/default.json",
                  robot._DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)
    joints = np.array([[-.13, 0., 0., 0.], [-.097, 0., 0., 0.], [0., 0., 0., 0.]])
    if change == "bend":
        joints[1, 2] = .01
    stamps = [100., 100.25, 101.]
    frames = [Observation(i, t, q, np.zeros((10, 10, 3), np.uint8), np.eye(3),
                          lidar=np.ones((100, 3), np.float32), image_seq=i+1, image_stamp=t)
              for i, (t, q) in enumerate(zip(stamps, joints))]
    meta = write_recording(root/"sensors", frames, calibration=wrist.digest, source="sim_duct_fixture",
                           boot="example", T_BL=np.eye(4), baseline_m=None, lidar_calibration="laser")
    body = np.repeat(np.eye(4)[None], len(frames), axis=0)
    body[:, 2, 3] = .32
    cameras = body @ np.stack([wrist(q) for q in joints])
    if change == "pose":
        cameras[1, 0, 3] += .003
    if change == "stamp":
        stamps[1] += .0001
    bundle = root/"environment/bundle"
    (bundle/"metadata").mkdir(parents=True)
    raw = json.dumps(dict(timestamps=stamps, world_from_body=body.tolist(),
                          world_from_camera=cameras.tolist())).encode()
    (bundle/"metadata/trajectory.json").write_bytes(raw)
    scene = dict(axes="Z-up", units="m", calibration_id=wrist.digest,
                 files=dict(trajectory=dict(sha256=sha256(raw).hexdigest())))
    (bundle/"scene.json").write_text(json.dumps(scene))
    return meta


def test_robot_parts_use_world_frame_and_measured_extension(tmp_path):
    meta = _session(tmp_path)
    target = tmp_path/"display"
    report = robot.build_robot(tmp_path, target)
    assert json.loads((target/"robot.json").read_text()) == report
    assert report["sensor_digest"] == meta["sha256"]
    np.testing.assert_allclose(report["dx_m"], [0., .033, .13])
    np.testing.assert_allclose(report["times"], [0., .25, 1.])
    assert report["max_lens_error_m"] < 1e-5
    assert report["world_from_body"][2][3] == .32
    stance = report["stance"]
    assert -.0003 < stance["nominal_foot_gap_m"] < -.0002
    assert abs(stance["foot_gap_m"]) < 1e-9
    assert abs(stance["displayed_rad"][0]-.8) < .001
    colors = load_app_config(str(robot._PAYLOAD/"config/sim/config.yaml"),
                             mode="remote").urdf_export_config.part_color_rgba_by_name
    parts = report["parts"]
    model = ET.parse(robot._ASSEMBLY/"robot.urdf")
    assert {link for p in parts for link in p["links"]} == {
        link.get("name") for link in model.findall("link") if link.find("visual") is not None}
    assert {link for p in parts if p["sliding"] for link in p["links"]} == {
        "housing", "wedge", *(f"node{i}" for i in range(10)), "camera",
        "gripper_base", "gripper_claw_left", "gripper_claw_right"}
    assert len({(p["sliding"], tuple(p["rgb"])) for p in parts}) == len(parts)
    for part in parts:
        for key in part["materials"]:
            np.testing.assert_allclose(part["rgb"], colors[key][:3])
        lines = (target/part["file"]).read_text().splitlines()
        v = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
        f = np.array([s.split()[1:] for s in lines if s.startswith("f ")], int)
        assert v.shape == (part["vertices"], 3) and f.shape == (part["triangles"], 3)
        assert f.min() == 1 and f.max() == len(v)
        np.testing.assert_allclose(part["bounds_m"], [v.min(0), v.max(0)], atol=1e-8)
        if "go2_lidar" in part["materials"]:
            assert v[:, 0].min() > .215 and v[:, 2].max() < .30
        if "go2_foot" in part["materials"]:
            assert 0. <= v[:, 2].min() < .001
        if "camera" in part["links"]:
            assert .75 < v[:, 0].max() < .81 and .45 < v[:, 2].min() < .47
    assert any("go2_lidar" in part["materials"] for part in parts)
    with pytest.raises(FileExistsError):
        robot.build_robot(tmp_path, target)


@pytest.mark.parametrize("change", ["pose", "stamp", "bend", "sensor", "trajectory", "index"])
def test_robot_rejects_changed_recording_or_geometry(tmp_path, change):
    _session(tmp_path, change)
    if change == "index":
        (tmp_path/"sensors/digests.bin").unlink()
    if change == "sensor":
        (tmp_path/"sensors/000001.frame").write_bytes(b"bad frame")
    if change == "trajectory":
        (tmp_path/"environment/bundle/metadata/trajectory.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="trajectory|digest|straight"):
        robot.build_robot(tmp_path, tmp_path/"display")
    assert not (tmp_path/"display").exists()
