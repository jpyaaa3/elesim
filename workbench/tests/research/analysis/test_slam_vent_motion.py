"""Mechanical scoring uses the tool meshes and the complete measured joint vector."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import slam_vent_motion as motion
from workbench.tests.system.slam_step_vent import vent_room


DATA = Path(__file__).resolve().parents[4]/"payload/data"


def _trial(tmp, *, contact=0, end=-.005, yaw=0., image=True):
    spec = vent_room(tmp/"room", DATA)
    names = list(spec.robot_joint_names)
    poses = tmp/"poses"
    poses.mkdir()
    identity = dict(source="sim", boot="demo")
    tool = motion._Tool(DATA, names)
    samples, rows = [], []
    for i, slide in enumerate([-.125, -.08, end]):
        joints = np.zeros(len(names))
        joints[names.index("j_plate_housing")] = slide
        sample = dict(seq=i, sim_step=10*i, root_pos=[0, 0, .32],
                      root_quat_wxyz=[np.cos(yaw/2), 0., 0., np.sin(yaw/2)],
                      robot_joint_positions=joints.tolist())
        samples.append(sample)
        camera, _ = tool.sample(sample, motion._DUCT)
        if image or i == 0:
            rows.append(dict(seq=i, image_skew_ms=0., **{
                "wrist_truth_"+k: camera[j, 3] for j, k in enumerate("xyz")}))
    with (poses/"nodes.csv").open("x") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    raw = json.dumps(dict(**identity, samples=samples, robot_joint_names=names)).encode()
    (tmp/"truth.json").write_bytes(raw)
    (poses/"report.json").write_text(json.dumps(dict(
        **identity, truth_sha256=sha256(raw).hexdigest(), sensor_digest="fixture",
        urdf_sha256=tool.chain.urdf_sha256)))
    (tmp/"summary.json").write_text(json.dumps(dict(
        fixed=True, vent=True, send_depth=True, physics="cpu", control="vent",
        fixture=dict(ticks=3, contact_ticks=0, max_pairs=0))))
    (tmp/"steps.json").write_text(json.dumps(dict(
        stamps=dict(on=[dict(t=1.), dict(t=4.)]),
        rows=[dict(fixture_contacts=n) for n in (0, contact, 0)])))
    (tmp/"publications.json").write_text(json.dumps([dict(seq=i, ok=True, t=i+1.) for i in range(3)]))
    return tmp, poses, DATA


def test_optical_center_crosses_after_claw(tmp_path):
    report, rows = motion.measure(*_trial(tmp_path))
    assert [r["paired"] for r in rows] == [True]*3
    assert report["travel_m"] == pytest.approx(.12)
    assert report["end_m"] == pytest.approx(.04627)
    assert report["entered_pairs"] == 1
    assert set(report["min_clearance_inside_m"]) == {
        "gap_camera", "gap_gripper_base", "gap_gripper_claw_left", "gap_gripper_claw_right"}
    assert report["min_clearance_inside_m"]["gap_camera"] == pytest.approx(.08683, abs=1e-5)


@pytest.mark.parametrize("override,reason", [
    (dict(contact=1), "contact"), (dict(end=-.06), "crossing"),
    (dict(image=False), "crossing"), (dict(yaw=-.14), "envelope")])
def test_fail_closed(tmp_path, override, reason):
    with pytest.raises(ValueError, match=reason):
        motion.measure(*_trial(tmp_path, **override))


def test_reject_mismatched_pose_and_room(tmp_path):
    args = _trial(tmp_path)
    raw = tmp_path/"truth.json"
    raw.write_bytes(raw.read_bytes()+b" ")
    with pytest.raises(ValueError, match="verified"):
        motion.measure(*args)
    path = tmp_path/"room/vent-room/scene.json"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="fixture"):
        motion.measure(*args)


def test_painted_clearances_need_both_collision_geometry_and_recorded_revision(tmp_path):
    from workbench.tests.system.slam_step_painted import painted_room

    spec = painted_room(tmp_path/"room", DATA)
    fixture = dict(painted=True, scene_revision=spec.scene_revision)
    _, duct = motion._fixture(tmp_path, fixture)
    assert duct.low_z == .36 and duct.high_z == .66
    with pytest.raises(ValueError, match="fixture"):
        motion._fixture(tmp_path, dict(fixture, scene_revision="ab"*32))
