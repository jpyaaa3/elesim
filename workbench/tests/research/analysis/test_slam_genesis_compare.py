"""Exercise the offline policy matrix with tiny observations and stand-in estimators."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.analysis import slam_genesis_compare as compare


def _fixture(root, monkeypatch, *, loss=None):
    nominal = np.eye(4)
    nominal[2, 3] = .03  # Deliberately not the evaluator's body origin.
    truth = np.repeat(np.eye(4)[None], 31, axis=0)
    K = np.array([[2., 0., 1.5], [0., 2., 1.5], [0., 0., 1.]])
    bgr = np.zeros((4, 4, 3), np.uint8)
    frames = [Observation(i, 1+i*.25, np.zeros(4), bgr, K, np.full((4, 4), .1, np.float32),
                          right_bgr=bgr, lidar=np.array([[.025, .025, .1]])) for i in range(31)]
    for policy in compare.POLICIES:
        folder = root / policy
        meta = write_recording(folder / "sensors", frames, source="genesis", boot=policy,
                               calibration="wrist", baseline_m=.063, T_BL=np.eye(4))
        (folder / "policy.json").write_text(json.dumps(dict(
            policy=policy, world_from_map=nominal.tolist(), sensor_digest=meta["sha256"])))
        labels = folder / "evaluation"
        labels.mkdir()
        np.savez(labels / "truth.npz", bodies=truth, cameras=truth, K=K, image_shape=(4, 4),
                 boxes=np.array([[[-.1]*3, [.1]*3]]))
        (labels / "parameters.json").write_text(json.dumps(dict(
            sensors=meta["sha256"], case="S02", count=31, sample_hz=4)))

    monkeypatch.setattr(compare.slam_genesis_pair, "validate", lambda root, names: dict(
        paired_sha256="paired", reference=dict(views_sha256="digest")))
    calls = []

    def replay(sensors, result, wrist, *, mode, icp_points):
        assert sensors == root / result.parent.name / "sensors"
        assert wrist.digest == "wrist" and icp_points == 3072
        meta, _ = compare.read_recording(sensors)
        calls.append((sensors.parent.name, mode))
        if calls[-1] == loss:
            raise ValueError("no tracked observations")
        seq = np.arange(31)
        failed = []
        if mode == "rgbd":
            seq = np.delete(seq, 7)
            failed = [[7, "no overlap"]]
        result.mkdir()
        np.savez(result / "estimate.npz", seq=seq, bodies=truth[seq], cameras=truth[seq],
                 points=[[.025, .025, .1]], uncorrected_bodies=truth[seq], timings_s=seq*.001)
        np.savez(result / "rays.npz", timestamps=1+seq*.25, origins=np.zeros((1, 3)))
        report = dict(mode=mode, sensor_digest=meta["sha256"], tracked=len(seq),
                      frames=31, points=1, failed=failed)
        (result / "report.json").write_text(json.dumps(report))
        return report

    def reconstruct(sensors, result, target, **kwargs):
        np.testing.assert_array_equal(kwargs["world_from_map"], nominal)
        assert result.name == "lidar" and kwargs["surface_voxel"] == .10
        assert kwargs["hold_out"] == 0 and kwargs["view_stride"] == 1
        target.mkdir()
        record = dict(revision=sensors.parent.name, baked_seq=list(range(31)), faces=2,
                      observed_faces=1, surface_area_m2=2., observed_area_m2=1.,
                      observed_area_fraction=.5, patches={}, timing_s={})
        (target / "report.json").write_text(json.dumps(record))
        return record

    def texture(reference, exports):
        assert reference == root / "reference/views.npz" and len(calls) == 12
        assert set(exports) == set(compare.POLICIES)
        assert all(v.name == "environment" and v.parent.name == k for k, v in exports.items())
        rows = {k: dict(revision=k, geometry_consistent={}, observed={}, observed_consistent={},
                        common={}, common_detail={}) for k in exports}
        return dict(reference_sha256="digest", eligible_pixels=40, detail_pixels=20,
                    meaningful_detail=True, policies=rows)

    monkeypatch.setattr(compare, "Safety", lambda data: SimpleNamespace(wrist=SimpleNamespace(digest="wrist")))
    monkeypatch.setattr(compare, "replay", replay)
    monkeypatch.setattr(compare, "reconstruct", reconstruct)
    monkeypatch.setattr(compare.slam_genesis_texture, "score", texture)
    return calls


def test_paired_replays_keep_loss_counts_and_only_bake_at_configured_pose(tmp_path, monkeypatch):
    root, output = tmp_path / "captures", tmp_path / "results"
    calls = _fixture(root, monkeypatch)
    assert compare.main([str(root), str(output)]) == 0
    assert len(set(calls)) == 12
    summary = json.loads((output / "summary.json").read_text())
    assert summary["complete"] and summary["texture"]["reference_sha256"] == "digest"
    for name, row in summary["policies"].items():
        assert row["modes"]["rgbd"]["status"] == "partial"
        assert row["modes"]["rgbd"]["lost_frames"] == 1
        details = json.loads((output / name / "rgbd/coverage.json").read_text())
        rpe = details["intervals"]["body"]["rpe_1s"]
        assert rpe["valid"] == 22 and rpe["possible"] == 27
    with pytest.raises(FileExistsError):
        compare.run(root, output)
    with pytest.raises(ValueError, match="separate"):
        compare.run(root, root / "results")


def test_total_lidar_loss_does_not_drop_other_replays_or_shrink_common_mask(tmp_path, monkeypatch):
    root, output = tmp_path / "captures", tmp_path / "results"
    calls = _fixture(root, monkeypatch, loss=("sweep", "lidar"))
    assert compare.main([str(root), str(output)]) == 2
    assert len(set(calls)) == 12
    summary = json.loads((output / "summary.json").read_text())
    assert summary["texture_unavailable"]["missing_exports"] == ["sweep"]
    assert not (output / "texture.json").exists()
    modes = summary["policies"]["sweep"]["modes"]
    assert modes["lidar"]["tracked"] == 0 and modes["lidar"]["lost_frames"] == 31
    assert modes["stereo"]["tracked"] == 31


def test_fails_closed_on_missing_identity_or_manual_source(tmp_path, monkeypatch):
    root = tmp_path / "captures"
    _fixture(root, monkeypatch)
    policy = root / "manual_proxy/policy.json"
    record = json.loads(policy.read_bytes())
    del record["sensor_digest"]
    policy.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mismatched"):
        compare._capture(policy.parent, SimpleNamespace(digest="wrist"))
    record.update(policy="manual", sensor_digest=compare.read_recording(policy.parent / "sensors")[0]["sha256"])
    policy.write_text(json.dumps(record))
    policy.parent.rename(root / "manual")
    with pytest.raises(ValueError, match="operator source"):
        compare.main([str(root), str(tmp_path / "results"), "--manual"])

