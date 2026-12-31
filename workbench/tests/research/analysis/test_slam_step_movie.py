"""Movie timing uses received samples, holds gaps and excludes other phases."""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from workbench.research.analysis import slam_step_movie as movie


def _save(path, data):
    path.write_text(json.dumps(data))


def _fixture(root):
    for d in ("views", "panel", "poses"):
        (root/d).mkdir()
    identity = dict(source="sim_trial", boot="boot")
    work = [dict(phase="on", t=10+i*.01, work=2.+i%7, pacing=1.) for i in range(100)]
    work[10].update(work=10.6, pacing=0.)
    work.append(dict(phase="off", t=11., work=35.))
    _save(root/"steps.json", dict(stamps=dict(on=[{"t": 10.}, {"t": 11.}]), rows=work))
    captures = {}
    for i, stream in enumerate(("observer", "hand_eye_preview")):
        rows = [dict(t=9.96, file="skip-leading.jpg")]
        for j, t in enumerate((10.05+i*.06, 10.4+i*.05, 10.82+i*.02)):
            name = f"views/{stream}-{j:04d}.jpg"
            image = np.full((180, 320, 3), (42+i*50, 52+55*j, 80+i*40), np.uint8)
            cv2.rectangle(image, (0, 0), (319, 179), (160, 82, 136), 6)
            cv2.putText(image, stream, (24, 38), 0, .75, (240, 240, 245), 1, cv2.LINE_AA)
            cv2.circle(image, (55+40*j, 110), 22, (50, 172, 246), -1, cv2.LINE_AA)
            assert cv2.imwrite(str(root/name), image)
            rows.append(dict(t=t, file=name))
        captures[stream] = rows + [dict(t=11., file="skip-trailing.jpg")]
    _save(root/"media.json", dict(**identity, captures=captures))
    draws = []
    for j, t in enumerate((10.02, 10.21, 10.59)):
        panel = np.full((832, 576, 3), (64+20*j, 43, 29), np.uint8)
        cv2.putText(panel, "Panel test", (28, 46), 0, 1., (234, 234, 233), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (575, 831), (240, 210, 50), 6)
        name = f"ui-{j:04d}.png"
        assert cv2.imwrite(str(root/"panel"/name), panel)
        draws.append(dict(t=t, file=name, frames=j*5+3, phase="tracking", stale=j == 2, **identity))
    _save(root/"panel/report.json", dict(**identity, scope="rendering-only", completed=True, draws=draws))
    _save(root/"poses/report.json", identity)
    keys = ["seq", "body_truth_x", "body_truth_y", "body_estimated_x", "body_estimated_y"]
    values = [f"{i},{i*.1},{i*.04},{i*.09},{i*.06}" for i in (1, 2, 4, 5)]
    (root/"poses/nodes.csv").write_text("\n".join([",".join(keys), *values]))
    _save(root/"publications.json", [dict(t=10.+i*.16, seq=i, ok=True) for i in (1, 2, 4, 5)])
    return root


def test_only_previous_received_image_is_visible_and_no_view_is_cropped(tmp_path):
    trial = movie.Trial(_fixture(tmp_path), tmp_path/"poses")
    assert trial.duration == 1. and trial.over == 1 and len(trial.work) == 100
    blank = trial.frame(0.)
    assert all(t.index == -1 for t in trial.tracks.values())
    a = trial.frame(.08)
    assert [t.index for t in trial.tracks.values()] == [0, -1, 0]
    b = trial.frame(.39)
    np.testing.assert_array_equal(a[56:515, 16:832], b[56:515, 16:832])
    assert not np.array_equal(a[56:515, 16:832], blank[56:515, 16:832])
    c = trial.frame(.42)
    assert [t.index for t in trial.tracks.values()] == [1, 0, 1]
    assert not np.array_equal(b[56:515, 16:832], c[56:515, 16:832])
    # Outer coloured frame remains on all four sides of the real panel.
    for x, y in ((849, 57), (1262, 57), (849, 655), (1262, 655)):
        np.testing.assert_allclose(c[y, x], [240, 210, 50], atol=2)
    assert c.shape == (720, 1280, 3) and c.dtype == np.uint8
    with pytest.raises(ValueError, match="outside"):
        trial.frame(1.)


@pytest.mark.parametrize("stream", ("panel", "poses"))
def test_do_not_combine_different_boot_identities(tmp_path, stream):
    root = _fixture(tmp_path)
    path = root/stream/"report.json"
    _save(path, dict(json.loads(path.read_text()), boot="other"))
    with pytest.raises(ValueError, match="different"):
        movie.Trial(root, root/"poses")


def test_missing_and_unordered_views_are_not_silently_replaced(tmp_path):
    root = _fixture(tmp_path)
    media = json.loads((root/"media.json").read_text())
    media["captures"]["observer"].reverse()
    _save(root/"media.json", media)
    with pytest.raises(ValueError, match="unordered"):
        movie.Trial(root)
    media["captures"]["observer"].reverse()
    media["captures"]["observer"][1]["file"] = "../outside.jpg"
    _save(root/"media.json", media)
    with pytest.raises(ValueError, match="invalid recorded image"):
        movie.Trial(root).frame(.1)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg")
def test_silent_h264_playback_and_evidence(tmp_path):
    trial = _fixture(tmp_path)
    output = trial/"movie.mp4"
    report = movie.render(trial, output, poses=trial/"poses", fps=20)
    assert report["frames"] == 20 and report["playback_duration_s"] == 1.
    assert all(row == {"in_window": 3, "shown": 3} for row in report["tracks"].values())
    assert report == json.loads(output.with_suffix(".json").read_text())
    assert cv2.imread(str(output.with_suffix(".jpg"))).shape == (720, 1280, 3)
    result = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)])
    stream, = json.loads(result)["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert float(stream["duration"]) == pytest.approx(1.)
    assert int(stream["nb_frames"]) == 20
    with pytest.raises(ValueError, match="new"):
        movie.render(trial, output)
