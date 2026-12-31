"""The film must be traceable to a single scan and a matched camera pose."""
from hashlib import sha256

import pytest

from workbench.research.analysis.slam_vent_live_movie import _image, _verify


def _inputs():
    revisions = dict(blind="blind", full="full")
    pair = dict(original="s", inspection=dict(collision=False))
    scenes = {}
    for key in ("reference", "blind", "full"):
        scenes[key] = dict(revision=key, views={
            view: dict(world_from_gl_camera=[[1]]) for view in ("front", "entrance", "inside")})
        if key != "reference":
            pair[key] = dict(revision=key, collision_sha256="same", observed_faces=0)
    report = dict(comparison=pair, scenes=scenes, static_physics_build=True, resolution=[1280, 720])
    motion = dict(aperture_m={"low_z": .36}, digest="s", scene_revision="reference",
                  contact_steps=0, entered_pairs=28)
    score = dict(sensor_digest="s", aperture_m={"low_z": .36}, raised=True, tolerance_m=.05,
                 revisions=revisions)
    return report, motion, score


def test_no_mixed_replays_or_unmatched_angles():
    info, motion, score = _inputs()
    _verify(info, motion, score)
    for invalid in [dict(raised=False), dict(aperture_m={"low_z": .29}),
                    dict(sensor_digest="other"), dict(tolerance_m=.1)]:
        with pytest.raises(ValueError, match="inconsistent"):
            _verify(info, motion, score | invalid)
    with pytest.raises(ValueError, match="inconsistent"):
        _verify(info, motion | dict(contact_steps=1), score)
    info["scenes"]["blind"]["views"]["inside"]["world_from_gl_camera"] = [[0]]
    with pytest.raises(ValueError, match="viewpoint"):
        _verify(info, motion, score)


def test_digest_and_shape_before_publication(tmp_path):
    (tmp_path/"photo.png").write_bytes(b"fake")
    with pytest.raises(ValueError, match="mismatched"):
        _image(tmp_path, dict(file="photo.png", sha256="wrong"))
    with pytest.raises(ValueError, match="capture dimensions"):
        _image(tmp_path, dict(file="photo.png", sha256=sha256(b"fake").hexdigest()))


def test_camera_sequence_requires_identical_sample_count_and_pose():
    from workbench.research.analysis.slam_vent_live_movie import _path

    views = {k: dict(dolly=[dict(world_from_gl_camera=[[i]]) for i in range(120)])
             for k in ("reference", "blind", "full")}
    assert len(_path(views)) == 120
    views["full"]["dolly"][15]["world_from_gl_camera"] = [[30]]
    with pytest.raises(ValueError, match="comparison paths"):
        _path(views)
    views["full"]["dolly"].pop()
    with pytest.raises(ValueError, match="comparison paths"):
        _path(views)
