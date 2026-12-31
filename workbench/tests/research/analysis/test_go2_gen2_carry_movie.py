"""Verify replay and foot-material binding without an OpenGL context."""
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_carry_movie as movie


@pytest.mark.parametrize("before,after,side", [(.93, .7, 1), (.7, .93, -1)])
def test_floor_color_tracks_world_material_when_camera_turns(before, after, side):
    spec = dict(normal=[.6, .8], offset_m=.31, before=before, after=after)
    turn = movie.Rotation.from_euler("z", -2.8).as_matrix()
    patch = movie._low_friction_patch(spec, turn)
    distance = (patch @ turn[:2, :2]) @ spec["normal"] - .31
    np.testing.assert_allclose(distance*side, [0, 30, 30, 0], atol=1e-10)
    assert movie._low_friction_patch(dict(spec, after=before), turn) is None


@pytest.fixture
def film(tmp_path, monkeypatch):
    actor = "dr226101"
    policy = movie.phase.WEIGHTS[actor]
    source = dict(seed=226102, key="WE", n=100, tail=100, gen2_brake_sweep={},
                  name="train3-carry-G-226102-0-WE", path="D2", film=True,
                  gen2_surface=dict(before=.91, after=.68, normal=[1., 0.], offset_m=.5))
    payload = dict(center_m=[.02092, 0., -.073], mass_kg=.5,
                   inertia_kg_m2=(np.eye(3)*.00008).tolist())
    source["gen2_carry"] = dict(expected=dict(payload=payload, mode="G", matched_sphere=False,
                                             source_sha256=movie.movie.PHYSICS_HASH))
    public = movie.phase._digest(source)
    monkeypatch.setitem(movie.phase.ROWS, (226102, "WE"), public)
    name = actor+"-"+source["name"]
    case = dict(source, name=name, boot=True, gen2_screen=actor,
                robust=dict(sha256=policy, mode="gen2", path="/bench/remote-only.npz"))
    rows = np.zeros((201, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[100:, 9] = 1.
    rows[:, 10:14] = 40.
    rows[:, 44:56:3] = [0., 0., 1., 1.]
    names = ["base", "FL_foot", "FR_foot", "RL_foot", "RR_foot", "gripper_base"]
    monkeypatch.setattr(movie.movie, "model_links", lambda _: names)
    pos = np.zeros((51, 6, 3))
    pos[:, 1:5, 0] = rows[::4, 44:56:3]+.002
    data = dict(rows=rows, case=json.dumps(case), plan_hash="a"*64, fault="",
                write=np.zeros((200, 19)), mu=np.full(4, .8), arm_measured=np.zeros((200, 12)),
                rl_checkpoint=policy, links=names, pos=pos, quat=np.tile([1., 0., 0., 0.], (51, 6, 1)),
                gen2_material=np.tile([.91, .91, .68, .68], (200, 1)),
                gen2_reaction=np.tile([0., 0., 40.], (200, 4, 1)))

    def save(*, protected=False, success=True):
        recording = tmp_path/(name+".npz")
        np.savez_compressed(recording, **data)
        pin = sha256(recording.read_bytes()).hexdigest()
        row = dict(name=name, actor=actor, weight=policy, sha256=pin, public_sha256=public,
                   walking=dict(success=success), motion=dict(motion_verified=True, braking_overlap=True))
        row["evidence_sha256"] = movie.digest(row)
        replay = dict(actor=actor, sha256=pin, complete=True, fault="", protected=protected, physical_ticks=200)
        review = tmp_path/"phase.review.json"
        review.write_text(json.dumps(dict(batch="overlap", plan_hash="a"*64, records={name: row},
                                          replay={name: replay})))
        return recording, pin, review
    return save, data


def test_gripper_replay_preserves_samples_and_loaded_friction(film):
    save, data = film
    path, pin, review = save()
    _, pos, _, _, info = movie.read_clip(path, pin, None, review=review)
    np.testing.assert_array_equal(pos, data["pos"])
    assert info["frames"] == 51 and info["fps"] == 25 and info["braking_overlap"]
    assert info["sphere_radius_m"] == .020 and info["loaded_material_range"] == [.68, .91]
    assert "cylinder_height_m" not in info


@pytest.mark.parametrize("change", ["missing", "protected", "unsuccessful", "stale", "material", "unloaded"])
def test_refuse_unverified_gripper_clip(film, change):
    save, data = film
    if change == "material":
        data["gen2_material"][10, 2] = .91
    if change == "unloaded":
        data["gen2_reaction"][:, 2:, 2] = 0.
        data["rows"][1:, 12:14] = 0.
    path, pin, review = save(protected=change == "protected", success=change != "unsuccessful")
    if change == "stale":
        report = json.loads(review.read_bytes())
        report["replay"][path.stem]["sha256"] = "b"*64
        review.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        movie.read_clip(path, pin, None, review=None if change == "missing" else review)


@pytest.mark.parametrize("change", ["ok", "trace", "wrong_time", "failed", "other_run", "no_transfer"])
def test_pulse_film_matches_readback_and_followup(tmp_path, monkeypatch, change):
    actor = "dr226101"
    original = dict(name="public", seed=226101, key="WQ", gen2_brake_sweep={})
    monkeypatch.setitem(movie.phase.ROWS, (226101, "WQ"), movie.phase._digest(original))
    event = dict(start=280, impulse_ns=.90)
    profile = dict(events=[event], trace_substeps=change == "trace")
    case = dict(original, name=actor+"-public-plain", gen2_screen=actor, gen2_impacts=profile,
                boot=True, robust=dict(sha256=movie.phase.WEIGHTS[actor]))
    delivery = dict(start=280, passed=True, complete_impulse=True, observed_recovery=True)
    stop = dict(strict=dict(ok=True), functional=dict(ok=True))
    row = dict(normal="a"*64, trace="b"*64, reference="c"*64, delivery=delivery, stop=stop)
    check = dict(delivery=dict(delivery, target_impulse_ns=.90, start=281 if change == "wrong_time" else 280),
                 stop=stop, issues=["motion"] if change == "failed" else [],
                 four_axes_followed=True, issued_during_transfer=change != "no_transfer")
    review = tmp_path/"response.json"
    review.write_text(json.dumps(dict(recipe=dict(event=event, references={actor: row["reference"]}),
                                      actors={actor: row})))
    (tmp_path/"comparison.json").write_text(json.dumps(dict(actors={actor: check})))
    pin = "d"*64 if change == "other_run" else row["normal"]
    if change == "ok":
        assert movie._grip_proof(case, {}, pin, review)["impact"]["start"] == 280
    else:
        with pytest.raises(ValueError):
            movie._grip_proof(case, {}, pin, review)


def test_constant_wrap_surface_needs_no_boundary_review():
    case = dict(gen2_surface=dict(before=.72, after=.72))
    assert movie._wrap_surface(case, dict(mu=np.full(4, .72)), None, None) == {}
    with pytest.raises(AssertionError):
        movie._wrap_surface(case, dict(mu=np.full(4, .62)), None, None)


@pytest.mark.parametrize("change", ["ok", "different", "missed", "unloaded", "uncertain_stop"])
def test_wrap_boundary_requires_measured_exposure(tmp_path, monkeypatch, change):
    case = dict(name="sample", gen2_surface=dict(before=.91, after=.67))
    ground = dict(reached=change != "missed", complete=True, ticks=715)
    monkeypatch.setattr(movie, "exposure", lambda z, c: ground)
    row = dict(sha256="a"*64, success=True, load=dict(bounded=change != "unloaded"),
               stop=dict(strict=dict(ok=change != "uncertain_stop")),
               ground=dict(ground, ticks=712 if change == "different" else 715))
    review = tmp_path/"review.json"
    review.write_text(json.dumps(dict(plan_hash="p", records={"sample": row})))
    args = case, dict(plan_hash="p"), "a"*64, review
    if change == "ok":
        assert movie._wrap_surface(*args)["loaded_material_range"] == [.67, .91]
    else:
        with pytest.raises(ValueError):
            movie._wrap_surface(*args)
