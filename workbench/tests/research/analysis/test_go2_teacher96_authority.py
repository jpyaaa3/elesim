"""Independent first-force checks, with a canned oracle and no physics step."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_authority as audit
from workbench.research.experiments import go2_teacher96_action as action
from workbench.research.experiments import go2_teacher96_live as live

ROOT = Path(__file__).resolve().parents[4]
INVENTORY = ROOT/"workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv"
BASE = ROOT/"workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320"


@pytest.fixture(autouse=True)
def sim(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"payload/runtime/docker/sim/app"))


def _state(position=False, k=2):
    obs = np.zeros(52)
    obs[3:6] = [.04, -.05, .63]
    obs[12:16] = [32., 51., 39., 44.]
    obs[16:28] = np.repeat([0., .8, -1.5], 4)
    obs[40:] = np.array([[.62, .24, .022], [.65, -.04, .022],
                         [.21, .25, .022], [.18, -.05, .022]]).ravel()
    prior = np.linspace(-.002, .003, 12)
    base = obs[16:28][action.LEG_ORDER] if position else obs[16:28]
    row = action.target_row(k, position, prior+.001, base, prior)
    first = np.array([[[2., -8., 56.], [10., 7., 50.], [-6., 8., 43.], [3., 9., 31.]],
                      [[-3., 10., 37.], [5., 5., 50.], [1., 6., 48.], [0., -1., 33.]]])
    loads = np.array([1., .5, 1./3., 1.])
    args = dict(base_position=np.array([.4, .1, .31]), prior=prior, support=np.ones(4, bool),
                ramp=loads, loads=loads, first=first)
    return obs, row, args


def test_alignment_is_scaled_signed_component_not_cosine():
    v = audit.LIMIT.copy()
    x = v.copy()
    x[:3] = 0.
    alpha, cosine = audit.alignment(x, v)
    assert alpha == pytest.approx(.5) and cosine == pytest.approx(.5**.5)
    assert audit.alignment(-v, v)[0] == pytest.approx(-1.)
    assert audit.alignment(v, np.zeros(6)) == (None, None)
    assert audit.alignment(np.zeros(6), v) == (0., None)


@pytest.mark.parametrize("position", [False, True])
def test_same_decision_as_live_hook_with_canned_force_and_nonuniform_ramp(position):
    obs, row, kw = _state(position)
    phase = "transfer" if position else "walk"
    result = audit.probe(obs, obs, phase, row, **kw)
    assert result["applicable"]
    sample = SimpleNamespace(pos=kw["base_position"][None])
    writes = []
    for j, label in enumerate(("low", "high")):
        def call(message):
            assert message[:2] == (j, 2)
            return dict(status="finite", forces=kw["first"][j][None], loads=kw["loads"][None])

        controller = live.Controller({"local_begin": 2, "local_end_exclusive": 8}, label,
                                     SimpleNamespace(call=call))
        controller.obs = obs
        controller.age = np.rint(kw["ramp"]*6).astype(int)-1
        controller.trace = SimpleNamespace(ticks=[0, 1, 2], samples=[None]*3)
        output, _ = controller.decide(2, sample, obs, phase, row, kw["prior"])
        writes.append(action.motor_write(obs, position, output))
        expected = controller.log[-1][2][:6]
        got = [result[label+"_clipped_"+axis] for axis in audit.AXES]
        np.testing.assert_array_equal(got, expected)
        assert result[label+"_meaningful_joints"] > 0
    comparison = audit.motor_difference(*writes, position)
    assert result["pair_meaningful_joints"] == comparison["meaningful_joints"]
    assert result["pair_peak_equivalent_rad"] == comparison["peak_equivalent_rad"]


def test_ramp_and_gravity_axis_without_yaw_or_sign_leak():
    obs, row, kw = _state()
    measured = audit.probe(obs, obs, "walk", row, **kw)
    # Nominal cancels between budgets. The world vertical component must
    # contain exactly one load factor, even when pitch and roll are nonzero.
    dz = (kw["first"][1, :, 2]-kw["first"][0, :, 2]) @ kw["ramp"]
    assert measured["high_raw_Fz"]-measured["low_raw_Fz"] == pytest.approx(dz)
    kw["first"][0] = kw["first"][1]
    identical = audit.probe(obs, obs, "walk", row, **kw)
    assert identical["identical_request"] and not identical["pair_changed_joints"]
    assert identical["pair_raw_share"] is None


def test_hold_odd_and_ramp_mismatch_are_not_motor_decisions():
    obs, row, kw = _state()
    assert audit.probe(obs, obs, "hold", row, **kw) == dict(applicable=False, reason="hold")
    row[0] = 3
    assert audit.probe(obs, obs, "walk", row, **kw)["reason"] == "odd"
    row[0] = 4
    kw["loads"] = np.ones(4)
    assert audit.probe(obs, obs, "walk", row, **kw)["reason"] == "live_ramp_differs"
    masks, ramps = audit._live_masks(np.tile(obs, (6, 1)),
                                     ["walk", "walk", "hold", "hold", "walk", "walk"])
    assert not masks[2:4].any()
    np.testing.assert_allclose(ramps[4], 1./6.)


def test_motor_comparison_uses_native_servo_noise_and_separate_scale():
    zero = np.zeros(12)
    change = np.zeros(12)
    change[:3] = [1.e-8, 2.e-5, .0002]
    for position, scale in ((True, 1.), (False, 20.)):
        result = audit.motor_difference(zero, scale*change, position)
        assert result["changed_joints"] == 2 and result["meaningful_joints"] == 1
        assert result["peak_equivalent_rad"] == pytest.approx(.0002)


def test_public_cli_repeated_capture_deduplicates_and_rejects_changed_pose(tmp_path):
    paths = list((BASE/"v2-review1256/force-pilot").glob("try-*/work/trials/rank-001.npz"))
    if not paths:
        pytest.skip("requires public paired force pilot")
    left, right = tmp_path/"a", tmp_path/"b"
    left.mkdir()
    right.mkdir()
    for folder in (left, right):
        (folder/paths[0].name).write_bytes(paths[0].read_bytes())
    target = tmp_path/"result"
    args = ["--base", str(BASE), "--results", str(left), "--results", str(right),
            "--inventory", str(INVENTORY), "--out", str(target)]
    audit.main(args)
    result = json.loads((target/"summary.json").read_text())
    assert result["queries"] == result["repeated"] == 20
    assert result["total"]["paired"] == 20 and not result["body_response_verified"]
    assert result["training_labels"] == 0
    with (target/"queries.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and rows[0]["high_raw_Fz"]
    assert (target/"report.md").is_file()
    with pytest.raises(SystemExit):
        audit.main(args)
    with np.load(paths[0], allow_pickle=False) as source:
        changed = dict(source)
    changed["rpy"][0, 0] += .03
    np.savez_compressed(left/paths[0].name, **changed)
    with pytest.raises(ValueError, match="differs from source tape"):
        audit.analyze(BASE, [left], INVENTORY)
