"""Paired files assembled from synthetic samples and the opt-in Gen2 actor."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_steer_trace as audit
from workbench.research.experiments.go2_gen2_steer_window import diagnostic_actor
from workbench.research.experiments.go2_robust_control import LEG_ORDER
from workbench.tests.research.experiments.test_go2_gen2_steer_window import _replay, _spec


def _input(spec, factory, saturation=0, response=11):
    z = _replay(spec, factory=factory)
    case = dict(name="dr226102-surface3-carry-1-SE", n=15, tail=32, split="surface_transport",
                analysis_only=True, promote=False, robust=spec)
    f, t = z["robust_feedback"], z["robust_targets"]
    size = len(f)
    rows = np.zeros((size+1, 59))
    rows[:, 0] = np.arange(size+1)
    rows[:-1, 56:] = f[:, :3]
    rows[:-1, 4:7] = np.degrees(f[:, 3:6])
    rows[:-1, 10:14] = f[:, 12:16]
    if response is not None and factory:
        rows[response:, 1] += .001
    # At 20 Nm/rad a common 2 rad base command clips both traces equally.
    t[10:10+saturation, 26:] += 2.
    w = np.zeros((size, 19))
    w[:, 0] = 1
    w[:, 1] = t[:, 1]
    w[:, 7:] = np.where(t[:, 1:2] == 1., t[:, 38:],
                        np.clip(20.*t[:, 38:][:, LEG_ORDER], -23.5, 23.5))
    z.update(rows=rows, write=w, case=json.dumps(case), fault="",
             stages=np.append(z["robust_phase"], "hold"), arm_measured=np.zeros((size, 12)),
             gen2_material=np.full((size, 4), .8), gen2_reaction=np.zeros((size, 4, 3)))
    return z


def _pair(tmp_path, *, steer=.1, saturation=0, response=11):
    spec = _spec(tmp_path, steer=steer)
    return tuple(_input(spec, f, saturation, response) for f in (None, diagnostic_actor))


@pytest.mark.parametrize("delay,response", [(0, 11), (1, 12), (2, 13), (3, 16)])
def test_intervention_write_and_response_have_separate_clocks(tmp_path, delay, response):
    pair = _pair(tmp_path, saturation=delay, response=response)
    result = audit.isolate(*pair)
    assert result["first_mask"] == result["first_raw"] == 10
    assert result["changed_ticks"] == [10, 12, 14] and result["decisions"] == 3
    assert result["first_write"] == 10+delay and result["first_response"] == response
    assert result["next_tick"] is (response == 11+delay)
    assert result["matched_prefix"] and not result["noop"]
    assert result["analysis_only"] and not result["promote"]


@pytest.mark.parametrize("key,index,value", [
    ("steer_window", (8, 0), 9.), ("steer_window", (12, 1), 0.),
    ("steer_window", (13, 2), 1.), ("steer_window", (10, 3), -.1),
    ("steer_window", (14, 4), .1), ("steer_window", (18, 1), np.nan),
    ("rl_index", (5, 1), -1), ("rl_index", (8, 1), 1),
    ("robust_phase", (4,), "hold"), ("robust_phase", (40,), "transfer"),
    ("rows", (10, 6), .5), ("rl_options", (1, 0), 12.),
    ("rl_options", (1, 1), 0.), ("rl_options", (1, 2), 1.),
])
def test_reject_relabelled_phase_reused_future_gain_and_unmeasured_yaw(tmp_path, key, index, value):
    old, new = _pair(tmp_path)
    new[key][index] = value
    with pytest.raises(ValueError):
        audit.isolate(old, new)


@pytest.mark.parametrize("key,index", [
    ("rows", (12, 2)), ("rl_sensors", (12, 0)), ("arm_measured", (11, 5)),
    ("gen2_material", (12, 0)), ("gen2_reaction", (11, 0, 0)), ("robust_feedback", (12, 7)),
])
def test_require_matching_observations_until_actual_unsaturated_write(tmp_path, key, index):
    old, new = _pair(tmp_path, saturation=2, response=13)
    new[key][index] += .001
    with pytest.raises(ValueError, match="unpaired prefix"):
        audit.isolate(old, new)


def test_no_synthetic_recovery_without_changed_write_and_later_response(tmp_path):
    old, new = _pair(tmp_path, saturation=6, response=None)
    with pytest.raises(ValueError, match="no causal steering write"):
        audit.isolate(old, new)
    for z in (old, new):
        z["robust_targets"][10:16, 26:] -= 2.
        z["write"][10:16, 7:] = 20*z["robust_targets"][10:16, 38:][:, LEG_ORDER]
    with pytest.raises(ValueError, match="no measured steering response"):
        audit.isolate(old, new)


def test_only_steering_may_change_under_motor_saturation(tmp_path):
    old, new = _pair(tmp_path, saturation=2, response=13)
    new["robust_policy_raw"][10:12, 0] += .001
    for start in (2, 14, 38):
        new["robust_targets"][10:12, start] += .001
    with pytest.raises(ValueError, match="steering component"):
        audit.isolate(old, new)


def test_controls_can_be_identical_but_the_four_regressions_require_an_effect(tmp_path):
    old, new = _pair(tmp_path, steer=-.1, response=None)
    case = json.loads(old["case"])
    for name in audit._REGRESSIONS:
        old["case"] = new["case"] = json.dumps(dict(case, name=name))
        with pytest.raises(ValueError, match="required steering"):
            audit.isolate(old, new)
    old["case"] = new["case"] = json.dumps(dict(case, name="dr226102-surface3-carry-1-WQ"))
    result = audit.isolate(old, new)
    assert result["noop"] and result["first_write"] is None and result["decisions"] == 0
    new["rows"][14, 1] += .01
    with pytest.raises(ValueError, match="changed no-op"):
        audit.isolate(old, new)


def test_same_case_identity_and_one_explicit_diagnostic(tmp_path):
    old, new = _pair(tmp_path)
    changed = json.loads(new["case"])
    for mismatch in (dict(case=json.dumps(dict(changed, name="variant"))),
                     dict(case=json.dumps(dict(changed, ablate="off_walk"))),
                     dict(rl_checkpoint="0"*64)):
        with pytest.raises(ValueError, match="public case"):
            audit.isolate(old, dict(new, **mismatch))
    with pytest.raises(ValueError, match="public case"):
        audit.isolate(new, old)
