"""Synthetic physical clocks for comparing original and masked v9 writes."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_divergence as divergence


def scene(release=65, crossing=21):
    return dict(name="surface3-carry-1-SE", key="SE", path="D2", n=release, tail=300,
                cmd=[-.8, 0., 0.], windows=[dict(kind="track", start=0, end=release)],
                gen2_surface=dict(normal=[1., 0.], offset_m=-.008*(crossing-.5),
                                  before=.7, after=.9))


def stage(case, mask=None):
    original = dict(case, name="dr226102-"+case["name"], gen2_screen="dr226102",
                    robust=dict(mode="gen2", sha256="a"*64))
    if mask is None:
        return original
    return dict(original, name=mask+"-"+original["name"], ablate=mask)


def trace(case, mask=None):
    """Scalar equal-joint proposals stay within slew across a 24-tick brake."""
    release = case["n"]
    pos, ticks = release+24, release+case["tail"]
    k = np.arange(ticks)
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:, 1] = -.008*np.minimum(rows[:, 0], release)
    rows[:, 3] = .3
    rows[:, 9] = 1.
    rows[1:release+1, 9] = 0.
    rows[1:release+1, 14] = -.8
    rows[:release, 56:] = case["cmd"]
    rows[:, 10:14] = [60., 60., 40., 40.]
    rows[:, 44:56:3] = rows[:, 1, None]
    # Derive the held request directly from the 50 Hz decision index.
    decision = k - k % 2
    raw = np.full((ticks, 12), .005)
    request = raw.copy()
    if mask:
        lo, hi = {"off_walk": (0, release-48), "off_prebrake": (release-48, release),
                  "off_decel": (release, pos), "off_land": (pos, ticks)}[mask]
        selected = (lo <= decision) & (decision < hi)
        request[selected] = 0.
        rows[np.flatnonzero(selected)[0]+1, 10] += 1.
    target = np.zeros((ticks, 50))
    target[:, 0], target[:, 1] = k, k >= pos
    target[:, 2:14] = target[:, 14:26] = target[:, 38:] = request
    writes = np.zeros((ticks, 19))
    writes[:, 0], writes[:, 1] = 1, target[:, 1]
    writes[:, 7:] = request
    writes[:pos, 7:] *= 20.
    torque = np.zeros((ticks, 39))
    torque[:pos, 3:15] = torque[:pos, 15:27] = writes[:pos, 7:]
    terminal = np.zeros((ticks-pos, 39))
    terminal[:, 0] = k[pos:]
    phases = np.where(k < release, "walk", np.where(k < pos, "zero", "hold"))
    reaction = np.zeros((ticks, 4, 3))
    reaction[:, :, 2] = rows[1:, 10:14]
    ground = case["gen2_surface"]
    material = np.where(rows[:-1, 44:56:3] >= ground["offset_m"], ground["after"], ground["before"])
    feedback = np.zeros((ticks, 52))
    feedback[:, :3], feedback[:, 12:16] = rows[:-1, 56:], rows[:-1, 10:14]
    return dict(case=json.dumps(dict(stage(case, mask), boot=True)), fault="", rows=rows,
                write=writes, pressure_pair=np.zeros((ticks, 24)), trace=torque,
                terminal_trace=terminal, robust_targets=target, robust_policy_raw=raw,
                robust_phase=phases, robust_feedback=feedback, rl_checkpoint="a"*64,
                arm_measured=np.zeros((ticks, 12)), rl_sensors=np.zeros((ticks, 26)),
                gen2_material=material, gen2_reaction=reaction, mu=np.full(4, .8),
                stand=np.zeros(12), arm0=np.zeros(14), history0=np.zeros(237),
                prep=np.zeros(5), boot=True, boundary=np.zeros(3), attempts=np.zeros(0),
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (ticks, 1)),
                stages=np.append(phases, "hold"), ms=np.zeros((ticks, 5)))


@pytest.mark.parametrize("release,mask,first,count", [
    (64, "off_walk", 0, 8), (65, "off_walk", 0, 9),
    (64, "off_prebrake", 16, 24), (65, "off_prebrake", 18, 24),
    (64, "off_decel", 64, 12), (65, "off_decel", 66, 12),
    (64, "off_land", 88, 138), (65, "off_land", 90, 138),
])
def test_intervention_only_on_even_decisions(release, mask, first, count):
    case = scene(release)
    result = divergence.isolate(trace(case), trace(case, mask), mask)
    assert result["matched_prefix"] and result["decisions"] == count
    assert result["first_mask"] == result["first_write"] == first
    assert result["write_offset"] == first-release
    assert result["next_tick"] and result["response_offset"] == first+1-release


@pytest.mark.parametrize("field,index,error", [
    ("robust_policy_raw", (65, 0), "odd tick"),
    ("robust_targets", (65, 2), "unlogged intervention"),
    ("robust_targets", (66, 26), "different base"),
    ("rows", (66, 12), "unpaired prefix rows"),
    ("write", (65, 7), "no actual phase"),
    ("gen2_material", (65, 2), "unpaired prefix gen2_material"),
    ("gen2_reaction", (65, 0, 2), "unpaired prefix gen2_reaction"),
    ("arm_measured", (65, 0), "unpaired prefix arm_measured"),
    ("rl_sensors", (66, 1), "unpaired prefix rl_sensors"),
    ("robust_feedback", (66, 1), "unpaired prefix robust_feedback"),
    ("rows", (0, 10), "different initial state"),
    ("rows", (88, 57), "different initial state or controls"),
])
def test_reject_invalid_pair_or_mask(field, index, error):
    case = scene()
    other = trace(case, "off_decel")
    other[field][index] += .1
    with pytest.raises(ValueError, match=error):
        divergence.isolate(trace(case), other, "off_decel")


def test_unverified_parent_and_no_effect_cannot_count_as_interventions():
    case = scene()
    original, other = trace(case), trace(case, "off_decel")
    with pytest.raises(ValueError, match="different intervention"):
        divergence.isolate(dict(original, rl_checkpoint="b"*64), other, "off_decel")
    with pytest.raises(ValueError, match="different intervention"):
        divergence.isolate(original, other, "off_land")
    with pytest.raises(ValueError, match="no actual phase"):
        divergence.isolate(original, dict(other, write=original["write"]), "off_decel")


def test_first_request_is_distinct_from_write_and_response():
    case = scene()
    original, other = trace(case), trace(case, "off_decel")
    # Both PD requests saturate at the same limit for the first decision.
    for z in (original, other):
        z["pressure_pair"][66:68, :12] = 2.
        z["robust_targets"][66:68, 26:] += 2.
        z["trace"][66:68, 3:15] = 20.*z["robust_targets"][66:68, 38:]
        z["trace"][66:68, 15:27] = z["write"][66:68, 7:] = 23.5
    other["rows"][67, 10] -= 1
    other["gen2_reaction"][66, 0, 2] -= 1
    other["robust_feedback"][67, 12] -= 1
    with pytest.raises(ValueError, match="unsupported response"):
        divergence.isolate(original, other, "off_decel")
    other["rows"][70, 10] += 20
    other["rows"][71, 10] += 21
    other["rows"][70:72, 4] = [1., 1.1]
    result = divergence.isolate(original, other, "off_decel")
    assert (result["first_mask"], result["first_write"], result["first_response"]) == (66, 68, 70)
    assert not result["next_tick"] and result["first_load_20N"] == result["first_tilt_1deg"] == 71


def test_describe_reads_load_after_each_step_and_keeps_early_fault():
    case = scene()
    z = trace(case)
    # Stop two samples short of the requested horizon. An abort has no Stand verdict.
    for key in ("rows", "robust_phase", "write", "trace", "terminal_trace",
                "pressure_pair", "robust_targets"):
        z[key] = z[key][:-2]
    z["fault"] = "body_envelope"
    z["rows"][65, 10:14] = [0., 0., 90., 90.]
    z["rows"][89, 10:14] = [100., 100., 0., 0.]
    score = dict(ticks=363, release=65, passed=False, fault=z["fault"],
                 first_violation=363, reason=z["fault"])
    result = divergence.describe(z, score, {})
    assert result["position"] == 89 and "stand" not in result
    assert result["rear_share"] == pytest.approx((23*80)/(24*200))
    assert result["phases"] == [dict(phase="zero", start=0, ticks=24),
                                dict(phase="hold", start=24, ticks=274)]
    assert list(result["peak_mrad"].values()) == [5.]*4
    z["rows"][66:90, 10:14] = 0.
    with pytest.raises(ValueError, match="no support"):
        divergence.describe(z, score, {})
    z["rows"][66, 0] += 1
    with pytest.raises(ValueError, match="timeline"):
        divergence.describe(z, score, {})
