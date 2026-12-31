"""Rear support timing on measured physics ticks, including interrupted stops."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_hind_support as hind
from workbench.research.analysis.go2_gen2_surface_settle_pair import Panel


def _trace(n=50):
    rows = np.zeros((n, 59))
    rows[:, 0] = np.arange(n)
    rows[:10, 56] = .8
    rows[:, 10:12] = 94.
    rows[:, 5] = .25*rows[:, 0]
    return rows


def test_at_release_and_actual_end_of_24_ticks():
    rows = _trace()
    rows[10, 12:14] = [9., 11.]
    rows[33, 12:14] = 20.
    rows[34, 12:14] = [3., 4.]
    rows[35:38, 13] = 33.
    result = hind.measure(rows, 10)
    assert result["release"] == dict(tick=10, pitch_deg=2.5, rl_n=9., rr_n=11., rear_n=20.)
    assert result["after_24"] == dict(tick=34, pitch_deg=8.5, rl_n=3., rr_n=4., rear_n=7.)
    # The pair sum of 7 N is insufficient when neither foot carries >5 N.
    assert result["first_support_from_24"] == dict(start_tick=35, confirmed_tick=36,
                                                  from_release_ms=250, observed_samples={"RR": 3})
    assert result["longest_loss_samples"] == 22


def test_reload_rejects_one_tick_spikes_and_alternating_feet():
    rows = _trace()
    rows[10:12, 12] = 30.
    rows[12, 12:14] = 5.
    rows[13, 12] = 20.
    rows[14, 13] = 20.
    rows[16:20, 12] = 20.
    rows[16:18, 13] = 20.
    result = hind.measure(rows, 10)
    assert result["first_loss_tick"] == 12
    assert result["first_reload"] == dict(start_tick=16, confirmed_tick=17,
                                         from_release_ms=60, observed_samples={"RL": 4, "RR": 2})
    assert result["first_support_from_24"] is None


def test_support_without_a_loss_is_not_a_reload():
    rows = _trace()
    rows[:, 12] = 6.
    result = hind.measure(rows, 10)
    assert result["first_loss_tick"] is result["first_reload"] is None
    assert result["first_support_from_24"]["start_tick"] == 34
    assert result["longest_loss_samples"] == 0


@pytest.mark.parametrize("n", [6, 10, 11, 34, 35])
def test_terminal_sample_and_early_guard_never_fabricate_a_reload(n):
    rows = _trace(n)
    rows[-1, 12] = 60.
    result = hind.measure(rows, 10)
    assert (result["release"] is None) == (n <= 10)
    assert (result["after_24"] is None) == (n <= 34)
    assert result["first_support_from_24"] is result["first_reload"] is None
    assert result["last_observed_tick"] == n-1


@pytest.mark.parametrize("column,value", [(0, 0.), (5, np.nan), (13, -1.), (58, .8)])
def test_corrupt_evidence(column, value):
    rows = _trace()
    rows[11, column] = value
    with pytest.raises(ValueError):
        hind.measure(rows, 10)


def _store(root, path, contents):
    file = root/path
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(contents if isinstance(contents, str) else json.dumps(contents))
    return hind.fingerprint(file)


def _support_lane(root, parent, *, changed_model=False):
    job = "jobs-reach259f1"
    data = job+"/optimized/work/trials"
    report = "v2-support260/reach259f-1"
    cases = [dict(name="probe", key="WE", scene="scene")]
    plan = _store(root, "reach259f1/plans/d2.json", cases)
    raw = _store(root, data+"/results/probe.npz", "unopened sample")
    files = {"../reach259f1/plans/d2.json": plan}
    receipt = _store(root, data+"/receipt.json", dict(accepted=True, files={"probe.npz": raw}))
    files["../"+data+"/receipt.json"] = receipt
    physical = dict(research={"moving": True}, model="robot")
    meta = dict(inputs=dict(physical, cases={".": {"sha256": plan}}), complete=True, accepted=True,
                executor=dict(gpu_uuid="GPU", roles=dict(sim=dict(image_id="sim"))),
                artifacts={"work/trials/results/probe.npz": {"sha256": raw}})
    path = job+"/optimized/manifest.json"
    manifest = _store(root, path, meta)
    files["../"+path] = manifest
    files["../"+job+"/state.json"] = _store(root, job+"/state.json", dict(
        gpu="GPU", experiment="reach259f", analysis_only=True, promote=False,
        verified=dict(manifest=manifest, result=receipt)))
    files["reach259f-1.json"] = _store(root, report+".json", dict(
        analysis_only=True, promote=False, training=False, plan=plan,
        prior="gap257", field="first248", scope="public D2 exposure only",
        device=dict(gpu_uuid="GPU", screen_bundle=hind.digest([physical, "GPU", "sim"])),
        results=dict(WE=dict(scene="scene", paired_with=parent, sha256=raw))))
    ledger = "".join(f"{pin}  {name}\n" for name, pin in files.items())
    pins = {"reach259f-1.ok": _store(root, report+".ok", ledger)}
    if changed_model:
        meta["inputs"]["model"] = "different"
    _store(root, "jobs-gap2571/optimized/manifest.json", meta)
    prior = Panel(plan, cases, {"WE": {"sha256": "parent"}}, {}, "GPU", "plant", "controller")
    return root, pins, "reach259f", "first248", 1, "gap257", prior


def test_selected_brake_and_parent_receipt_are_pinned(tmp_path):
    args = _support_lane(tmp_path, "parent")
    panel = hind._lane(*args)
    assert panel.records["WE"]["paired_with"] == "parent"
    panel.files["WE"].write_text("tampered")
    with pytest.raises(ValueError, match="fingerprint"):
        hind._lane(*args)


def test_no_comparison_across_changed_scene_or_plant(tmp_path):
    with pytest.raises(ValueError, match="unpaired"):
        hind._lane(*_support_lane(tmp_path, "not-the-parent"))
    with pytest.raises(ValueError, match="physics"):
        hind._lane(*_support_lane(tmp_path, "parent", changed_model=True))


def test_missing_study_has_no_partial_output(tmp_path, capsys):
    assert hind.main([str(tmp_path), "--mode", "H", "--through", "level259"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "Incomplete D2 rear" in out.err
