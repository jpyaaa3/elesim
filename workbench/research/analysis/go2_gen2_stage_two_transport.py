"""Reconstruct one authorized stage-two batch and score every physical role.

Run with ROOT TRIAL APPROVAL APPROVAL_SHA256 PRIOR_REVIEW PRIOR_REVIEW_SHA256.
The prior review is the admission report *before* TRIAL. A successful exit
records physical observations only. Run the admission audit on the new prefix
before dispatching any further work.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .go2_gen2_carry import analyze
from .go2_gen2_credit import compare
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, replay, verify
from .go2_gen2_stage_two_admission import LABELS, _batch_inputs, _registration, _screen
from .go2_gen2_terminal import replay_trace
from .go2_gen2_training_motion import calibration
from .go2_gen2_transport import arm_evidence
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from ..support.go2_gen2_stage_two import checkpoints
from ..support.go2_gen2_stage_two_development import registered


def tracking(z, case):
    """Independently integrate the 48-sample forward-turn correction.

    The clock advances on admitted commands only. A scheduled Stand and a
    delayed re-entry both leave the previous tracking state untouched.
    """
    rows, trace = z["rows"], z["trace"]
    n = len(z["write"])
    require(rows.shape == (n+1, 59) and trace.shape == (n, 39)
            and np.isfinite(trace).all(), "incomplete command history")
    require(("gen2_dispatch" in z) == ("gen2_restart" in case), "restart ownership")
    live = np.arange(n) < case["n"]
    if "gen2_dispatch" in z:
        dispatch = z["gen2_dispatch"]
        require(dispatch.shape == (n, 6) and np.isfinite(dispatch).all()
                and np.array_equal(dispatch[:, 0], np.arange(n)), "dispatch timeline")
        np.testing.assert_allclose(dispatch[:, 3:], trace[:, :3], atol=2.e-7, rtol=0)
        live &= dispatch[:, 1] == -1
    ticks = np.flatnonzero(live)
    command = rows[ticks, 56:59]
    gain = np.asarray(case.get("scales", [1., 1., 1.]))
    yaw = np.deg2rad(rows[ticks, 6])
    v = rows[ticks, 14:16].astype(np.float32)
    forward = v[:, 0]*np.cos(yaw) + v[:, 1]*np.sin(yaw)
    measured = np.column_stack((forward, np.zeros(len(ticks)), rows[ticks, 19]))
    shift = np.zeros(3)
    target = command.copy()
    start = 0
    for i, (vx, vy, omega) in enumerate(command):
        if vx <= 0 or vy or not omega:
            start = i+1
            shift.fill(0.)
        elif i+1-start >= 48:
            error = command[i] - measured[i-47:i+1].mean(axis=0)
            shift = np.clip(.995*shift + .01*error, -.05, .05)
            target[i] += shift
    delta = np.abs(target*gain - trace[ticks, :3])
    peak = float(delta.max(initial=0.))
    require(peak <= 2.e-7, f"unexplained cruise command error {peak}")
    return dict(ticks=len(ticks), adjusted=int(np.any(target != command, axis=1).sum()),
                maximum_error=peak)


def _reference(root, dynamic):
    baseline = root / "jobs-supporthugzero04/optimized"
    require(verify(baseline)["accepted"], "missing unloaded calibration")
    work = baseline / "work/trials"
    pin = read(work / "receipt.json")["files"]["supporthugzero.npz"]
    with np.load(checked_path(work, "results/supporthugzero.npz", pin), allow_pickle=False) as data:
        base = {k: data[k] for k in ("mass", "links", "centers", "tensors")}
    if dynamic:
        base["resistance"] = calibration(root, True)
    return base


def _measure(z, case, tag, ref, parents, base):
    from .go2_gen2_stand_trim import check

    result = (analyze(z, case, base) if "gen2_carry" in case
              else arm_evidence(z, case, base["resistance"]))
    result["trim"] = check(z, ref)
    result["tracking"] = tracking(z, case)
    if not str(z["fault"]):
        result["damping"] = replay_trace(z, ref)
    if tag != "base":
        parent = "dr"+tag[3:] if tag.startswith("off") else tag
        replay(z, Path(parents[parent]), ref["feet"])
    return result


def audit(root, trial, approval_path, approval_sha256, prior_path, prior_sha256):
    approval = read(checked_path(approval_path.parent, approval_path.name, approval_sha256))
    prior = read(checked_path(prior_path.parent, prior_path.name, prior_sha256))
    batches = _registration(root, approval)
    require(trial in batches and prior["next_trial"] == trial and prior["stop"] is False
            and prior["gpu_uuid"] == approval["gpu_uuid"], "wrong next batch")
    _screen(root, approval, {c["scene"] for cases in batches.values() for c in cases})
    parents, plan = registered(
        root / trial, registration_sha256=approval["registration_sha256"],
        weights=checkpoints(root), approval_sha256=approval_sha256,
        authorization=(prior_path, prior_sha256))
    weights = {k: fingerprint(Path(p)) for k, p in parents.items()}
    require(weights == approval["weights"], "different actors")
    for name, pin in prior["inputs"].items():
        checked_path(root, f"jobs-{name}/transport.json", pin)
    path = root / trial / "plans/d2.json"
    require(read(path) == plan and fingerprint(STAND_FILE) == STAND, "wrong plan or Stand pose")
    pin = fingerprint(path)
    job = root / ("jobs-" + trial) / "optimized"
    meta = verify(job)
    bundle = _batch_inputs(meta, approval, pin)
    expected = approval.get("screen_bundle")
    require(prior["bundle"] == (bundle if prior["inputs"] else expected)
            and (expected is None or bundle == expected), "changed physical bundle")
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(meta["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job / "work/trials/engine.json").values(), "unexpected plant")
    cases = batches[trial]
    base = _reference(root, cases[0].get("dynamic", False))

    def transport(z, case, tag, ref):
        return _measure(z, case, tag, ref, parents, base)

    result = compare(root, trial, weights, transport, previous=True)
    require(result["plan"] == pin and result["analysis_only"] is True
            and set(result["records"]) == {cases[0]["stratum"]}, "wrong transport result")
    for label, groups in result["records"].items():
        require(set(groups) == LABELS and all(set(g) == {c["name"] for c in cases}
                                             for g in groups.values()), "missing roles")
        # compare builds roles from a set. Fix serialization across processes
        # so that a retry of the same raw audit has the same digest.
        result["records"][label] = dict(sorted(groups.items()))
    result.update(promote=False, public_only=False, split=cases[0]["split"],
                  approval_sha256=approval_sha256, prior_sha256=prior_sha256, bundle=bundle)
    frozen(job.parent / "transport.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    parser.add_argument("approval", type=Path)
    parser.add_argument("approval_sha256")
    parser.add_argument("prior", type=Path)
    parser.add_argument("prior_sha256")
    args = parser.parse_args()
    try:
        report = audit(args.root, args.trial, args.approval, args.approval_sha256,
                       args.prior, args.prior_sha256)
        print(json.dumps(report["summary"], allow_nan=False))
        return 0
    except (KeyError, ValueError, OSError, TypeError, IndexError, AssertionError, BadZipFile) as exc:
        print(f"Incomplete stage-two transport: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
