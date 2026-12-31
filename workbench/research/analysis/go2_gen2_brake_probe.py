"""Paired diagnostic for the two public loaded forward-turn releases.

Only the two learned policies run first. A successful diagnostic can justify
collecting controls, never a stage promotion or an independent test claim.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_gen2_functional_stop import analyze
from .go2_gen2_landing_replay import audit_file
from .go2_gen2_pair import GPU, STAND
from .go2_gen2_dynamics import STAND_FILE
from .go2_robust_acceptance_registry import read, require
from .go2_robust_acceptance_trials import rescore
from ..support.go2_gen2_criteria import registered


ACTORS = ("dr226101", "dr226102")
RELEASES = ("A-load_arm-WQ-0", "A-load_arm-WQ-1")
NAMES = frozenset(f"{actor}-{case}" for actor in ACTORS for case in RELEASES)
# The nominal command and start hashes are identical. The arm trajectory
# (including its load certificate) is part of the public input identity.
PUBLIC = {
    RELEASES[0]: "d6b3b2041476ca8768620afbfc9c8c98ee0538cf99d33e75fcf41dc548358cdf",
    RELEASES[1]: "7db3695a0864f0660112d4de388248f4f7b8a2ec46724e15cae1d00da6c86299",
}


def _public_pin(row):
    return sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _low_support(after):
    low = (after[:, 12:14] <= 5.).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, low, False]))
    return dict(hind_low_ticks=int(low.sum()),
                longest_hind_low=int((edges[1::2]-edges[::2]).max(initial=0)),
                first_hind_low=int(edges[0])+1 if edges.size else None)


def _score(raw, stop):
    """Keep every non-Stand violation, even after an earlier Stand miss."""
    require(raw["criteria_version"] == 2 and stop["profile"] == raw["profile"] == "random"
            and raw["ticks"] == stop["ticks"] and raw["release"] == stop["release"]
            and raw["fault"] == stop["fault"], "different physical clocks")
    reasons = {reason for _, reason in raw["violations"]}
    require((raw["status"] == "PASS") == (not reasons), "inconsistent raw verdict")
    nonstand = {reason for tick, reason in raw["violations"]
                if tick <= raw["release"] or reason not in {"home100", "stand_revoked"}}
    writer = stop["final_writer"]
    safe = bool(stop["complete"] and not raw["fault"] and raw["independent"]
                and raw["solver_free"] and stop["first_excess_tick"] is None
                and not any(stop[k]["ticks"] for k in ("recovery", "reposition", "low_body", "support_loss"))
                and writer and writer["owner"] == 2 and not writer["non_single"]["ticks"]
                and not nonstand)
    return dict(no_other_failure=safe, other_reasons=sorted(nonstand),
                functional_pass=safe and stop["functional"]["ok"],
                strict_pass=safe and stop["strict"]["ok"] and not reasons)


def summarize(records):
    require(set(records) == NAMES, "incomplete two-seed diagnostic")
    require(len({v["sha256"] for v in records.values()}) == len(NAMES),
            "duplicate physical evidence")
    for scene in RELEASES:
        one, two = (records[f"{actor}-{scene}"] for actor in ACTORS)
        require(one["identity"] == two["identity"]
                and one["public_sha256"] == two["public_sha256"] == PUBLIC[scene],
                "unpaired or duplicated physical evidence")
    counts = {name:sum(row[name] for row in records.values())
              for name in ("functional_pass", "strict_pass")}
    return dict(**counts, collect_controls=counts["functional_pass"] == len(NAMES),
                records=records, public_arm_paths=len(RELEASES),
                analysis_only=True, training=False, promote=False)


def inspect(root: Path, job: str, reference, cohort, profile):
    """Verify the registered acquisition against the original 500 g release."""
    plan = root / job / "plans"
    run = root / ("jobs-" + job) / "optimized"
    trials = run / "work/trials"
    manifest = read(run / "manifest.json")
    require(manifest["accepted"] and manifest["complete"]
            and manifest["executor"]["gpu_uuid"] == GPU
            and sha256(STAND_FILE.read_bytes()).hexdigest() == STAND, "unverified acquisition")
    plan_hash = sha256((plan / "d2.json").read_bytes()).hexdigest()
    require(plan_hash == manifest["inputs"]["cases"]["."]["sha256"], "changed physical plan")
    files = read(trials / "receipt.json")["files"]
    samples = read(plan / "d2.json")
    scenes = read(plan / "public.json")
    require({c["name"]:_public_pin(c) for c in scenes} == PUBLIC, "changed public arm path")
    public = {c["name"]:registered(c) for c in scenes}
    require(set(public) == set(RELEASES) and len(scenes) == 2 and len(samples) == len(files)
            and set(files) == {p.name for p in (trials / "results").glob("*.npz")}
            and len(samples) == len({row["name"] for row in samples})
            and {row["name"] for row in samples} == set(cohort)
            and NAMES <= set(cohort), "missing or substituted trials")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    results = {}
    for case in samples:
        key = case["name"]
        if key not in NAMES:
            continue
        actor, scene = key.split("-", 1)
        path = trials / "results" / (key + ".npz")
        pin = files[path.name]
        payload = case["gen2_carry"]["expected"]
        require(case == dict(public[scene], name=key, gen2_screen=actor,
                             gen2_stage_two=True, robust=case["robust"]),
                "unpaired arm path, load or command")
        require(case["gen2_screen"] == actor and case["tail"] == 300
                and payload["mode"] == "H" and payload["payload"]["mass_kg"] == .5
                and cohort[key]["sha256"] == pin, "changed physical input or output")
        replay = audit_file(path, pin, stand, profile=profile)
        raw = rescore(path, public[scene], stand, "candidate", v2=True)
        identity = [raw[k] for k in ("initial_hash", "command_hash", "environment_hash", "release")]
        require(identity == reference[key]["identity"] == cohort[key]["identity"]
                and raw["status"] == cohort[key]["motion"], "different motion trial")
        with np.load(path, allow_pickle=False) as z:
            require(str(z["plan_hash"]) == plan_hash and str(z["rl_checkpoint"]) == case["robust"]["sha256"],
                    "changed actor or plan")
            stop = analyze(case, z, stand)
            after = z["rows"][case["n"]+1:]
            support = _low_support(after)
        verdict = _score(raw, stop)
        if not cohort[key]["bounded"]:
            verdict.update(no_other_failure=False, functional_pass=False, strict_pass=False)
            verdict["other_reasons"].append("transport")
        require(verdict["strict_pass"] == cohort[key]["passed"], "different v2 verdict")
        results[key] = dict(**verdict, **support, sha256=pin, identity=identity,
                            public_sha256=PUBLIC[scene], stop=stop, replay=replay,
                            brake_peak_mm=raw.get("brake_peak_mm"),
                            brake_slip_mm=raw.get("brake_slip_mm"),
                            brake_net_deg=raw.get("brake_net_deg"))
    return summarize(results)
