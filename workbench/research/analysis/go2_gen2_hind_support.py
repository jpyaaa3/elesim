"""Read paired D2 practice traces for rear support at brake onset and ramp end.

Run with ROOT --mode H --through level259 for the wrap-only comparison.
The terminal state is a physical sample. State k precedes motor write k.
Reload here is a measurement on the physical clock, independent of sensor
delay and controller landing confirmation. No result authorizes promotion.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .go2_gen2_surface_settle_pair import _episode, _ledger, _panel
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require


STUDIES = ("basis238", "gap257", "reach259", "toe259", "level259")
PANELS = {"G": (0, 2), "H": (1, 3), "both": (0, 1, 2, 3)}
RAMP = 24


def measure(rows, release):
    """Use the same foot >5 N on two consecutive samples to reject impulses."""
    require(rows.ndim == 2 and rows.shape[1] == 59 and len(rows) > 0
            and type(release) is int and release > 0 and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(len(rows)))
            and (rows[:, 10:14] >= 0).all(), "invalid sampled states")
    require(len(rows) <= release or (rows[release-1, 56:].any()
                                    and not rows[release:, 56:].any()), "wrong release tick")
    tail = rows[release:]
    loaded = tail[:, 12:14] > 5.
    lost = ~loaded.any(axis=1)

    def snapshot(offset):
        if offset >= len(tail):
            return None
        state = tail[offset]
        return dict(tick=release+offset, pitch_deg=float(state[5]), rl_n=float(state[12]),
                    rr_n=float(state[13]), rear_n=float(state[12:14].sum()))

    def support(start):
        pairs = loaded[start:-1] & loaded[start+1:]
        starts = np.flatnonzero(pairs.any(axis=1))
        if not starts.size:
            return None
        offset = start+int(starts[0])
        # Keep both durations in case both rear feet caught the load together.
        lengths = {leg: int(np.cumprod(loaded[offset:, i]).sum())
                   for i, leg in enumerate(("RL", "RR")) if pairs[starts[0], i]}
        return dict(start_tick=release+offset, confirmed_tick=release+offset+1,
                    from_release_ms=10*offset, observed_samples=lengths)

    losses = np.flatnonzero(lost)
    edges = np.diff(np.r_[0, lost, 0])
    spans = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return dict(release=snapshot(0), after_24=snapshot(RAMP),
                first_loss_tick=release+int(losses[0]) if losses.size else None,
                first_reload=support(int(losses[0])+1) if losses.size else None,
                first_support_from_24=support(RAMP), longest_loss_samples=int(spans.max(initial=0)),
                last_observed_tick=len(rows)-1)


def _lane(root, pins, tag, field, index, previous, prior):
    """Support260 lanes share a directory and sign each report under its tag."""
    probe = f"{tag}-{index}"
    trial = f"{tag}{index}"
    plan = f"{trial}/plans/d2.json"
    state = f"jobs-{trial}/state.json"
    base = f"jobs-{trial}/optimized"
    manifest = f"{base}/manifest.json"
    receipt = f"{base}/work/trials/receipt.json"
    paths = (plan, state, manifest, receipt)
    proof = checked_path(root, f"v2-support260/{probe}.ok", pins[probe+".ok"])
    files = _ledger(proof, {probe+".json"} | {"../"+p for p in paths})
    report = read(checked_path(root, f"v2-support260/{probe}.json", files[probe+".json"]))
    cases, run, meta, collected = (read(checked_path(root, p, files["../"+p])) for p in paths)
    entries = report["results"]
    require(files["../"+plan] == prior.plan == report["plan"] == meta["inputs"]["cases"]["."]["sha256"]
            and cases == prior.cases and set(entries) == set(prior.records)
            and report["prior"] == previous and report["field"] == field
            and prior.gpu == run["gpu"] == report["device"]["gpu_uuid"] == meta["executor"]["gpu_uuid"]
            and run["experiment"] == tag and report["scope"] == "public D2 exposure only"
            and report["training"] is report["promote"] is run["promote"] is False
            and report["analysis_only"] is run["analysis_only"] is True
            and run["verified"]["manifest"] == files["../"+manifest]
            and run["verified"]["result"] == files["../"+receipt]
            and collected["accepted"] is meta["accepted"] is meta["complete"] is True
            and len(collected["files"]) == len(cases), "different D2 practice panel")
    physical = {k: v for k, v in meta["inputs"].items() if k != "cases"}
    image = meta["executor"]["roles"]["sim"]["image_id"]
    bundle = digest([physical, prior.gpu, image])
    require(bundle == report["device"]["screen_bundle"], "different lane bundle")
    # Research code changes between lanes. Keep the physical Sim inputs and
    # image identical to the preceding, already verified panel.
    old = read(root/f"jobs-{previous}{index}/optimized/manifest.json")
    require(image == old["executor"]["roles"]["sim"]["image_id"]
            and {k: v for k, v in physical.items() if k != "research"}
            == {k: v for k, v in old["inputs"].items() if k not in ("cases", "research")},
            "different lane physics")
    raw = {}
    for c in cases:
        key = c["key"]
        row = entries[key]
        name = c["name"]+".npz"
        item = "work/trials/results/"+name
        require(row["scene"] == c["scene"] and row["paired_with"] == prior.records[key]["sha256"]
                and row["sha256"] == collected["files"][name] == meta["artifacts"][item]["sha256"],
                "unpaired support trace")
        raw[key] = checked_path(root, base+"/"+item, row["sha256"])
    return replace(prior, files=raw, records=entries, controller=bundle)


def _study(root, study, indices, previous, prior):
    lane = study in STUDIES[2:]
    folder = "v2-support260" if lane else "v2-"+study
    stamp = study[:-3]+".ok" if lane else "review.ok"
    pin = fingerprint(root/folder/stamp)
    path = checked_path(root, folder+"/"+stamp, pin)
    tag = study
    if lane:
        fields = {"first248", "smooth248"}
        selection = folder+"/chosen-field"
        field = checked_path(root, selection, fingerprint(root/selection)).read_text().strip()
        require(field in fields, "unknown brake selection")
        tag += field[0]
        names = {f"{tag}-{i}.ok" for i in range(4)} | {"selected-gpu", "chosen-field"}
        pins = _ledger(path, names)
        require(checked_path(root, selection, pins["chosen-field"]).read_text().strip() == field,
                "changed brake selection")
        panels = {i: _lane(root, pins, tag, field, i, previous, prior[i]) for i in indices}
    else:
        pins = _ledger(path, {f"probe{i}.ok" for i in range(4)} | {"selected-gpu"})
        panels = {i: _panel(root, study, i, pins) for i in indices}
    device = checked_path(root, folder+"/selected-gpu", pins["selected-gpu"]).read_text().strip()
    require(device in ("1", "2") and len({(p.gpu, p.controller, p.plant) for p in panels.values()}) == 1,
            "inconsistent devices or panels")
    return dict(tag=tag, device=device, gpu=panels[indices[0]].gpu, stamp_sha256=pin), panels


def compare(root, through="basis238", mode="both"):
    """Match the specified complete panels by immutable plan and raw parent."""
    require(through in STUDIES and mode in PANELS, "unknown study or load mode")
    root = Path(root)
    metadata, records, prior = {}, {}, {}
    previous = None
    for study in STUDIES[:STUDIES.index(through)+1]:
        info, panels = _study(root, study, PANELS[mode], previous, prior)
        tag = info["tag"]
        metadata[tag] = info
        if previous:
            same = info["gpu"] == metadata[previous]["gpu"]
            require(same == (info["device"] == metadata[previous]["device"]), "different GPU identity")
            info["same_gpu_as_previous"] = same
        for i, panel in panels.items():
            for case in panel.cases:
                key = case["key"]
                if previous:
                    require(panel.plan == prior[i].plan and panel.plant == prior[i].plant
                            and panel.records[key]["paired_with"] == prior[i].records[key]["sha256"],
                            "mismatched D2 evidence")
                name = f"{i}-{key}"
                if not previous:
                    records[name] = dict(scene=case["scene"], seed=case["seed"], key=key,
                                         mode=case["gen2_carry"]["expected"]["mode"], runs={})
                with np.load(panel.files[key], allow_pickle=False) as z:
                    result = _episode(z, case, panel)
                    metrics = measure(z["rows"], case["n"])
                records[name]["runs"][tag] = dict(metrics, **{k: result[k] for k in (
                    "passed", "delivered", "fault", "failure", "final_hold", "sha256")})
        previous, prior = tag, panels
    require(len({row["scene"] for row in records.values()}) == 8*len(PANELS[mode]),
            "duplicate or missing D2 scene")
    return dict(analysis_only=True, promote=False, training=False, mode=mode,
                studies=metadata, records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", choices=STUDIES, default=STUDIES[0])
    parser.add_argument("--mode", choices=PANELS, default="both")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(compare(args.root, args.through, args.mode), allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, IndexError, BadZipFile) as error:
        print(f"Incomplete D2 rear support evidence: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
