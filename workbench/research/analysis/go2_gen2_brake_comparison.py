"""Check the paired screen788 evidence without changing its original verdict.

The transport audit reports bounded=False for both interrupted physics and
completed trials with unconfirmed arm or payload delivery. Only an observed
protection event can explain an interruption in these summaries. An unknown
delivery cannot be credited as a comparator failure.
"""
from math import degrees, isfinite
from pathlib import Path

from .go2_gen2_brake_screen import SEEDS, screen
from .go2_robust_acceptance_registry import SHA256, checked_path, digest, fingerprint, read, require
from .go2_robust_acceptance_trials import check_condition
from ..experiments.go2_gen2_brake_roles import PUBLIC
from ..support.go2_gen2_criteria import RANDOM


def _protection(stop, replay):
    tick, fault = stop["ticks"], stop["fault"]
    if fault == "lost_support":
        return (stop["support_loss"]["first_tick"] == tick
                and stop["support_loss"]["ticks"] == 1 and tick >= 9)
    if fault == "body_envelope":
        return (stop["low_body"]["first_tick"] == tick
                or stop["worst_tilt_tick"] == tick and stop["tilt"] > degrees(.55))
    if fault != "unloaded_stand":
        return False
    hold = replay.get("hold_loss", {})
    loads = hold.get("loads_n", [])
    start = hold.get("hold_tick")
    return (replay.get("status") == "FAIL" and replay.get("fault") == fault
            and replay.get("complete") is False and replay.get("promote") is False
            and replay.get("physical_ticks") == tick and hold.get("trigger_tick") == tick-1
            and type(start) is int and stop["release"]+24 <= start < tick-1
            and len(loads) == 4 and all(isfinite(x) and x >= 0 for x in loads)
            and min(loads) <= 5 and stop["final_writer"]["mode"] == "position")


def _classify(case, motion, row):
    stop, replay = row["stop"], row["replay"]
    release, tick, fault = stop["release"], stop["ticks"], stop["fault"]
    evidence = motion["identity"]
    require(motion["sha256"] == row["sha256"] == replay["sha256"]
            and evidence == row["identity"] and SHA256.fullmatch(evidence[0])
            and tuple(evidence[1:3]) == check_condition(case, case, tail=RANDOM.tail)
            and evidence[-1] == release == case["n"] and stop["profile"] == RANDOM.name
            and type(tick) is int and 0 <= tick <= release+RANDOM.tail
            and type(fault) is str and type(motion["bounded"]) is bool,
            "different trial, input schedule or physical clock")
    complete = tick == release+RANDOM.tail and not fault
    events = [(t, reason) for t, reason in row["violations"]]
    require(all(type(t) is int and 0 <= t <= tick and type(reason) is str for t, reason in events)
            and motion["motion"] == ("FAIL" if events else "PASS")
            and motion["reason"] == min(events, default=(None, ""))[1]
            and motion["passed"] is row["official_motion_pass"]
            and motion["passed"] is (motion["bounded"] and not events)
            and stop["complete"] is complete, "inconsistent motion verdict")
    for k, field in (("strict", "precise"), ("functional", "stopped")):
        proof = stop[k]
        require(proof["observed"] == max(0, tick-release)
                and proof["required"] == RANDOM.hold and 0 <= proof["tail"] <= proof["observed"]
                and proof["margin"] == proof["tail"]-RANDOM.hold
                and proof["relapse"] is (proof["revoked_tick"] is not None)
                and proof["ok"] is row[field]
                and proof["ok"] is (complete and not proof["relapse"] and proof["margin"] >= 0),
                "inconsistent stop evidence")
    writer = stop["final_writer"]
    if (not writer or writer["tick"] != tick-1 or writer["owner"] != 2
            or writer["non_single"]["ticks"]):
        return "unverified_writer"
    if not complete:
        if (not motion["bounded"] and (tick, fault) in events and _protection(stop, replay)
                and not row["stable"] and not row["success"]):
            return "protected"
        return "unverified_interruption"
    if not motion["bounded"]:
        return "unconfirmed_delivery"
    # The separate motion audit must agree on every non-Stand violation.
    failures = {reason for t, reason in events
                if t <= release or reason not in {"home100", "stand_revoked"}}
    safe = (stop["first_excess_tick"] is None and stop["tilt"] <= RANDOM.tilt
            and not any(stop[k]["ticks"] for k in ("support_loss", "low_body", "recovery", "reposition"))
            and not failures.difference({"tracking", "yaw_leak"}))
    require(row["stable"] is safe and row["success"] is (safe and row["stopped"] and not failures)
            and not replay.get("fault") and row["reasons"] == sorted(failures),
            "inconsistent physical success")
    return "delivered"


def compare(public_rows, motion_by_name, records_by_name, *, halves=2, controls=True):
    """Recompute the shortlist and quarantine uncertain comparisons on either side."""
    original = screen(public_rows, records_by_name, halves=halves, controls=controls)
    require(set(motion_by_name) == set(records_by_name), "incomplete motion evidence")
    cases = {case["name"]: case for case in public_rows}
    held, protected = {}, {}
    for name, row in records_by_name.items():
        state = _classify(cases[name.split("-", 1)[1]], motion_by_name[name], row)
        if state == "protected":
            protected[name] = row["stop"]["fault"]
        elif state != "delivered":
            held[name] = state
    status = ("HOLD" if held else "FAIL" if original["next_step"] == "stop"
              else "PASS" if original["practical_pass"] else "PENDING")
    return dict(status=status, practical_pass=status == "PASS", held=held, protected=protected,
                next_step="review_evidence" if held else original["next_step"],
                checked=len(records_by_name), original_gate_sha256=digest(original),
                analysis_only=True, promote=False)


def _pins(path):
    pins = {}
    for line in path.read_text().splitlines():
        pin, separator, name = line.partition("  ")
        require(SHA256.fullmatch(pin) and separator and name and name not in pins,
                "invalid or repeated screen receipt")
        pins[name] = pin
    return pins


def audit_panel(folder, public, *, halves=2, controls=True, review_sha256=None):
    """Read a completed screen788 review. Pass an external review pin for provenance."""
    folder, public = Path(folder), Path(public)
    require(not public.is_symlink() and fingerprint(public) == PUBLIC, "different public panel")
    cases = read(public)
    pin = fingerprint(folder/"review.ok") if review_sha256 is None else review_sha256
    review = _pins(checked_path(folder, "review.ok", pin))
    preflight = _pins(checked_path(folder, "preflight.ok", review["preflight.ok"]))
    records, motion, bundles = {}, {}, set()
    for i in range(halves):
        for batch in (("dr", "off_prev") if controls else ("dr",)):
            name = "screen788"+batch+str(i)
            slots = _pins(checked_path(folder, name+".ok", review[name+".ok"]))
            auth = read(checked_path(folder, name+".auth.json", preflight[name+".auth.json"]))
            require(auth["trial"] == name and auth["public"] == PUBLIC
                    and SHA256.fullmatch(auth["screen_bundle"]), "wrong brake worker")
            bundles.add(digest([auth[k] for k in ("gpu_uuid", "image", "screen_bundle", "weights")]))
            a, b = name+".motion.json", name+".rows.json"
            report = read(checked_path(folder, a, slots[a]))
            rows = read(checked_path(folder, b, slots[b]))
            roles = ("dr",) if batch == "dr" else ("off", "prev")
            expected = {role+seed+"-"+case["name"] for case in cases[8*i:8*i+8]
                        for role in roles for seed in SEEDS}
            require(slots[b] == review[b] and report["analysis_only"] is True
                    and report["promote"] is False and set(report["records"]) == set(rows) == expected,
                    "wrong role or incomplete screen shard")
            records.update(rows)
            motion.update(report["records"])
    require(len(bundles) == 1, "different physical configuration")
    result = compare(cases, motion, records, halves=halves, controls=controls)
    gate = f"gate{3 if controls else halves}.json"
    require(digest(read(checked_path(folder, gate, review[gate]))) == result["original_gate_sha256"],
            "different original decision")
    return dict(result, review_sha256=pin)
