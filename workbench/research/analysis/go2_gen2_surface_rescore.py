"""Re-score one completed role265 panel stopped by the old hold-trace check.

Run in a separate copy of the selected scorer with ROOT INDEX. Only the
original public v9 captures are read. The transport JSON goes to stdout.
This module cannot launch a worker, seal a probe or authorize training.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

from .go2_gen2_hind_support import compare
from .go2_gen2_support_choice import choose
from .go2_gen2_surface_role_audit import audit
from .go2_gen2_surface_settle_pair import _ledger
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..experiments.go2_gen2_surface_roles import KEYS, V9
from ..support.go2_gen2_stage_two_dispatch import GPUS


PREFLIGHT = "21584cb06e608242c85f4c16098228e9fcbbe06fc85e4798e3623a6e9ec2b9fd"
TAGS = {lane+"259"+device for lane in ("reach", "toe", "level") for device in "fs"}
ANALYSIS = Path(__file__).parent


def _file(root, name):
    path = root/name
    require(path.is_file() and not path.is_symlink(), f"missing original {name}")
    return checked_path(root, name, fingerprint(path))


def _check(kit, ledger, names):
    pins = _ledger(ledger, names)
    for name, pin in pins.items():
        if name.startswith("../"):
            checked_path(kit.parent, name[3:], pin)
        else:
            checked_path(kit, name, pin)
    return pins


def _selection(root):
    kit = root/"v2-role265"
    old = root/"v2-support260"
    require(_file(kit, "run.rc").read_text().strip() == "1"
            and _file(old, "run.rc").read_text().strip() == "0", "not a failed role265 review")
    preflight = checked_path(kit, "preflight.ok", PREFLIGHT)
    pins = _check(kit, preflight, {
        "files.sha256", "sources.sha256", "basis.json", "../v2-support260/preflight.ok",
        "../v2-panel261/review.ok", *(t+suffix for t in TAGS for suffix in (".json", ".ok")),
        *(f"{name}{i}.json" for i in range(4) for name in ("public", "d2"))})
    # The pinned script inventory includes the old failing verifier. Keep
    # that snapshot intact even though replay uses a new verifier.
    files = kit/"files.sha256"
    original = _check(kit, files, {line.split()[1] for line in files.read_text().splitlines()})
    checked_path(ANALYSIS, "go2_gen2_stand_trim.py", original["replay.py"])
    for name in ("hind_support", "support_choice", "surface_settle_pair", "surface_role_audit"):
        module = f"go2_gen2_{name}.py"
        checked_path(ANALYSIS, module, original[module])

    choice = read(_file(kit, "choice.json"))
    tag = choice["candidate"]
    require(tag in TAGS, "unknown role265 support")
    _check(kit, _file(kit, "selection.ok"), {
        "selected-gpu", "support.json", "choice.json", "stage.sha256",
        "../v2-support260/review.ok", tag+".ok"})
    _check(kit, kit/(tag+".ok"), {tag+".json", *(
        f"../v9probe264{tag}0/plans/{name}.json" for name in ("d2", "public"))})
    field = _file(old, "chosen-field").read_text().strip()
    device = read(kit/(tag+".json"))
    gpu = 2 if tag.endswith("f") else 1
    require(GPUS.get(device["gpu_uuid"]) == gpu and device["weights"] == V9
            and (kit/"selected-gpu").read_text().strip()
            == _file(old, "selected-gpu").read_text().strip() == str(gpu),
            "wrong device or actor source")
    support = compare(root, "level259", "both")
    require(digest(support) == digest(read(kit/"support.json"))
            and digest(choose(support, field)) == digest(choice)
            and support["studies"][tag]["gpu"] == device["gpu_uuid"], "different D2 choice")
    return tag, device, pins


def _failure(root, tag, index, trial):
    kit = root/"v2-role265"
    for path in (kit/"review.ok", kit/f"probe{index}.ok", root/("jobs-"+trial)/"transport.json"):
        require(not path.exists() and not path.is_symlink(), "existing role265 result")
    log = _file(kit, f"review{index}.log").read_text().splitlines()
    servo = kit/tag/"workbench/research/analysis/go2_gen2_surface_servo.py"
    frames = [line.strip() for line in log if line.startswith('  File "')]
    require(log.count("Traceback (most recent call last):") == 1
            and frames[:1] == [f'File "{kit}/review.py", line 43, in <module>']
            and frames[-2:] == [f'File "{servo}", line 51, in verify_servo',
                                f'File "{servo}", line 16, in _matrix']
            and '    motor = _matrix(z, "terminal_trace", (n-count, 39))' in log
            and log[-1] == "ValueError: invalid terminal_trace timeline",
            "unrecognized role265 failure")


def _capture(root, trial, tag, device):
    job = root/("jobs-"+trial)
    state = read(_file(job, "state.json"))
    proof = state["verified"]
    require(state["job"] == proof["job"] == "optimized"
            and state["experiment"] == "v9probe264" and state["gpu"] == device["gpu_uuid"]
            and state["analysis_only"] is True and state["training"] is state["promote"] is False
            and 0 < state["started"] <= state["finished"], "incomplete role265 capture")
    manifest = read(checked_path(job, "optimized/manifest.json", proof["manifest"]))
    receipt = read(checked_path(job, "optimized/work/trials/receipt.json", proof["result"]))
    require(manifest["accepted"] is manifest["complete"] is receipt["accepted"] is True
            and len(receipt["files"]) == 56, "unverified physical panel")
    # The role-specific finish and preload differ between the six snapshots.
    # Replaying them with the checkout's default controller would be invalid.
    modules = ["go2_compound_finish", "go2_repair_finish", "go2_gen2_pitch_support",
               "go2_gen2_floor_gap", "go2_gen2_stance_load", "go2_gen2_surface_roles"]
    if not tag.startswith("reach"):
        modules.append("go2_gen2_landing_preload")
    research = manifest["inputs"]["research"]
    for module in modules:
        name = module+".py"
        checked_path(ANALYSIS.parent/"experiments", name, research[name]["sha256"])
    return receipt["files"]


def _result(report, trial, index, device, plan, files):
    require(report["trial"] == trial and report["version"] == 9 and report["panel"] == index
            and report["bundle"] == device["screen_bundle"] and report["plan"] == plan
            and report["weights"] == V9 and report["public_only"] is report["analysis_only"] is True
            and report["training"] is report["promote"] is False, "mismatched public replay")
    roles = report["records"]["friction_load_arm"]
    require(set(roles) == {"base", "off226101", "off226102", *V9}, "missing role")
    affected = False
    for role, rows in roles.items():
        require(set(rows) == {f"surface3-carry-{index}-{key}" for key in KEYS}, "wrong panel")
        for name, row in rows.items():
            require(row["sha256"] == files[f"{role}-{name}.npz"], "wrong physical trace")
            servo = row["transport"]["servo"]
            if role == "base" or role.startswith("off"):
                require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0,
                        "active control residual")
            if row["fault"] == "unloaded_stand":
                # verify_servo has already reconstructed the missing damping
                # tick from the actual Stand write, actor and four foot loads.
                require(row["execution"] == "aborted" and row["status"] == "FAIL"
                        and row["passed"] is False and servo["position_ticks"] > 0,
                        "hold interruption must remain a failure")
                affected = True
    require(affected, "no verified hold interruption")
    return report


def rescore(root, index):
    """Return the original public transport schema, never modifying evidence."""
    require(type(index) is int and index in range(4), "invalid panel index")
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), "unexpected evidence root")
    tag, device, pins = _selection(root)
    trial = f"v9probe264{tag}{index}"
    _failure(root, tag, index, trial)
    for name in ("d2", "public"):
        checked_path(root, f"{trial}/plans/{name}.json", pins[f"{name}{index}.json"])
    files = _capture(root, trial, tag, device)
    parents = {key: str(checked_path(root,
               f"jobs-upper112-edge-{key}/optimized/work/trials/results/{key}-v9.npz", pin))
               for key, pin in V9.items()}
    report = audit(root, trial, index, device, parents, version=9, pitch_feedback=tag.startswith("level"))
    return _result(report, trial, index, device, pins[f"d2{index}.json"], files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int, choices=range(4))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(rescore(args.root, args.index), sort_keys=True, allow_nan=False))
    except (ValueError, AssertionError, OSError, KeyError, TypeError, IndexError, BadZipFile) as error:
        print(f"Rejected role265 replay: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
