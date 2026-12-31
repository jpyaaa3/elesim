"""Resume the paired stage-three block at each branch's own v11 checkpoint.

The first two signed updates retain their sealed worker and receipts. The
next four use the measured leg controller on both branches including nominal
and retention trials. No role, scene label or payload flag selects feedback.
"""
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_gen2_stage_two_dispatch import IMAGE
from .go2_gen2_surface_admission import _finished, _receipt, admit_field
from .go2_gen2_surface_evidence import check_worker, specimen, support, worker_inputs
from .go2_gen2_surface_schedule import INITIAL, SEEDS, UPDATES, digest, signed


EARLY = {
    "joint413": ("v2-surface419", "818deb3350697a362f8a2c87c9ac9dcdcf3d4e9c85dcc7eb937d630cc92ab505"),
    "buffer370": ("v2-surface375", "027e0f91cbbf1c66be4afbed9c8e1bd7930051908f91838a071edcd58de45924"),
    "brace355": ("v2-surface364", "db63afcb4458d9c01d9f95e4c49bc2bb7787cb402a2ec256ad869be67f2fa2f9"),
    "bound320": ("v2-surface343", "effb0ead8aeb2e1c09f571eb94d7c5715917e6e4d2b205f5e20dec93a431c3e5"),
    "first248": ("v2-surface255", "effe6c11d01c8d1eaeb39076aaa3e0ff19709b2726090816a7e111e07d1fe28e"),
    "smooth248": ("v2-surface256", "06dbef034e4e82f41265628d333e6510a98c65729bfa25345d4fbfe33388f3a2"),
}
ALLOCATION = "3747d4d167bc4e3ca19f94ae188e68dbd1833f4ef7f8b74bb76d11767028fb12"


def tasks(seed, update, *, field):
    require(field in EARLY and seed in SEEDS and type(update) is int and 0 <= update < len(UPDATES),
            "unknown surface group")
    return {tag: f"surface-{field}-{UPDATES[update].name}-{tag}"
            for tag in ("nom"+str(seed), "dr"+str(seed))}


def practice(root, seed, index):
    folder = root/"v2-audit231"
    manifest = read(checked_path(folder, "allocation.json", ALLOCATION))
    name = f"{seed}-{UPDATES[index].name}.json"
    return read(checked_path(folder, name, manifest["inputs"][name]["sha256"]))


def early(root, field):
    """Both seeds must finish floor and reversal before touching a moving load."""
    folder, pin = EARLY[field]
    kit = root/folder
    _finished(kit)
    _receipt(kit, "preflight.ok", pin=pin)
    pins = _receipt(kit, "updates.ok")
    require(set(pins) == {f"{s}-{g.name}.ok" for s in SEEDS for g in UPDATES[:2]},
            "missing paired floor or reversal receipt")
    return kit


def _successor(root, folder, auth, parents, seed, index, field, load_pin):
    """Rebuild the signed plan and match it to the actual chain of custody."""
    group = UPDATES[index]
    label = f"{seed}-{group.name}"
    stamp = _receipt(folder, label+".ok")
    jobs = tasks(seed, index, field=field)
    prep = "prepare-"+label+".json"
    reg = read(checked_path(folder, prep, stamp[prep]))
    report = read(checked_path(folder, label+".json", stamp[label+".json"]))
    plans = signed(practice(root, seed, index), seed, index, parents)
    require(reg["jobs"] == jobs and reg["parents"] == {k: str(v) for k, v in parents.items()}
            and reg["plans"] == {k: digest(p) for k, p in plans.items()}
            and all(reg[k] == auth[k] for k in ("gpu_uuid", "device", "source", "screen",
                                                "checked_sha256", "approval_sha256",
                                                "promotion_sha256", "physical_sha256"))
            and (("support_sha256" not in reg) if index < 2 else reg["support_sha256"] == load_pin),
            "wrong registered predecessor")
    require(report["seed"] == seed and report["update"] == index and report["training_only"] is True
            and report["promote"] is False and report["registration_sha256"] == stamp[prep]
            and report["promotion_sha256"] == auth["promotion_sha256"]
            and set(report["branches"]) == set(jobs), "missing paired update")
    outputs = {}
    for tag, job in jobs.items():
        branch = report["branches"][tag]
        base = "jobs-"+job
        plan = job+"/plans/d2.json"
        state = read(checked_path(root, base+"/state.json", stamp["../"+base+"/state.json"]))
        verified = state["verified"]
        manifest = base+"/optimized/manifest.json"
        receipt = base+"/optimized/work/trials/receipt.json"
        data = read(checked_path(root, receipt, stamp["../"+receipt]))
        out = f"{tag}-v{INITIAL+index+1}.npz"
        require(state["training"] is True and state["promote"] is False
                and state["gpu"] == auth["gpu_uuid"] and state["registration"] == stamp[prep]
                and state["promotion"] == auth["promotion_sha256"]
                and verified["manifest"] == stamp["../"+manifest]
                and verified["result"] == stamp["../"+receipt] and data["accepted"] is True
                and branch["parent"] == fingerprint(parents[tag])
                and branch["plan"] == reg["plans"][tag] == stamp["../"+plan]
                and branch["output"] == branch["gradient"]["sha256"] == data["files"][out]
                and branch["gradient"]["steps"] == branch["account"]["executed_ticks"] == group.budget
                and branch["gradient"]["effective"] > 0,
                "incomplete or unpaired predecessor "+tag)
        outputs[tag] = checked_path(root, base+"/optimized/work/trials/results/"+out, branch["output"])
    return outputs


def inputs(root: Path, kit: Path, seed, update, *, field, approval_pin, load_pin):
    """Return plans only after rechecking stage two, physical inputs and lineage."""
    jobs = tasks(seed, update, field=field)
    require(update >= 2 and kit.parent == root and not kit.is_symlink(), "invalid continuation")
    original = early(root, field)
    baseline = tasks(seed, 0, field=field)
    auth = admit_field(root, root/baseline["dr"+str(seed)], SEEDS.index(seed)+1, field, approval_pin)
    proof = read(checked_path(kit, "support.json", load_pin))
    require(proof == support(root, field), "changed loaded support evidence")
    reference, _ = specimen(root, proof["tag"])
    parents = {k: auth["parents"][str(seed)] for k in jobs}
    for index in (0, 1):
        parents = _successor(root, original, auth, parents, seed, index, field, load_pin)

    paired = dict(auth, support_sha256=load_pin)
    for index in range(2, update+1):
        for job in tasks(seed, index, field=field).values():
            work = root/job
            require(not work.is_symlink() and work.is_dir(), "indirect continuation worker")
            acquisition = worker_inputs(work)
            check_worker(reference, acquisition, proof["pitch_feedback"])
            actual = digest([acquisition, auth["gpu_uuid"], IMAGE])
            require(actual == paired.setdefault("continuation_sha256", actual),
                    "surface controller changed between updates or branches")
        paired["physical_sha256"] = paired["continuation_sha256"]
        if index != update:
            parents = _successor(root, kit, paired, parents, seed, index, field, load_pin)
    cases = practice(root, seed, update)
    return jobs, paired, parents, cases, signed(cases, seed, update, parents)
