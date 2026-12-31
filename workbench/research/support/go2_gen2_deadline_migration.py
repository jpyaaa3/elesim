"""Authorize 1206 and its public follow-ups without replacing prior receipts."""
import os
from pathlib import Path

if __package__:
    from . import go2_gen2_deadline_fit as fit
    from . import go2_gen2_deadline_rehost as bench
    from .go2_gen2_deadline_selection import SIGNED_SERIES
else:
    import go2_gen2_deadline_fit as fit
    import go2_gen2_deadline_rehost as bench
    from go2_gen2_deadline_selection import SIGNED_SERIES


ENGINE_FILE = Path(__file__).resolve().parents[1]/"experiments/go2_gen2_matching_engine.py"
ENGINE_PIN = "b8b89f078ac587ed1f18a061c8a3bf523208c5d1ba772c7fd3336484cb21808f"
STUDIES = ("regression1189", "swing-plus", "swing-minus")
SIGNED_JOBS = {series: tuple(f"{series}{i}{j}" for i in (1, 2) for j in range(1,len(studies)+1))
               for series,studies in SIGNED_SERIES.items()}
LEAD_JOBS = SIGNED_JOBS["1216"]
COMPRESS_JOBS = SIGNED_JOBS["1218"]
RETENTION_JOBS = SIGNED_JOBS["1225"]
ONSET_JOBS = SIGNED_JOBS["1227"]
RECEIVE_JOBS = SIGNED_JOBS["1231"]
PICK_JOBS = SIGNED_JOBS["1232"]
MOMENT_JOBS = SIGNED_JOBS["1233"]
SPAN_PARENTS = {
    # Parent kit, scheduler request and signed review including migration.json.
    "121110": ("v2-control120610",
               "9e740e8de8e5834d8479cbba11a9c7b08ff55c07e93e20e73d34357420cc524b",
               "20653dfd400f03eeb02558978e781287a69f99ddb10f1f982c626b7975509b59"),
    "121120": ("v2-control120620",
               "e6987b61d54137bfabf90bb73f934edc943ebf3a010ee2fc475154ffc498495f",
               "9a6f66411b8d2659ec8155beb9c2eb107a28e39534b3e2deadd06cd6c4a74d9b"),
}


def spec(number):
    fit.require(number in SPAN_PARENTS or number in SIGNED_JOBS.get(number[:4], ())
                or number in {f"1206{i}{j}" for i in (1, 2) for j in range(3)},
                "unknown migration")
    i, j = map(int, number[-2:])
    study = "settle-span" if number in SPAN_PARENTS else STUDIES[j]
    if number[:4] in SIGNED_SERIES:
        study = SIGNED_SERIES[number[:4]][j-1]
    return dict(seed=226100+i, board=1, roles="reference" if j else "controls", study=study,
                groups={f"control{number}b{k}": p for k,p in enumerate(("m2-weak","m2-new"))})


def span_reference(base, number):
    fit.require(number in SPAN_PARENTS, "unknown settle-span pair")
    name, request, review = SPAN_PARENTS[number]
    folder, parent = base/"v2-deadline968"/name, base/name
    result = fit.read(folder/"result.json")
    fit.require(result["state"] == "verified" and result["code"] == 0
                and result["request"] == fit.pin(folder/"job.json") == request
                and result["review"] == review, "unverified 1206 controls")
    fit.checked(parent, "review.ok", review)
    record = parent/"migration.json"
    data = fit.read(record)
    fit.require(fit.pin(record) in (parent/"review.ok").read_text().split()
                and data["reproduced"] is True and data["image"] == bench.IMAGE
                and data["reference"] == "1193"+number[-2:] and len(data["rows"]) == 32
                and all(not row["changed"] and row["outcome_equal"] is True for row in data["rows"]),
                "unreproduced 1206 controls")
    return name


def lead_reference(base, number):
    fit.require(number in LEAD_JOBS, "unknown early swing pair")
    # The two signs depend independently on the same unmodified control.
    return span_reference(base, "1211"+number[4]+"0")


def compress_reference(base, number):
    fit.require(number in COMPRESS_JOBS, "unknown support compression pair")
    return span_reference(base, "1211"+number[4]+"0")


def retention_reference(base, number):
    fit.require(number in RETENTION_JOBS, "unknown hind retention pair")
    return span_reference(base, "1211"+number[4]+"0")


def onset_reference(base, number):
    fit.require(number in ONSET_JOBS, "unknown first ramp pair")
    return span_reference(base, "1211"+number[4]+"0")


def receive_reference(base, number):
    fit.require(number in RECEIVE_JOBS, "unknown receiving hind pair")
    return span_reference(base, "1211"+number[4]+"0")


def pick_reference(base, number):
    fit.require(number in PICK_JOBS, "unknown lateral foot selection")
    return span_reference(base, "1211"+number[4]+"0")


def moment_reference(base, number):
    fit.require(number in MOMENT_JOBS, "unknown support moment pair")
    return span_reference(base, "1211"+number[4]+"0")


def authorized(kit, cfg, role):
    number = kit.name.removeprefix("v2-control")
    expected = spec(number)
    root = ENGINE_FILE.parents[3]
    path = root/"inputs.json"
    fit.require(root == kit.parent/("v2-frozen"+number[:4])
                and fit.pin(path) == os.environ["GO2_REHOST_INPUTS"],
                "unexpected migration source or bindings")
    data = fit.read(path)
    frozen = data["jobs"][number]
    fit.require(data["public"] is data["input_only"] is True
                and data["sealed"] is data["promote"] is False
                and data["engine_loader"] == fit.pin(ENGINE_FILE) == ENGINE_PIN
                and data["image"] == bench.IMAGE and data["engine"] == bench.ENGINE
                and frozen["spec"] == expected == fit.read(kit/"request.json")
                and cfg["core"] == kit.name and cfg["role"] == frozen["role"]
                and role["modules"] == frozen["modules"] and role["pins"]["panels"] == frozen["plans"]
                and role["inputs"] == frozen["inputs"] and "go2_gen2_engine.py" not in role["modules"],
                "changed migration or controller")
    if number[:4] in SIGNED_SERIES:
        lookup = {"1216": lead_reference, "1218": compress_reference,
                  "1225": retention_reference, "1227": onset_reference,
                  "1231": receive_reference, "1232": pick_reference,
                  "1233": moment_reference}
        reference = lookup[number[:4]](kit.parent, number)
        score = kit.parent/reference/"scores.json"
        fit.require(kit.name == "v2-control"+number
                    and data["references"][number] == frozen["reference"] == reference
                    and frozen["reference_scores"] == fit.pin(score)
                    and frozen["reference_scores"] in (score.parent/"review.ok").read_text().split(),
                    "wrong signed probe reference")
    elif number in SPAN_PARENTS:
        fit.require(kit.name == "v2-control"+number
                    and frozen["reference"] == span_reference(kit.parent, number),
                    "wrong settle-span reference")
    elif number[-1] != "0":
        parent = kit.with_name("v2-control"+number[:-1]+"0")
        job = fit.read(kit.parent/"v2-deadline968"/parent.name/"result.json")
        fit.require(parent.name == frozen["reference"] and job["state"] == "verified" and job["code"] == 0,
                    "new comparison lacks its same-image parent")
        fit.checked(parent, "review.ok", job["review"])
        record = parent/"migration.json"
        fit.require(fit.pin(record) in (parent/"review.ok").read_text().split()
                    and fit.read(record)["reproduced"] is True, "unverified public regression")
    return frozen


def verify_acquisition(kit, top, cfg, role):
    from ..experiments import go2_gen2_matching_engine as loader
    authorized(kit, cfg, role)
    expected = dict(role["modules"], **{"go2_gen2_engine.py": ENGINE_PIN})
    fit.require(fit.read(kit/"modules.json") == expected, "changed trial loader")
    for name in cfg["groups"]:
        job = top/("jobs-"+name)
        run = job/"optimized"
        verified = fit.read(job/"state.json")["verified"]
        fit.require(fit.pin(run/"manifest.json") == verified["manifest"]
                    and bench.check_engine(top,run) == verified["engine_audit"], "unverified new engine")
        proof = fit.read(run/"manifest.json")["executor"]
        audit = fit.read(run/"work/trials/engine-audit.json")
        fit.require(proof["configured_sim_image"] == proof["roles"]["sim"]["image_id"] == bench.IMAGE
                    and proof["reference_sim_image"] == bench.PRIOR and proof["gpu_uuid"] == bench.GPU
                    and proof["rehost"] == dict(trial=name, image=bench.IMAGE, build=bench.BUILD,
                                                engine=bench.ENGINE)
                    and audit["versions"] == loader.VERSIONS and audit["patches"] == loader.PATCHES
                    and audit["reference_patches"] == loader.OLD and audit["stationary"] == loader.STATIONARY
                    and audit["loaded_native"] == loader.NATIVE and audit["native_source"] == "engine-input"
                    and audit["reverse_dry_run"] == list(loader.PATCHES), "changed installed image or engine")
    return bench.IMAGE


def compare_controls(field, original, current, source):
    """Compare physical clocks and commands. Wall time and profiling are intentionally excluded."""
    import numpy as np
    fields = ("rows", "write", "robust_targets", "rl_sensors", "arm_measured", "rl_index")
    fit.require(original.keys() == current.keys() == {"parent", "off"}, "missing original controls")
    rows = []
    for label in ("parent", "off"):
        batch = current[label]
        fit.require(len(batch) == 16 and batch.keys() == original[label].keys(), "changed scenes")
        for scene, new in batch.items():
            old = original[label][scene]
            fit.require(all(old[k] == new[k] for k in ("checkpoint", "updates", "scene", "key"))
                        and all(old["evidence"][k] == new["evidence"][k]
                                for k in ("code", "name", "plan", "engine")), "changed public plan")
            with source(field, old) as left, source(field, new) as right:
                changed = [k for k in fields if not np.array_equal(left[k], right[k], equal_nan=True)]
            same = all(old[k] == new[k] for k in ("ticks", "passed", "fault"))
            rows.append(dict(scene=scene, role=label, changed=changed, outcome_equal=same,
                             original=old["evidence"]["hash"], current=new["evidence"]["hash"]))
    return rows


def certificate(kit, result):
    from ..analysis.go2_gen2_deadline_transfer_pairs import source
    from .go2_gen2_deadline_register_pulse import REFERENCES
    old = "1193"+kit.name[-2:]
    scores = kit.parent/("v2-control"+old)/"scores.json"
    fit.require(fit.pin(scores) == REFERENCES[old]["scores"], "changed 1193 controls")
    rows = compare_controls(fit.top_of(kit), fit.read(scores)["records"], result["records"], source)
    path = kit/"migration.json"
    reproduced = all(not row["changed"] and row["outcome_equal"] for row in rows)
    fit.store(path, dict(reproduced=reproduced, image=bench.IMAGE, reference=old, rows=rows,
                         public=True, promote=False, sealed=False))
    fit.require(reproduced, "physical replay changed, retain both generations and withhold pulses")
    return path
