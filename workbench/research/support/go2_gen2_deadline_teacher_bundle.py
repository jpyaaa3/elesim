"""In-memory 1234 paired A/D2 plans. No engine, actor file, submission or execution."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_teacher_preflight as pre
from ..analysis.go2_gen2_deadline_transfer_pairs import contents, read, require
from ..experiments.go2_gen2_deadline_contract import digest


PREFLIGHT = "960b4a63dba752735896cfde60ec0cc450d2aa9e87f52a4dcf254faf132cd218"
RECORD = "1404c8d495665dd6a0483dc966f53e78d091d7178b72c90b27440b8666eaee0e"
PHASE = pre.binding.PHASE


def _bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _sha(raw):
    return sha256(raw).hexdigest()


def _preflight(base, seed):
    # The archived 1233 preflight receipt is named teacher-input.json.
    data = read(base/"v2-review1233/teacher-input.json", PREFLIGHT)
    stamp = data.pop("sha256")
    require(stamp == RECORD == digest(data) and data["plan"] == pre.inputs.PLAN
            and data["student"] == pre.binding.BINDING and data["input_only"] and data["training_only"]
            and not any(data[k] for k in ("train", "promote", "sealed", "executed_physics",
                                         "full_separation_proven")), "changed 1233 preflight")
    return data["workers"][str(seed)]


def _sources(base, seed, reference, stage, worker):
    common, source = pre.source.prepare(base, seed)
    require(source["sha256"] == reference["source"] == digest({k:_sha(v) for k,v in common.items()})
            and source["matched"] == reference["matches"] == 1060 and len(common) == 1062
            and source["archive_only"] == reference["archive_only"], "wrong 1206 common sources")
    root = pre.source.EXPERIMENTS
    require(len(stage["modules"]) == 37 and
            {k for k,v in stage["modules"].items() if common[root+k] != v} == {PHASE}
            and _sha(stage["modules"][PHASE]) == worker["phase_sha256"],
            "D2 changes outside the approved FROZEN literal")
    files = {"common/"+k:v for k,v in common.items()}
    files["d2/"+PHASE] = stage["modules"][PHASE]
    require({root+k for k in pre.EXTRA} == reference["extensions"].keys()
            and common.keys().isdisjoint(reference["extensions"]), "different MPPI source list")
    for name in pre.EXTRA:
        files["extra/"+name] = contents(Path(pre.trial.__file__).parent/name,
                                        reference["extensions"][root+name])
    return files


def _verify_pair(row, manifest, seed, entry, check):
    trial = pre.trial.materialize(row, manifest, seed)
    record = trial.record
    expected = dict(seed=seed, name=trial.case["name"], scene=row["scene"], case=digest(trial.case),
                    model=record["model"], command=record["command_sha256"], arm=record["arm_sha256"])
    require(expected == check and entry == dict(row, name="actor-"+row["name"], robust=entry["robust"])
            and pre.inputs.frozen.original(entry) == trial.donor
            and np.array_equal(pre.inputs.commanded(entry, pre.trial.END), trial.command)
            and entry["gen2_carry"]["expected"]["model_sha256"] == check["model"],
            "different A/D2 scene, command, arm or case")


def _plans(files, stage, worker, rows, manifest, seed, reference):
    require(len(rows) == len(reference["checks"]) == 8, "missing paired prototypes")
    scenes = {}
    for i, letter in enumerate(("g", "h")):
        key = "teacher-"+letter.upper()
        panel = stage["panels"][key]
        pins = worker["panels"][key]
        d2_path = f"plans/d2{letter}.json"
        files[d2_path] = _bytes(panel)
        require(len(panel) == 4 and _sha(files[d2_path]) == pins["panel_sha256"]
                and [digest(r) for r in panel] == pins["rows"]
                and [r["scene"] for r in panel] == pins["scenes"], "changed D2 teacher panel")
        for j, entry in enumerate(panel):
            row = rows[4*i+j]
            check = reference["checks"][4*i+j]
            _verify_pair(row, manifest, seed, entry, check)
            a_path = f"plans/a{letter}{j}.json"
            require(row["scene"] not in scenes and row["gen2_carry"]["expected"]["mode"] == letter.upper()
                    and entry["robust"]["path"] == worker["mount"]
                    and entry["robust"]["sha256"] == worker["actor"], "duplicate or unpaired teacher input")
            files[a_path] = _bytes(dict(row=row, manifest=manifest, seed=seed, check=check))
            scenes[row["scene"]] = dict(a=check["name"], d2=entry["name"], a_plan=a_path,
                                        d2_plan=d2_path, index=j, case=check["case"], arm=check["arm"],
                                        model=check["model"], command=check["command"])
    return scenes


def prepare(base, seed):
    """Resolve one seed in memory. Files are relative to the new bundle only."""
    require(type(seed) is int and seed in pre.binding.SEEDS, "unknown 1234 seed")
    base = Path(base)
    reference = _preflight(base, seed)
    rows, manifest = pre.inputs.prepare(base)
    stages, bound = pre.binding.prepare(base)
    stage, worker = stages[seed], bound["workers"][f"dr{seed}"]
    checkpoint = Path(worker["mount"]).relative_to(pre.binding.MOUNT)
    require(worker["actor"] == pre.binding.V10[seed] == _sha(contents(base/checkpoint))
            and manifest["sha256"] == bound["inputs"] == pre.inputs.PLAN
            and bound["sha256"] == pre.binding.BINDING, "unverified parent or actor")
    files = _sources(base, seed, reference, stage, worker)
    scenes = _plans(files, stage, worker, rows, manifest, seed, reference)
    require(len(files) == 1077 and all(not Path(k).is_absolute() and ".." not in Path(k).parts
                                        and isinstance(v, bytes) for k,v in files.items()),
            "different 1234 input inventory")
    meta = dict(seed=seed, actor=worker["actor"], mount=worker["mount"], checkpoint=str(checkpoint),
                source=reference["source"], preflight=PREFLIGHT, record=RECORD, plan=pre.inputs.PLAN,
                student=pre.binding.BINDING, phase_sha256=worker["phase_sha256"],
                files={k:_sha(v) for k,v in files.items()}, scenes=scenes, input_only=True,
                training_only=True, train=False, promote=False, sealed=False, full_separation_proven=False)
    return files, dict(meta, sha256=digest(meta))
