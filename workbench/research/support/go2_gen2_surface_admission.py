"""Bind the selected stage-two actors to the checked stage-three physics.

The two GPUs have separate installation proofs. The GPU used to train a
branch never selects its parent. Only the completed paired review can do so.
"""
from dataclasses import dataclass
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import checked_path, read, require
from .go2_gen2_stage_two_development import COMMANDS, STRATA
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS, REPLAY, batches, inventory
from .go2_gen2_surface_schedule import INITIAL, SEEDS, UPDATES, digest, signed


# Pinned before either motion stream finished. The first file identifies the
# candidate only. The second covers the corrected dry run after audit231.
SELECTION = "cfd14d4c0ea2d1c27296c03bdef2d8361d331fe7eabe99ce451b9e76d9608fbf"
PREFLIGHT = "7ec4d7bc6d28cde1faec84ad95e6f07d92ed4a8544471282a03ccbb5bd649d59"
ORIGINS = {"arc222": "train187", "bow223": "upper112"}
FIELD_REGISTRATION = "02080f0a61d8f4b46c3ff1e2f7a84df1deb937884a7c44ba36001cb7e6b941d6"
BRAKE = "go2_repair_finish.py"
BOUND_REGISTRATION = "533a2a2add81cafaa871667d4a9f6ca099909d60939e3b8c3e4b27b183f045c8"
BOUND_APPROVAL = "acdec5ce55216d615485506ec9f566257142f2699505890887ce1137ff674e3d"
BRACE_PREFLIGHT = {
    "v2-bank358": "3ed2f4ea54f4c201299769452062bd8fdef273a4b87437d3e5cbe890f933c02e",
    "v2-admit361": "d30434ad844bbd9127d2b1205f6442b6493045498eee3806c15a0cd77be4741a",
    "v2-seal362": "47b37a4d08d0304733623e78c0581849ec7e401f4fd684bacd37b0bd79e545ee",
}
JOINT_PREFLIGHT = {
    "v2-bank415": "d623c063d134a5e654d473d396c96634fed301381e86a34258ca3d6f220c086d",
    "v2-admit416": "8a820cbb4f30d8230c017ab1dced10b3e0622058a7edc4e6ab8cb2a9df0783a8",
    "v2-seal417": "9fdb9f4d2e2199e25598965f3a481cb3d8c8b043389662a981b16dca96b003e3",
}
BUFFER_PREFLIGHT = {
    "v2-bank372": "7092e43ee5077428d0cc7b4271a0fb2a8f2cbe3fa1292ad7b7c0f793be8925d9",
    "v2-admit373": "eafa94b82aa79ab4f568adc42084ecfe2fc3795121ad031c5bb354fb04c88a4b",
    "v2-seal374": "29bbc9678d79c15c73d7129302baef95766b6c756424aa1a2cba3e0e119dfe50",
}
BRACE_INVENTORY = "622a73f20e34f058005ad825f4b4f6cbd59fdd6506f1d3d03d8d71cd37987ae8"


@dataclass(frozen=True)
class FieldBrake:
    source: str
    sha256: str
    identity: str
    identity_sha256: str


# The field candidates use the same bow223 parents on both boards. Each
# half-load receipt pins the six actors, qualification GPU and physical bundle.
FIELD_BRAKES = {
    "joint413": FieldBrake(
        "v2-joint410/score", "92379cd76e431f060490d1ceb4afbf4953915c66f8283ebbcc3c21defc35fb6d",
        "v2-static411/static4110.json", "8715ec80dde7c18a5a7a3057b38794714857817920dc35dac9124204d1cfe36e"),
    "buffer370": FieldBrake(
        "v2-buffer366/moving", "1b9e4bdf7e522da6143ed55e57ab5b37877d06fb404bc3ac04df4fb2a66f26fe",
        "v2-static367/static3670.json", "7484363d23e92367098924e3921b2ff6320c68ccb4690151300105a9b7015bb7"),
    "brace355": FieldBrake(
        "v2-brace347/brace", "223198a94c4e3be5a646aa525befee907ebd2cfa9591d578fd9b7bec25e6f7a9",
        "v2-static351/static3510.json", "b25a4da8f6654f487850f2de64beeb85c41b6a4c3472b2dd36a9b15ff851e086"),
    "bound320": FieldBrake(
        "v2-half314/score", "268cc98cb1dba24bebf24d1fa9a1acaa3e4cd4f0a5070b1e1e278a02f1c96431",
        "v2-legacy317/legacy317a.json", "40595672e93490349e555c41dc3e53a978c75f4fa77516d4ec7c98830d322f04"),
    "first248": FieldBrake(
        "launch243", "2323f1ac181e1e45c07297a5fac97dad7af55a36296025b2e9c2eb03b67c5b06",
        "v2-retry244/retry244a.json", "25232d85817b809f8b5278e7d1e7f6e91520928497432ae07b03f5d640016f7a"),
    "smooth248": FieldBrake(
        "ease243", "899acfed0d007f1300c9f74a3f993ddc297a0b876d5b0dd7eb7881d0f293f2ca",
        "v2-glide246/glide246a.json", "5f8a218d40a47ce73d5aeb683ab047a0148ccec5a6ce3841c23860119573d52b"),
}


def _receipt(folder, filename, *, pin=None):
    path = folder/filename
    if pin is not None:
        checked_path(folder, filename, pin)
    require(not path.is_symlink() and not folder.is_symlink(), "indirect receipt")
    pins = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(name not in pins, "duplicate receipt entry")
        # check232 records sibling paths relative to the checker, not the root.
        if name.startswith("../"):
            checked_path(folder.parent, name[3:], sha)
        else:
            checked_path(folder, name, sha)
        pins[name] = sha
    return pins


def _finished(folder):
    status = folder/"run.rc"
    require(status.is_file() and not status.is_symlink() and status.read_text().strip() == "0",
            "incomplete study "+folder.name)


def preflight(root: Path, worker: Path, device: int, source: str) -> dict:
    """Reproduce the device and first signed inputs. Grants no training access."""
    return _preflight(root, worker, device, source)


def preflight_field(root: Path, worker: Path, device: int, prefix: str) -> dict:
    """Verify a flight brake on the original surface worker before promotion."""
    require(prefix in FIELD_BRAKES, "unknown field candidate")
    return _preflight(root, worker, device, "bow223", FIELD_BRAKES[prefix])


def _preflight(root, worker, device, source, brake=None):
    require(type(device) is int and device in GPUS.values() and source in ORIGINS
            and worker.parent == root and not worker.is_symlink(), "unknown worker")
    check, dry = root/"v2-check232", root/"v2-audit231"
    _finished(check)
    proof = _receipt(check, "review.ok", pin=PREFLIGHT)
    before = _receipt(check, "upstream.ok", pin=proof["upstream.ok"])
    files = _receipt(dry, "preflight.ok", pin=before["../v2-audit231/preflight.ok"])
    _receipt(dry, "files.sha256", pin=files["files.sha256"])
    plans = read(dry/"checked.json")["plans"]
    board, = [k for k in ORIGINS if plans[k]["device"] == device]
    uuid = plans[board]["uuid"]
    physical = {k: inventory((worker/p).resolve()) for k, p in PATHS.items()}
    original = physical
    if brake is not None:
        # Reconstruct the dry inventory in memory. The live training digest
        # must still include the new file, both its length and its contents.
        rel = f"{PATHS['research']}/{BRAKE}"
        checked_path(root, f"{brake.source}/{rel}", brake.sha256)
        checked_path(worker, rel, brake.sha256)
        prior = inventory(root/"surface231"/rel)["."]
        original = dict(physical, research={**physical["research"], BRAKE: prior})
    for name in {board, source}:
        ref = plans[name]
        require(GPUS[ref["uuid"]] == ref["device"]
                and digest([original, ref["uuid"], IMAGE]) == ref["digest"],
                "unverified worker or GPU")
    actors = plans[source]["actors"]
    paths = {}
    for key in map(str, SEEDS):
        label = "dr"+key
        folder = f"jobs-{ORIGINS[source]}-edge-{label}/optimized/work/trials/results"
        path = checked_path(root, f"{folder}/{label}-v{INITIAL}.npz", actors[key]["pin"])
        inputs = read(dry/f"{key}-{UPDATES[0].name}.json")
        plans0 = signed(inputs, int(key), 0, {label: path, "nom"+key: path})
        checks = actors[key]["checks"][UPDATES[0].name]
        require(all(digest(rows) == checks[tag]["first_plan"] for tag, rows in plans0.items()),
                "changed initial plans")
        paths[key] = path
    return dict(source=source, screen=board+"tip", device=device, gpu_uuid=uuid, parents=paths,
                weights={key: actors[key]["pin"] for key in paths}, physical_sha256=digest([physical, uuid, IMAGE]),
                checked_sha256=files["checked.json"])


def _complete(root, selector, approval, report, pin):
    result = read(selector/"result.json")
    require(result == dict(approval=pin, streams=[0, 0], promote=False, paired_and_retained=True),
            "unfinished paired motion")
    dev = read(selector/"development-24.json")
    keep = read(selector/"retention-10.json")
    require(dev["paired_motion"] is True and keep["retained"] is True
            and dev["registration_sha256"] == approval["registration_sha256"]
            and set(dev["splits"]) == {"A", "B"} and set(report["splits"]) == {"A", "B", "retention"},
            "missing development or retention")
    for stream, trials in ((dev, tuple(b.name for b in batches(0))), (keep, REPLAY)):
        require(stream["promote"] is False and stream["stop"] is False and stream["next_trial"] is None
                and stream["unexecuted"] == [] and tuple(stream["inputs"]) == trials
                and stream["retention_sha256"] == approval["retention_sha256"], "incomplete evidence")
        for name, sha in stream["inputs"].items():
            checked_path(root, f"jobs-{name}/transport.json", sha)
    for item in (dev, keep, report):
        require(item["stage"] == item["criteria_version"] == 2 and item["approval_sha256"] == pin
                and item["weights"] == approval["weights"] and item["gpu_uuid"] == approval["gpu_uuid"]
                and item["bundle"] == approval["screen_bundle"], "changed candidate")
    for split, scores in report["splits"].items():
        prior = keep if split == "retention" else dev["splits"][split]
        n, minimum = (78, 78) if split == "retention" else (96, 93)
        require(prior["executed"] == n and prior["missing"] == 0 and prior["stop"] is False
                and set(scores) == set(prior["seeds"]) == set(map(str, SEEDS)), "incomplete split")
        for seed, row in scores.items():
            saved = prior["seeds"][seed]
            require(row["passes"] is True and saved["reject"] is False
                    and row["required"] == row["executed"] == n and row["missing"] == 0
                    and minimum <= row["passed"] == saved["passed"] <= n
                    and not any(r["lost"] or r["unsafe"] for r in (row, saved))
                    and (split == "retention" or row["responded"] > 0), "invalid promoted split")
            if split != "retention":
                for field, keys, count in (("direction", COMMANDS, 12), ("stratum", STRATA, 32)):
                    groups = row[field]
                    require(set(groups) == set(keys)
                            and sum(g["passed"] for g in groups.values()) == row["passed"]
                            and all(g["executed"] == count and count-1 <= g["passed"] <= count
                                    for g in groups.values()), "incomplete development coverage")


def _review(root, selector, review, pin):
    _finished(review)
    motion = _receipt(selector, "complete-motion.ok")
    require(set(motion) == {"approval.json", "result.json", "development-24.json", "retention-10.json"}
            and motion["approval.json"] == pin, "different selection")
    approval = read(selector/"approval.json")
    source = approval["screen"][:-3]
    require(approval["eligible"] is True and approval["promote"] is False
            and not (selector/"selected").is_symlink()
            and (selector/"selected").read_text().split() == [source, pin], "unselected actors")
    pins = _receipt(review, "review.ok")
    name = "completed/promotion.json"
    report = read(review/name)
    require(report["promote"] is True and report["final_accepted"] is False
            and report["next_action"] == "stage_3" and report["subtests"] == approval["decisions"]
            and set(report["evidence"]) == {"scenes.jsonl", "scores.jsonl", "pairs.jsonl"}
            and pins == {name: pins[name], **{"completed/"+k: v for k, v in report["evidence"].items()}},
            "no complete stage-two promotion")
    for label, multiplier in (("scenes", 1), ("scores", 9), ("pairs", 8)):
        with (review/f"completed/{label}.jsonl").open("rb") as stream:
            require(sum(1 for line in stream if line.strip()) == (96+96+78)*multiplier,
                    "partial review "+label)
    _complete(root, selector, approval, report, pin)
    return approval, pins[name]


def _grant(training, approval, pin, promotion):
    require(all(approval["weights"]["dr"+s] == sha for s, sha in training["weights"].items()),
            "unreviewed parent")
    return dict(training, approval_sha256=pin, promotion_sha256=promotion)


def admit(root: Path, worker: Path, device: int) -> dict:
    """Check the independent stage-two decision before handing off both v9 parents."""
    selector = root/"v2-select224"
    _finished(selector)
    approval, promotion = _review(root, selector, root/"v2-review225", SELECTION)
    training = preflight(root, worker, device, approval["screen"][:-3])
    return _grant(training, approval, SELECTION, promotion)


def _replacement_registration(root, bank_name, preflight):
    """The 40 replacements are generated only after the public comparisons pass."""
    for name, pin in preflight.items():
        _finished(root/name)
        checked_path(root, name+"/preflight.ok", pin)
    bank = root/bank_name
    receipt = _receipt(bank, "registered.ok")
    require(receipt.get("preflight.ok") == preflight[bank_name]
            and "summary.json" in receipt and "bank/registration.json" in receipt,
            "unbound replacement panel")
    summary = read(bank/"summary.json")
    require(summary == dict(inventory=BRACE_INVENTORY, previous=BOUND_REGISTRATION,
                            registration=receipt["bank/registration.json"], excluded=1220,
                            changed=40, untouched=152, physical=0, training=False, promote=False),
            "different replacement study")
    return summary["registration"]


def admit_field(root: Path, worker: Path, device: int, prefix: str, approval_pin: str) -> dict:
    """Admit only the selected brake after independent review of the fresh A/B."""
    require(prefix in FIELD_BRAKES, "unknown field candidate")
    brake = FIELD_BRAKES[prefix]
    if prefix == "joint413":
        stage2 = root.with_name("go2-gen2-v2-field413")
        admit, seal = "v2-admit416", "v2-seal417"
        registration = _replacement_registration(root, "v2-bank415", JOINT_PREFLIGHT)
    elif prefix == "buffer370":
        stage2 = root.with_name("go2-gen2-v2-field370")
        admit, seal = "v2-admit373", "v2-seal374"
        registration = _replacement_registration(root, "v2-bank372", BUFFER_PREFLIGHT)
    elif prefix == "brace355":
        stage2 = root.with_name("go2-gen2-v2-field355")
        admit, seal = "v2-admit361", "v2-seal362"
        registration = _replacement_registration(root, "v2-bank358", BRACE_PREFLIGHT)
    elif prefix == "bound320":
        require(approval_pin == BOUND_APPROVAL, "wrong bound320 selection")
        stage2 = root.with_name("go2-gen2-v2-field320")
        admit, seal, registration = "v2-admit324", "v2-seal325", BOUND_REGISTRATION
    else:
        stage2 = root.with_name("go2-gen2-v2-field248")
        admit, seal, registration = "v2-admit253", "v2-seal254", FIELD_REGISTRATION
    require(not stage2.is_symlink(), "indirect field study")
    _finished(root/admit)
    checked_path(stage2, "registration.json", registration)
    approval, promotion = _review(stage2, stage2/"select", root/seal, approval_pin)
    identity = read(checked_path(root, brake.identity, brake.identity_sha256))
    require(approval["stage"] == approval["criteria_version"] == 2
            and approval["screen"] == prefix+"arm"
            and approval["registration_sha256"] == registration
            and all(approval[k] == identity[k] for k in ("gpu_uuid", "screen_bundle", "weights")),
            "different field candidate")
    training = preflight_field(root, worker, device, prefix)
    return _grant(training, approval, approval_pin, promotion)
