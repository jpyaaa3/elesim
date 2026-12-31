"""Register public 1175 transfer controls on GPU1. Never dispatch a physical run.

The eight failures and eight matched successes form a separate diagnostic
selection. Keep the full paired panels here so regressions remain observable.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from workbench.research.support import go2_gen2_deadline_panels as p
from workbench.research.support.go2_gen2_deadline_training_selection import GPUS, V10


STAGE = "5f6d5cd93df54d963e2a62a2312b1e4f3cd8af8efc2729ba25d9024e26e00a5c"
# Seed, paired GPU1 reference, public cohort, scheduler priority.
TRIALS = {
    "10": (226101, "103610", "transfer-m2", 129),
    "20": (226102, "113410", "transfer-m2", 130),
    "11": (226101, "103611", "transfer-impact", 131),
    "21": (226102, "113411", "transfer-impact", 132),
}


def verify_reference(base, queue, number, seed, panel, scenes):
    kit = base / ("v2-control" + number)
    folder = queue / kit.name
    job = p.fit.read(folder / "job.json")
    proof = p.fit.read(folder / "result.json")
    p.fit.require(job["kit"] == kit.name and job["gpu"] == 1 and GPUS[job["uuid"]] == 1
                  and proof["state"] == "verified" and proof["code"] == 0
                  and proof["request"] == p.fit.pin(folder / "job.json")
                  == p.fit.read(folder / "intent.json")["request"], "unverified GPU1 reference")
    p.fit.checked(kit, "review.ok", proof["review"])
    score = kit / "scores.json"
    p.fit.require(p.fit.pin(score) in (kit / "review.ok").read_text().split(), "unbound scores")
    data = p.fit.read(score)
    p.fit.require(data["public"] and not data["sealed"] and not data["promote"]
                  and data["seed"] == seed and data["study"] == panel
                  and set(data["records"]) == {"parent", "off"}, "different reference cohort")
    for role, prefix in (("parent", "actor-"), ("off", "off-")):
        records = data["records"][role]
        p.fit.require(len(records) == 16 and records.keys() == scenes.keys(), "different reference scenes")
        for scene, row in records.items():
            ev = row["evidence"]
            p.fit.require(row["scene"] == scene and row["checkpoint"] == V10[seed]
                          and row["updates"] == 10 and ev["gpu"] == job["uuid"]
                          and ev["job"] in job["trials"] and ev["name"] == prefix + scenes[scene],
                          "different reference policy, role or device")


def launcher(base, queue, groups):
    source = base / "v2-pitch1035g1"
    job = p.fit.read(queue / source.name / "job.json")
    p.fit.require(job["gpu"] == 1 and GPUS[job["uuid"]] == 1, "different launcher board")
    p.fit.checked(source, "files.sha256", job["pin"])
    head, separator, _ = (source / "run.sh").read_text().partition("ids=()")
    old = "jobs=(" + " ".join(job["trials"]) + ")"
    new = "jobs=(" + " ".join(groups) + ")"
    p.fit.require(separator and head.count(old) == 1, "unrecognized GPU1 launcher")
    return head.replace(old, new) + '''for trial in "${jobs[@]}";do
 test ! -e "$top/$trial"
 test ! -e "$top/jobs-$trial"
done
cd "$base/v2-frozen1175"
sha256sum --quiet -c stage.sha256
test "$(sha256sum stage.sha256 | cut -c1-64)" = ''' + STAGE + '''
"$py" -Bu -m workbench.research.support.go2_gen2_deadline_panels run "$kit"
cd "$kit"
sha256sum --quiet -c review.ok
'''


def check(base, queue, suffix):
    seed, number, study, priority = TRIALS[suffix]
    stem = "control1175" + suffix
    panel = study.removeprefix("transfer-")
    expected = (panel + "-weak", panel + "-new")
    p.fit.require(p.PANEL_SETS[study] == expected, "different public transfer panels")
    groups = {f"{stem}b{i}": name for i, name in enumerate(expected)}
    spec = dict(board=1, seed=seed, study=study, roles="controls", groups=groups)
    panels = p.inputs(base, panel)
    p.fit.require(p.inputs(base, study) == panels and set(panels) == set(expected)
                  and all(len(batch) == 8 for batch in panels.values()),
                  "transfer must use both unchanged public panels")
    scenes = {row["scene"]: row["name"] for batch in panels.values() for row in batch}
    verify_reference(base, queue, number, seed, panel, scenes)
    custom = p.carrier(base, study)
    p.fit.require(custom is not None and custom[1] == (study, set(scenes)),
                  "different transfer intervention or scene allowlist")
    shell = launcher(base, queue, groups)
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    with TemporaryDirectory(dir=base, prefix="v2-pre1175") as tmp:
        sandbox = Path(tmp)
        p.fit.store(sandbox / "request.json", spec)
        p.fit.marks(sandbox / "files.sha256", [sandbox / "request.json"])
        p.prepare(sandbox, p.request(sandbox))
        source = sandbox / f"dr{seed}"
        role = p.fit.read(source / "role.json")
        p.compare_code(source, role, base / "v2-dev994" / source.name / "worker", custom)
        rows = p._ordered_entries(source, role)
        for prefix in ("actor", "off"):
            chosen = [r for r in rows if r["name"].startswith(prefix + "-")]
            p.fit.require(len(rows) == 32 and len(chosen) == 16
                          and {r["scene"] for r in chosen} == scenes.keys()
                          and all(r["robust"]["sha256"] == V10[seed]
                                  and r["name"] == prefix + "-" + scenes[r["scene"]]
                                  and r.get("ablate") == ("off" if prefix == "off" else None)
                                  for r in chosen),
                          "different staged v10 controls")
    kit = base / ("v2-" + stem)
    print(kit.name, study, "ready", flush=True)
    return kit, spec, shell, priority, "v2-control" + number


def register(queue, kit, spec, shell, priority, predecessor):
    trials = list(spec["groups"])
    existing = queue / kit.name / "job.json"
    if existing.exists():
        job = p.fit.read(existing)
        p.fit.checked(kit, "files.sha256", job["pin"])
        p.fit.require(p.fit.read(kit / "request.json") == spec
                      and (kit / "run.sh").read_text() == shell and job["kit"] == kit.name
                      and job["gpu"] == 1 and GPUS[job["uuid"]] == 1
                      and job["priority"] == priority and job["seconds"] == 3960
                      and job["gib"] == 12 and job["trials"] == trials
                      and job["require"] == [predecessor], "conflicting registration")
        return
    kit.mkdir()
    p.fit.store(kit / "request.json", spec)
    (kit / "run.sh").write_text(shell)
    with (kit / "files.sha256").open("x") as stream:
        subprocess.run(["sha256sum", "run.sh", "request.json"], cwd=kit, stdout=stream, check=True)
    subprocess.run([
        "/usr/bin/python3", "-B", "workbench/research/support/go2_gen2_deadline_supervisor.py",
        str(queue), "register", kit.name, p.fit.pin(kit / "files.sha256"),
        "--gpu", "1", "--priority", str(priority), "--gib", "12", "--seconds", "3960",
        "--require", predecessor, "--trials", *trials,
    ], cwd=queue, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "register"))
    parser.add_argument("suffix", nargs="?", choices=tuple(TRIALS))
    args = parser.parse_args()
    if args.action == "register" and args.suffix is None:
        parser.error("register requires one of 10, 20, 11, 21")
    stage = Path.cwd()
    p.fit.require(stage.name == "v2-frozen1175" and Path(p.__file__).resolve().is_relative_to(stage),
                  "expected frozen 1175 panel sources")
    p.fit.checked(stage, "stage.sha256", STAGE)
    base = stage.parent
    queue = base / "v2-deadline968"
    os.environ["GO2_BOARD"] = "1"
    for suffix in (args.suffix,) if args.suffix else TRIALS:
        ready = check(base, queue, suffix)
        if args.action == "register":
            register(queue, *ready)


if __name__ == "__main__":
    main()
