"""Check the four public 1174 controls or register one on GPU1 without dispatching it."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from workbench.research.support import go2_gen2_deadline_panels as p
from workbench.research.support.go2_gen2_deadline_training_selection import GPUS, V10


STAGE = "0000000000000000000000000000000000000000000000000000000000000000"
# Seed, paired GPU1 reference, public cohort, scheduler priority.
TRIALS = {
    "10": (226101, "103611", "load-hip-impact", 125),
    "20": (226102, "113411", "load-hip-impact", 126),
    "11": (226101, "104810", "load-hip-upper-m2", 127),
    "12": (226101, "104811", "load-hip-upper-impact", 128),
}


def verify_reference(base, queue, number, seed, study, scenes):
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
                  and data["seed"] == seed and data["study"] == study.removeprefix("load-hip-")
                  and set(data["records"]) == {"parent", "off"}, "different reference cohort")
    for role, prefix in (("parent", "actor-"), ("off", "off-")):
        records = data["records"][role]
        p.fit.require(len(records) == 16 and set(records) == scenes, "different reference scenes")
        for scene, row in records.items():
            ev = row["evidence"]
            p.fit.require(row["scene"] == scene and row["checkpoint"] == V10[seed]
                          and row["updates"] == 10 and ev["gpu"] == job["uuid"]
                          and ev["job"] in job["trials"] and ev["name"].startswith(prefix),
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
cd "$base/v2-frozen1174"
sha256sum --quiet -c stage.sha256
test "$(sha256sum stage.sha256 | cut -c1-64)" = ''' + STAGE + '''
"$py" -Bu -m workbench.research.support.go2_gen2_deadline_panels run "$kit"
cd "$kit"
sha256sum --quiet -c review.ok
'''


def check(base, queue, suffix):
    seed, number, study, priority = TRIALS[suffix]
    stem = "control1174" + suffix
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(p.PANEL_SETS[study])}
    spec = dict(board=1, seed=seed, study=study, roles="controls", groups=groups)
    custom = p.carrier(base, study)
    mode, scenes, upper = custom[1]
    p.fit.require(mode == study and len(scenes) == 16 and len(groups) == 2
                  and (upper is not None) == study.startswith("load-hip-upper-"),
                  "different loaded hip inputs")
    verify_reference(base, queue, number, seed, study, scenes)
    shell = launcher(base, queue, groups)
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    with TemporaryDirectory(dir=base, prefix="v2-pre1174") as tmp:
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
                          and {r["scene"] for r in chosen} == scenes
                          and all(r["robust"]["sha256"] == V10[seed] for r in chosen),
                          "different staged v10 controls")
    kit = base / ("v2-" + stem)
    print(kit.name, study, "ready", flush=True)
    return kit, spec, shell, priority


def register(queue, kit, spec, shell, priority):
    trials = list(spec["groups"])
    predecessor = "v2-screen994" + str(spec["seed"] - 226100)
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
        parser.error("register requires one of 10, 20, 11, 12")
    stage = Path.cwd()
    p.fit.require(stage.name == "v2-frozen1174" and Path(p.__file__).resolve().is_relative_to(stage),
                  "expected frozen 1174 panel sources")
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
