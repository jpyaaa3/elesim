"""Check the four public 1177 taper controls or register a single GPU1 job."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from workbench.research.support import go2_gen2_deadline_panels as p
from workbench.research.support.go2_gen2_deadline_register_transfer import (
    register as register_job,
    verify_reference,
)
from workbench.research.support.go2_gen2_deadline_training_selection import GPUS, V10


STAGE = "0f4c3b0506257f542277ca165344f6ac471006e48b4da687eb3cb21386b6d9d5"
TRIALS = {
    "10": (226101, "103610", "taper-m2", 133),
    "20": (226102, "113410", "taper-m2", 134),
    "11": (226101, "103611", "taper-impact", 135),
    "21": (226102, "113411", "taper-impact", 136),
}


def launcher(base, queue, groups):
    # Only the GPU1 environment and isolation checks come from the pinned launcher.
    source = base / "v2-pitch1035g1"
    job = p.fit.read(queue / source.name / "job.json")
    p.fit.require(job["gpu"] == 1 and GPUS[job["uuid"]] == 1, "different launcher board")
    p.fit.checked(source, "files.sha256", job["pin"])
    head, separator, _ = (source / "run.sh").read_text().partition("ids=()")
    old = "jobs=(" + " ".join(job["trials"]) + ")"
    new = "jobs=(" + " ".join(groups) + ")"
    p.fit.require(separator and head.count(old) == 1, "unrecognized GPU1 launcher")
    shell = head.replace(old, new) + '''for trial in "${jobs[@]}";do
 test ! -e "$top/$trial"
 test ! -e "$top/jobs-$trial"
done
cd "$base/v2-frozen1177"
sha256sum --quiet -c stage.sha256
test "$(sha256sum stage.sha256 | cut -c1-64)" = ''' + STAGE + '''
"$py" -Bu -m workbench.research.support.go2_gen2_deadline_panels run "$kit"
cd "$kit"
sha256sum --quiet -c review.ok
'''
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def check(base, queue, suffix):
    seed, number, study, priority = TRIALS[suffix]
    stem = "control1177" + suffix
    panel = study.removeprefix("taper-")
    expected = (panel + "-weak", panel + "-new")
    panels = p.inputs(base, panel)
    p.fit.require(p.PANEL_SETS[study] == expected and set(panels) == set(expected)
                  and p.inputs(base, study) == panels
                  and all(len(batch) == 8 for batch in panels.values()),
                  "taper must use both unchanged public panels")
    scenes = {row["scene"]: row["name"] for batch in panels.values() for row in batch}
    verify_reference(base, queue, number, seed, panel, scenes)
    custom = p.carrier(base, study)
    p.fit.require(custom is not None and custom[1] == (study, set(scenes)),
                  "different taper intervention or scene allowlist")
    groups = {f"{stem}b{i}": name for i, name in enumerate(expected)}
    spec = dict(board=1, seed=seed, study=study, roles="controls", groups=groups)
    shell = launcher(base, queue, groups)
    with TemporaryDirectory(dir=base, prefix="v2-pre1177") as tmp:
        sandbox = Path(tmp)
        p.fit.store(sandbox / "request.json", spec)
        p.fit.marks(sandbox / "files.sha256", [sandbox / "request.json"])
        p.prepare(sandbox, p.request(sandbox))
        source = sandbox / f"dr{seed}"
        role = p.fit.read(source / "role.json")
        p.compare_code(source, role, base / "v2-dev994" / source.name / "worker", custom)
        # Bind the original commands and stop schedule as well as the scene IDs.
        for name, donors in panels.items():
            rows = p.fit.read(source / "plans" / (name + ".json"))
            p.fit.require(len(rows) == 2 * len(donors), "incomplete paired panel")
            for i, donor in enumerate(donors):
                for j, prefix in enumerate(("actor", "off")):
                    actual = rows[2*i+j]
                    wanted = dict(donor, name=prefix + "-" + donor["name"], robust=actual["robust"])
                    if prefix == "off":
                        wanted["ablate"] = "off"
                    p.fit.require(actual == wanted and actual["robust"]["sha256"] == V10[seed],
                                  "changed public donor or v10 control")
    kit = base / ("v2-" + stem)
    print(kit.name, study, "ready", flush=True)
    return kit, spec, shell, priority, "v2-control" + number


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "register"))
    parser.add_argument("suffix", nargs="?", choices=tuple(TRIALS))
    args = parser.parse_args()
    if args.action == "register" and args.suffix is None:
        parser.error("register requires one of 10, 20, 11, 21")
    stage = Path.cwd()
    p.fit.require(stage.name == "v2-frozen1177" and Path(p.__file__).resolve().is_relative_to(stage)
                  and Path(register_job.__code__.co_filename).resolve().is_relative_to(stage),
                  "expected frozen 1177 registration dependencies")
    p.fit.checked(stage, "stage.sha256", STAGE)
    base = stage.parent
    queue = base / "v2-deadline968"
    os.environ["GO2_BOARD"] = "1"
    for suffix in (args.suffix,) if args.suffix else TRIALS:
        ready = check(base, queue, suffix)
        if args.action == "register":
            register_job(queue, *ready)


if __name__ == "__main__":
    main()
