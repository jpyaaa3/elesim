"""Rebuild the frozen student and prospective MPPI diagnostic in isolation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

from . import go2_gen2_deadline_teacher_source as source
from . import go2_gen2_deadline_teacher_binding as binding
from . import go2_gen2_deadline_teacher_inputs as inputs
from ..experiments import go2_gen2_teacher_trial as trial
from ..analysis.go2_gen2_deadline_transfer_pairs import require


EXTRA = tuple("go2_gen2_teacher_"+k+".py" for k in ("run", "trial", "audit", "plant"))


def _write(root, name, data):
    path = root/name
    require(path.is_relative_to(root) and ".." not in path.parts, "unexpected source path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(data)


def check(seed, base, rows, info):
    files, frozen = source.prepare(base, seed)
    extra = {source.EXPERIMENTS+k: (Path(trial.__file__).parent/k).read_bytes() for k in EXTRA}
    require(files.keys().isdisjoint(extra), "teacher code collides with 1206")
    plan = dict(seed=seed, rows=rows, manifest=info)
    with TemporaryDirectory(prefix="teacher-check-") as tmp:
        root = Path(tmp).resolve()
        for name, data in (files | extra).items():
            _write(root, name, data)
        _write(root, "input.json", json.dumps(plan, sort_keys=True, allow_nan=False).encode())
        folder = root/source.EXPERIMENTS
        # Use only the restored runtime sources. Host SciPy can live in the user site.
        runtime = os.pathsep.join(str(root/source.PATHS[k]) for k in ("sim_source","protocol_source"))
        run = [sys.executable, "-B", str(folder/EXTRA[0]), "--check-only", "--source", str(folder),
               "--model", str(root/source.PATHS["model"]), "--plan", str(root/"input.json"),
               "--output", str(root)]
        result = json.loads(subprocess.check_output(run, cwd=root, timeout=120,
                                                   env=dict(os.environ, PYTHONPATH=runtime)))
        require(not list(root.glob("teacher-*")) and not list(root.rglob("*.partial")),
                "temporary teacher copy left behind")
    expected = []
    for row in rows:
        t = trial.materialize(row, info, seed)
        expected.append(dict(seed=seed, name=t.case["name"], scene=t.case["scene"],
                             case=inputs.digest(t.case), model=t.record["model"],
                             command=t.record["command_sha256"], arm=t.record["arm_sha256"]))
    require(result == expected, "teacher preflight differs in pinned worker")
    return dict(source=frozen["sha256"], matches=frozen["matched"], archive_only=frozen["archive_only"],
                extensions={k:sha256(v).hexdigest() for k,v in extra.items()}, checks=result)


def preflight(base):
    rows, info = inputs.prepare(base)
    _, bound = binding.prepare(base)
    workers = {str(seed):check(seed, base, rows, info) for seed in binding.SEEDS}
    for seed, worker in workers.items():
        panels = bound["workers"]["dr"+seed]["panels"]
        require([x["scene"] for x in worker["checks"]] ==
                [scene for key in ("teacher-G","teacher-H") for scene in panels[key]["scenes"]],
                "unpaired teacher and student inputs")
    report = dict(plan=info["sha256"], student=bound["sha256"], workers=workers,
                  training_only=True, input_only=True, full_separation_proven=False, train=False,
                  sealed=False, executed_physics=False, promote=False)
    return dict(report, sha256=inputs.digest(report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(json.dumps(preflight(parser.parse_args().base), sort_keys=True, allow_nan=False, indent=2))
