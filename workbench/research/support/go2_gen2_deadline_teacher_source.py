"""Reconstruct the two public 1206 source inventories in memory.

No source is imported from evidence. Cases, checkpoints, installed engine
inputs and future teacher code do not belong to this source dictionary.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

from ..analysis.go2_gen2_deadline_transfer_pairs import contents, read, require
from . import go2_gen2_deadline_teacher_binding as binding
from .go2_gen2_deadline_teacher_inputs import PARENT, digest
from .go2_gen2_stage_two_dispatch import PATHS


ARCHIVE = "source-supportempty03-supporttip30003-supporttip100003.tar.gz"
ARCHIVE_SHA = "ed248890839ec6b0c10f9e22851d39e0604a2721e0baae2a8134ad1bc59067f1"
MANIFESTS = {
    "120610b0": "03bcd5bf1755859f6bf59e5eff69415b5d0821a348f20248b425bf6e467b453e",
    "120610b1": "19171b06059960df48252f0525b3b7808a37835735d23e547521f2a73c859536",
    "120620b0": "1b993717df154b28351111806f0ffd1d62019f5dfe34156424f7062c17dee7c3",
    "120620b1": "eff095ecf2760d60383b649b11fb6a3c1d4153f029901a0055e2e802472ad9e5",
}
SCOPE = dict(sim_source=157, protocol_source=20, model=45, arm_camera=1, sim_yaml=1, research=804)
EXPERIMENTS = PATHS["research"] + "/"
SUPPORT = "workbench/research/support/"
PHASE = EXPERIMENTS + binding.PHASE
ARCHIVE_ONLY = ("workbench/__init__.py", "workbench/tools/__init__.py")
CHECKOUT = Path(__file__).resolve().parents[3]
SOURCE_PIN = {
    226101: "3ab2f1ed4cda2474547c941deb3c3aef14f8b1ecaa00099d0d8a773f0e671846",
    226102: "c1207d41387ea77059b18a2630a15b1f8c775db80ad2afcacff140bedd4a892e",
}
# Dormant options in the historical worker. Do not insert newer, unsigned
# implementations in an effort to support a mode outside this comparison.
OPTIONAL = ("go2_gen2_impact_credit", "go2_gen2_impact_reward", "go2_gen2_landing",
            "go2_gen2_loaded_side", "go2_gen2_surface_field_roles")


def _inventory(base, prior):
    inventories = {}
    for key, pin in MANIFESTS.items():
        path = base/"v2-raw1206"/f"jobs-control{key}"/"optimized/manifest.json"
        data = read(path, pin)
        job = prior["jobs"][key[:6]]
        seed = job["spec"]["seed"]
        values = data["inputs"]
        require(data["complete"] and data["accepted"] and data["executor"]["gpu_uuid"]
                and values["cases"]["."]["sha256"] == job["plans"][int(key[-1])]
                and values[f"dr{seed}_v10"]["."]["sha256"] == binding.V10[seed]
                and {k:len(values[k]) for k in SCOPE} == SCOPE
                and set(values) == set(SCOPE) | {"cases", "engine", f"dr{seed}_v10"},
                "different public acquisition or source scope")
        expected = {str(Path(PATHS[k])/name): row["sha256"]
                    for k in SCOPE for name, row in values[k].items()}
        require(len(expected) == sum(SCOPE.values()), "overlapping source paths")
        for name, stamp in data["source"]["code_sha256"].items():
            require(name.startswith("workbench/") and ".." not in Path(name).parts
                    and expected.setdefault(name, stamp) == stamp, "different recorded source code")
        require(len(expected) == 1060 and len(job["modules"]) == 37
                and all(expected[EXPERIMENTS+k] == v for k,v in job["modules"].items()),
                "inconsistent 1206 modules")
        require(inventories.setdefault(seed, expected) == expected, "different paired study sources")
    left, right = (inventories[s] for s in binding.SEEDS)
    require(left.keys() == right.keys() and {k for k in left if left[k] != right[k]} == {PHASE},
            "1206 seeds differ outside the phase binding")
    return inventories


def _archive(root, expected):
    """Use only approved regular files, without extracting archive paths to disk."""
    found, different = {}, {}
    raw = contents(root/ARCHIVE, ARCHIVE_SHA)
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            prefix, _, name = member.name.partition("/")
            if prefix != "supportempty03" or (name not in expected and name not in ARCHIVE_ONLY):
                continue
            require(member.isfile() and name not in found and name not in different,
                    "duplicate or indirect archive member")
            data = archive.extractfile(member).read()
            pin = sha256(data).hexdigest()
            if name in expected and pin != expected[name]:
                different[name] = pin
            else:
                found[name] = data
    require(set(ARCHIVE_ONLY) <= found.keys(), "missing archive package markers")
    missing = sorted(expected.keys() - found.keys() - different.keys())
    return found, different, missing


def _worker(base, seed, job):
    """Recover the original actor/off FROZEN literal, never the proposed teacher panels."""
    tag = f"dr{seed}"
    suffix = Path(f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz")
    actor = dict(checkpoint=base/suffix, pin=binding.V10[seed], remote=binding.MOUNT/suffix)
    source = base/"v2-qualification1182"
    groups = {k:read(source/(k+".json"),job["inputs"][k]) for k in ("m2-weak","m2-new")}
    with TemporaryDirectory(prefix="teacher-source-") as temp:
        path = Path(temp)
        stamp = binding.panels.stage(base/"v2-dev994"/tag/"worker",path,groups,
                                     [dict(actor,variant="actor"),dict(actor,variant="off")])
        require(stamp == job["role"], "different 1206 worker role")
        return {EXPERIMENTS+k:contents(path/"worker"/k, v) for k,v in job["modules"].items()}


def _stage_two(root):
    """Replay the historical field248 owner check and field413 prefix as data."""
    source = contents(root/"incident38/final176arm"/SUPPORT/"go2_gen2_stage_two.py",
                      "851f873e3a2193beb8a8a2f937c9262ead9a1bbb4347eca1e188da2cb0720121")
    template = contents(root/"v2-field248/prepare.py",
                        "f44aae49d60a86c735a971b7e0a9c6c622069c93aede3d97a0b7cfcd2a773b1d")
    _, prefix, slot, suffix, _ = template.split(b"'''")
    require(slot == b"+repr(str(top))+" and source.count(b"final176") == 8,
            "changed historical registry template")
    owner = prefix + repr(str(binding.MOUNT)).encode() + suffix
    return source.replace(b"final176", b"joint413").replace(b"def checkpoints(root):", owner)


def _patches(base, root):
    frozen = base/"v2-tail1208/frozen"
    arm = root/"incident38/final176arm"
    select = root/"incident38/variants214/v2-select210/final176"
    return {
        **{EXPERIMENTS+k:frozen/k for k in ("go2_compound_finish.py", "go2_repair_finish.py",
                                             "settled163.py")},
        EXPERIMENTS+"track172.py": arm/EXPERIMENTS/"track172.py",
        EXPERIMENTS+"go2_gen2_brake_roles.py": base/"v2-screen832/go2_gen2_brake_roles.py",
        EXPERIMENTS+"go2_gen2_brake_v10.json": base/"v2-screen832/frozen.json",
        EXPERIMENTS+"go2_gen2_credit_clock.py": base/"v2-proof786"/EXPERIMENTS/"go2_gen2_credit_clock.py",
        EXPERIMENTS+"go2_gen2_engine.py": CHECKOUT/EXPERIMENTS/"go2_gen2_matching_engine.py",
        **{SUPPORT+f"go2_gen2_{k}.py": folder/SUPPORT/f"go2_gen2_{k}.py"
           for k,folder in (("chain",arm), ("criteria",root/"v2-gate35"),
                            ("exploration",root/"v2-audit81"), ("loaded_pair",select),
                            ("loaded_schedule",arm), ("train_gate",select), ("training_pins",select))},
        SUPPORT+"go2_gen2_stage_two_development.py": root/"v2-bank242/go2_gen2_stage_two_development.py",
    }


def _verify(files, expected):
    require(files.keys() == expected.keys() | set(ARCHIVE_ONLY), "incomplete or extra sources")
    hashes = {name:sha256(raw).hexdigest() for name,raw in files.items()}
    require(all(hashes[name] == pin for name,pin in expected.items()), "changed source bytes")
    return digest(hashes)


def prepare(base, seed=226101):
    """Return repository-relative source bytes and provenance. No permanent writes."""
    require(type(seed) is int and seed in binding.SEEDS, "unknown 1206 source seed")
    base = Path(base).resolve()
    root = base.parents[1]
    prior = read(base/"v2-frozen1206/inputs.json", PARENT)
    expected = _inventory(base, prior)[seed]
    files, different, missing = _archive(root, expected)
    number = "120610" if seed == 226101 else "120620"
    files.update(_worker(base, seed, prior["jobs"][number]))
    files[SUPPORT+"go2_gen2_stage_two.py"] = _stage_two(root)
    patches = _patches(base, root)
    for name in sorted(expected.keys() - files.keys()):
        files[name] = contents(patches.get(name, CHECKOUT/name), expected[name])
    pin = _verify(files, expected)
    require(pin == SOURCE_PIN[seed], "different source dictionary")
    info = dict(sha256=pin, seed=seed, job=number, parent=PARENT, manifests=MANIFESTS,
                archive=ARCHIVE_SHA, archive_only=list(ARCHIVE_ONLY), archive_missing=missing,
                archive_different=different, matched=len(expected), files=len(files),
                bytes=sum(map(len, files.values())), input_counts=SCOPE, worker_modules=37,
                phase_sha256=expected[PHASE], bench_modules=sum(
                    name.startswith("workbench/tools/bench/") for name in expected),
                external_inputs=["engine", "cases", f"dr{seed}_v10"],
                optional_imports_absent=list(OPTIONAL),
                input_only=True, execute=False, promote=False)
    return files, info


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, metavar="BASE")
    cli.add_argument("--seed", type=int, choices=binding.SEEDS, default=226101)
    args = cli.parse_args()
    print(json.dumps(prepare(args.base, args.seed)[1], sort_keys=True, allow_nan=False))
