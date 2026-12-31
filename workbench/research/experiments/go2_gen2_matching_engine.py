"""Research-only loader for an already patched Sim installation, December 22 baseline."""
from hashlib import sha256
from importlib import import_module, metadata, util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


VERSIONS = {"genesis-world": "1.4.5", "quadrants": "1.3.3"}
OLD = {
    "rigid_substeps": "4471afb3b09fa22d2f37ba3e63c9b015c4323151d713bef9636101a1167ad564",
    "frozen_import": "c16c94491d46cb84218fd27736fe9d03993bee7d3df5fbfc7a8456152b4aeca1",
}
PATCHES = {
    "stationary_joints": "dfa378b8786f4996d2220a5dd8a268b8cb933c6bfc26531413ae482cac9d1bbf",
    "rigid_substeps": "b8155db16f31e0e22701c356696ec17f53907d8f1badfac5ab2d721dff76d353",
    "frozen_import": "45349ff02fe7c0d7461a5f08f72a37fa9f5c7e2907614ae8d96d7b3cf638ef0b",
}
# jobs-supportempty03/optimized/work/trials/engine.json, including its original serialization.
ENGINE_SHA256 = "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e"
ENGINE = {
    "genesis/engine/simulator.py": "d89de31b72707a04a73908c5751bd639dd0096bb95f31d2b2e699ead73d83b1f",
    "genesis/engine/solvers/rigid/abd/accessor.py": "9e30cff1d2e4c314b7f086043ef53d92eb540a648d4cb1491b617eae0618f96f",
    "genesis/engine/solvers/rigid/collider/collider.py": "61eb7bc9e41891ef6f9e8102ae9b23bf7bcdb4e2809434b82eaeb0e25edab810",
    "genesis/engine/solvers/rigid/constraint/solver.py": "cf5b03a0b75700c443e730107c0cf71ab1b1662bc0b5aabdb9b3384daf2245c1",
    "genesis/engine/solvers/rigid/constraint/solver_breakdown.py": "a4d8d8317c0402d33226ded13567b592efdae97abc263d37271c6ac6153be86e",
    "genesis/engine/solvers/rigid/rigid_solver.py": "fb6dbdb2bf2519224e4992def59deb4f8fc087aa6a7a142c01f97b11f000ec81",
    "genesis/ext/pyrender/font.py": "237ea246cbff9934db400d22d9dbb4649cf30f2abfe8a29e95b58df5a6a64ecd",
    "genesis/ext/pyrender/jit_render.py": "94006282cd948dc93042a214f3d3feb6065b03357d982497f056cf331452ba8d",
    "genesis/ext/pyrender/renderer.py": "614cfa529c45222a81667bf462c277dcdb127347cdd5cace4678ba02b41849f1",
    "genesis/ext/pyrender/utils.py": "2fac2a3aa0a6abac11477d81d5946532fa94b4aeba24bf97afbf849f443676b0",
    "genesis/vis/rasterizer.py": "8e430dafe398c48d7470dd63e50f1b33390cda9679801757dd8fb5c5ed7aa2e2",
    "genesis/vis/rasterizer_context.py": "63b3f9ead17e2b3cf4ea0aec386bfac0ff41e972b312a0df3077b6809211947f",
    "genesis/vis/visualizer.py": "dfa68d033145deb4597be517c3da888c8f87ea54811497062a21fe8c04e8e41d",
    "quadrants/_lib/core/quadrants_python.cpython-310-x86_64-linux-gnu.so": "a659690b7de906e93daabad92237c68b75c716040136fc09cd01cdc47f2d36cf",
    "quadrants/lang/_rigid_replay.py": "bc8fb014bdda3ea898332ae5d441b28dca149997b471b16056d0622482050dda",
    "quadrants/lang/kernel.py": "e3b375c5cb93ddef273b593dcbf6992ec5b03587dab72638e634589cff20a011",
    "quadrants/lang/kernel_impl.py": "50b54b052084d6121915197fe283a0ed9921e2ed1f5adb3117077828f5b1b7bc"
}
# Additional patched modules in laptop-goal.REZ8Z1u2/flushfinal/engine.C6GdgJ.
STATIONARY = {
    "genesis/constants.py": "df18ec993d29934a89dc18e0140da9195beb373ec3bca5925871a4f251932184",
    "genesis/engine/solvers/rigid/abd/forward_dynamics.py": "a127f7936ee6eafb1403452cc37504f4980e499939918e66d4c1ca9a343e9c3b",
    "genesis/engine/entities/rigid_entity/rigid_entity.py": "e07923a5f96665575270738ba4d2a4d7e4f151b632cc3e178018e6bc62cfb238",
}
EXTENSION = "quadrants/_lib/core/quadrants_python.cpython-310-x86_64-linux-gnu.so"
NATIVE = ENGINE[EXTENSION]


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"unmatched engine input: {path}")


def overlay(root, packages, binary):
    """Copy every pinned module, sharing only unmodified files from the image."""
    targets = {Path(name): pin for name, pin in (ENGINE | STATIONARY).items()}
    parents = {parent for name in targets for parent in name.parents}

    def populate(src, rel):
        (root/rel).mkdir()
        for item in src.iterdir():
            path = rel/item.name
            if item.name == "__pycache__":
                continue
            if path in targets:
                shutil.copyfile(binary if str(path) == EXTENSION else item, root/path)
            elif path in parents:
                populate(item, path)
            else:
                (root/path).symlink_to(item)

    for name, package in packages.items():
        populate(package, Path(name))
    for path, pin in targets.items():
        checked(root/path, pin)


def verify_patches(root, patches):
    for name, pin in PATCHES.items():
        source = patches/(name+".patch")
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"unmatched Sim patch: {name}")
        subprocess.run(["patch", "--batch", "--dry-run", "--reverse", "--force", "--fuzz=0", "-p0"],
                       cwd=root, input=raw, check=True)


def load(root):
    sys.path.insert(0, str(root))
    try:
        for name in ("genesis", "quadrants"):
            module = import_module(name)
            if Path(module.__file__).parent != root/name:
                raise RuntimeError(f"unexpected import location: {name}")
        native = {Path(m.__file__).resolve() for m in tuple(sys.modules.values())
                  if getattr(m, "__file__", None) and Path(m.__file__).name == Path(EXTENSION).name}
        if native != {root/EXTENSION}:
            raise RuntimeError("unverified loaded Quadrants binary")
        checked(root/EXTENSION, NATIVE)
    finally:
        sys.path.remove(str(root))


def activate(inputs, output):
    """Return the overlay owner for go2_gen2_run to release after physics."""
    if any(k.split(".")[0] in ("genesis", "quadrants", "quadrants_python") for k in sys.modules):
        raise RuntimeError("engine imported before pinning")
    if any(metadata.version(name) != version for name, version in VERSIONS.items()):
        raise RuntimeError("unexpected engine version")
    if "quadrants_python"+sysconfig.get_config_var("EXT_SUFFIX") != Path(EXTENSION).name:
        raise RuntimeError("unexpected extension ABI")
    for name, pin in OLD.items():
        checked(inputs/(name+".patch"), pin)
    binary = inputs/Path(EXTENSION).name
    checked(binary, NATIVE)
    packages = {name: Path(util.find_spec(name).origin).parent.resolve()
                for name in ("genesis", "quadrants", "elesim_sim")}
    patches = packages.pop("elesim_sim")/"simulation/genesis"
    installed = packages["quadrants"].parent/EXTENSION
    installed_pin = digest(installed)
    manifest = json.dumps(ENGINE, indent=2).encode()
    if sha256(manifest).hexdigest() != ENGINE_SHA256:
        raise ValueError("incorrect reference manifest")
    owner = TemporaryDirectory(prefix="engine-", dir=output)
    root = Path(owner.name).resolve()
    try:
        overlay(root, packages, binary)
        verify_patches(root, patches)
        load(root)
        audit = dict(versions=VERSIONS, patches=PATCHES, reverse_dry_run=list(PATCHES),
                     stationary=STATIONARY, reference_patches=OLD, installed_native=installed_pin,
                     loaded_native=NATIVE, native_source="engine-input", engine_sha256=ENGINE_SHA256)
        with (output/"engine-audit.json").open("x") as stream:
            json.dump(audit, stream, indent=2, sort_keys=True)
        with (output/"engine.json").open("xb") as stream:
            stream.write(manifest)
    except BaseException:
        owner.cleanup()
        raise
    return owner
