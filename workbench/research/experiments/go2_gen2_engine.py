"""Research-only engine overlay from the installed packages and release build inputs."""
from hashlib import sha256
from importlib import metadata, util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

NATIVE = "a659690b7de906e93daabad92237c68b75c716040136fc09cd01cdc47f2d36cf"
OLD = {"rigid_substeps":"4471afb3b09fa22d2f37ba3e63c9b015c4323151d713bef9636101a1167ad564",
       "frozen_import":"c16c94491d46cb84218fd27736fe9d03993bee7d3df5fbfc7a8456152b4aeca1"}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def patch(root, source, reverse=False, check=False):
    cmd = ["patch", "--batch", "--force", "--fuzz=0", "-p0"]
    if reverse:
        cmd.append("--reverse")
    if check:
        cmd.append("--dry-run")
    with source.open("rb") as stream:
        subprocess.run(cmd, stdin=stream, cwd=root, check=True)


def activate(inputs, output):
    """Return the lifetime owner. The caller must keep it until physics is finished."""
    if any(name in sys.modules for name in ("genesis", "quadrants")):
        raise RuntimeError("engine imported before pinning")
    if [metadata.version(n) for n in ("genesis-world","quadrants")] != ["1.4.5","1.3.3"]:
        raise RuntimeError("unexpected engine")
    package = Path(util.find_spec("elesim_sim").origin).parent
    patches = package/"simulation/genesis"
    binary = inputs/("quadrants_python"+sysconfig.get_config_var("EXT_SUFFIX"))
    if digest(binary)!=NATIVE:
        raise ValueError("unverified native extension")
    owner = TemporaryDirectory(prefix="engine-",dir=output)
    root = Path(owner.name)
    # Keep data, CUDA runtime and binary dependencies from the pinned image.
    # Only the Python modules that receive patches and the extension need copying.
    modified = {Path("quadrants/_lib/core")/binary.name}
    for name,expected in OLD.items():
        old=inputs/(name+".patch")
        if digest(old)!=expected:
            raise ValueError("unexpected reference patch")
        for f in (old,patches/old.name):
            for line in f.read_text().splitlines():
                if line.startswith("+++ "):
                    target=Path(line[4:].split()[0])
                    if target.parts[0] not in ("quadrants","genesis") or ".." in target.parts:
                        raise ValueError("invalid patch target")
                    modified.add(target)
    def populate(source,rel):
        (root/rel).mkdir()
        for item in source.iterdir():
            sub=rel/item.name
            if item.name=="__pycache__":
                continue
            if sub in modified:
                shutil.copyfile(item,root/sub)
            elif any(sub in f.parents for f in modified):
                populate(item,sub)
            else:
                (root/sub).symlink_to(item)
    for key in ("genesis","quadrants"):
        populate(Path(util.find_spec(key).origin).parent,Path(key))
    for name in OLD:
        patch(root,inputs/(name+".patch"),reverse=True)
        patch(root,patches/(name+".patch"))
        patch(root,patches/(name+".patch"),reverse=True,check=True)
    shutil.copyfile(binary,root/"quadrants/_lib/core"/binary.name)
    sys.path.insert(0,str(root))
    import genesis
    import quadrants
    for module in (genesis,quadrants):
        if not Path(module.__file__).is_relative_to(root):
            raise RuntimeError("unpatched import")
    fingerprints={str(p):digest(root/p) for p in sorted(modified) if (root/p).exists()}
    (output/"engine.json").write_text(json.dumps(fingerprints,indent=2))
    return owner
