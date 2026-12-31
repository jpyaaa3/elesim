"""Compose an offline public panel from registered gen2 sources, without executing it."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from .go2_gen2_screen import ARM_INPUTS, ARM_SCREEN, arm_panel, build, resolve
from workbench.tools.bench.evidence import digest


def prepare(root,registry,folder,mode):
    if folder.name!="armscreen15":
        raise ValueError("wrong screen directory")
    plans=folder/"plans"
    plans.mkdir(parents=True,exist_ok=False)
    source=registry/"first/plans/d2.json"
    public=plans/"public.json"
    public.write_text(json.dumps(arm_panel(source,mode),sort_keys=True,allow_nan=False))
    if digest(public)!=ARM_SCREEN[mode]:
        raise ValueError("changed arm tasks")
    code=Path("workbench/research/experiments")
    target=folder/code
    target.mkdir(parents=True)
    with ExitStack() as stack:
        def archive(name):
            return stack.enter_context(tarfile.open(root/f"source-{name}.tar.gz"))
        motion=archive("motionload10")
        terminal=archive("terminal02")
        for name,expected in ARM_INPUTS.items():
            if name in ("go2_gen2_moving.py","go2_gen2_walk_support.py"):
                data=(code/name).read_bytes()
            else:
                data=motion.extractfile(f"motionload10/{code}/{name}").read()
            if sha256(data).hexdigest()!=expected:
                raise ValueError("input mismatch "+name)
            (target/name).write_bytes(data)
        for name,flag in (("go2_gen2_terminal.py","angular135"),("go2_gen2_rebound.py","terminal")):
            data=terminal.extractfile(f"terminal02/{code}/{name}").read()
            (target/name).write_bytes(data)
            (plans/(flag+".sha256")).write_text(sha256(data).hexdigest()+"\n")
    cases=build(public,resolve(root/"armscreen15"))
    if len({c["name"] for c in cases})!=112 or len(cases)!=112:
        raise ValueError("incomplete panel")
    return cases
