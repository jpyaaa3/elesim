"""Build the public four-axis study from the identified screen832 worker.

The existing gait, brake, actor and contact guards remain byte-identical.
Only the private arm assembly, timed probe and plane material hooks differ.
No process is launched here.
"""
import ast
from hashlib import sha256
from pathlib import Path


PARENT = {
    "go2_gen2_run.py": "1fe7b9d76a6fe047e443c7f4c67969362275d580682676fa2e2695655a0edc5c",
    "go2_gen2_physics.py": "7772060d6e4d78dda2b56d125a665505aa8e71c6c6d712fc342dd312fe579095",
    "go2_compound_trial.py": "dcc70e2aa028e9507930bb90ec3e60bb596ec40e3991b5b56f4ebcb4436f704d",
    "go2_repair_finish.py": "3d853f3797820f95177eb3ccd330f6e31ae5071d975ca33715686690b05d9bfe",
    "go2_compound_finish.py": "af056e8933fa303be71daa79974747c1cd3f3e32da483b332de3e0a5cd68582a",
    "go2_gen2_actor.py": "3c5be15c5367c1a66c419ed239350ac4a55e9e7a423749360e80c51a823781f7",
    "go2_gen2_walk_support.py": "d2688a5793be2cc8990fa635b8ba0b73d1cb52403a8d23b173c3267567829ae4",
    "go2_gen2_carry.py": "f5df1366f8009d604488cb1603ad77387cb1b5df6b2ea3718f245000b8bf58b3",
    "go2_compound_boot.py": "a95015f8c86af9a5eddc1979d342c74f2e0e37b24c580659f6f82c71e983a5b0",
}
SOURCES = {
    "go2_gen2_carry.py": "d31f79d92f9fd3706b2fc4e3251c1eed6ef283cfc7f3042778ac237f6ff53877",
    "go2_gen2_surface_roles.py": "677f7b6949b8a8a483b14c61691018332f51d584724b49fc6a9fabbf5434e972",
    "go2_gen2_surface_phase_path.py": "1525281b79ade0fcbc6a3c39014e91192ebd3d089020afdb9a96854f71d324fc",
    "go2_gen2_surface_field_path.py": "07198c206797d6b10fd02e5a4472871ed8371caf7203b7189f88d429f16a7675",
    "go2_gen2_surface.py": "762f7e370268ccb4f0b60edab2a9c8ce3d8b635c5dfbabc056fdab323592d58f",
    "go2_gen2_grip_sweep.py": "f3e3deb52a606b63809d701a479375039907c52729dee60e60a4bc91a732127c",
    "go2_gen2_phase_roles.py": "534007a94e22385633a173f749707904e3708a11c0bd2cb4d23ff15f7c01db44",
    "go2_gen2_phase_worker.py": "c10cd2efdaad5cbfbfe3bc2a6aa0be087cdec34ef0792be803146bc35cd8fcc9",
}


def _line(lines, before, after):
    matches = [i for i, line in enumerate(lines) if line.strip() == before]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous phase hook " + before)
    pos = matches[0]
    indent = lines[pos][:len(lines[pos])-len(lines[pos].lstrip())]
    lines[pos:pos+1] = [indent+item for item in after]


def _hooks(name, raw):
    """Insert individual hooks only in the three frozen input files."""
    lines = raw.decode().splitlines()
    if name == "go2_gen2_run.py":
        _line(lines, "from go2_gen2_carry import assembly", ["from go2_gen2_phase_worker import assembly"])
    elif name == "go2_gen2_physics.py":
        _line(lines, "self.q=trajectory(case)", [
            "from go2_gen2_phase_worker import arm_targets", "self.q=arm_targets(case)"])
    elif name == "go2_compound_trial.py":
        _line(lines, "from go2_gen2_carry import HeldTrace, validate",
              ["from go2_gen2_phase_worker import HeldTrace, validate"])
        history = "history0=np.r_[gait.frames.ravel(),gait.action.ravel()]"
        _line(lines, history, [history, "from go2_gen2_surface import SurfaceTrace",
                              "surface_trace = SurfaceTrace(case, robot, ab.trial_floor, mu)"])
        # Domain.before_step runs for all registered phase790 rows. Use the
        # same pre-step foot centers as the controller, then read forces after.
        _line(lines, "domain.before_step(k,s)", ["domain.before_step(k,s)", "surface_trace.before(k,s)"])
        _line(lines, "physics_probe.after(k)", ["physics_probe.after(k)", "surface_trace.after(k)"])
        export = "evidence.update(physics_probe.export())"
        _line(lines, export, [export, "evidence.update(surface_trace.export())"])
    else:
        raise ValueError("unexpected phase hook source")
    text = "\n".join(lines)+"\n"
    compile(ast.parse(text), name, "exec")
    return text.encode()


def modules(parent, source):
    """Return a validated file map. Never change any parent file or hard link."""
    parent, source = Path(parent), Path(source)
    result = {}
    for root, pins in [(parent, PARENT), (source, SOURCES)]:
        for name, expected in pins.items():
            file = root/name
            if file.is_symlink() or not file.is_file():
                raise ValueError("missing phase source "+name)
            raw = file.read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError("changed phase source "+name)
            if root == source:
                compile(raw, name, "exec")
                if name not in PARENT and (parent/name).exists():
                    raise ValueError("unexpected existing phase module "+name)
                result[name] = raw
            elif name in ("go2_gen2_run.py", "go2_gen2_physics.py", "go2_compound_trial.py"):
                result[name] = _hooks(name, raw)
    return result
