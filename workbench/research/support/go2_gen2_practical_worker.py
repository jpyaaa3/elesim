"""Construct a private training overlay on the audited phase790 inputs.

This only produces source bytes. An observed G500 failure, a signed public
practice plan, four checked parents and a separate dispatch are still needed.
The screen worker, official sequence and existing checkpoints stay unchanged.
"""
from hashlib import sha256
from pathlib import Path

if __package__:
    from .go2_gen2_phase_bundle import _line
else:
    from go2_gen2_phase_bundle import _line


# Physical inputs shared with the untrained, two-actor phase comparison.
_PARENT = {
    "go2_gen2_run.py": "eae59772aa33cf5435754e64666fbe762296062b673e0619f87623ffd767958c",
    "go2_compound_trial.py": "49275a20abeb2bc7ea8936a71382af12e10b00d8cf9c3d135ca59c5dfdfeaa5a",
    "go2_gen2_physics.py": "f2ebf652d1b14d0f2c3f469b2bcef646859e271901861ff9eba89a2129b6033f",
    "go2_gen2_phase_worker.py": "c10cd2efdaad5cbfbfe3bc2a6aa0be087cdec34ef0792be803146bc35cd8fcc9",
    "go2_gen2_actor.py": "3c5be15c5367c1a66c419ed239350ac4a55e9e7a423749360e80c51a823781f7",
    "go2_robust_train.py": "58e7be76bae77e36ed417498b03a6db215462b63ee077ae08f6664f0523fdcc5",
}
_CREDIT = {
    "go2_gen2_credit_clock.py": "886c0087b847bb8941e870c7467d582a237f8dafa31390ee06d85f6c5fbb9be6",
    "go2_gen2_tracking_credit.py": "8f89af9b9178f1247e8132522cf9ec7b5078c14c93b57796a29c073cd45f372e",
    "go2_robust_reward.py": "7049b0740533f3c50c19f987934ef441c76fe7818ec47bbff599ba82c8e5c347",
    "go2_gen2_criteria.py": "1e75de8192589d8a66d12f589fc1053a9faca339950a2e80d457cdd7632bbb4f",
}


def _pinned(path, pin):
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing direct worker input " + path.name)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("unexpected worker input " + path.name)
    return raw


def _adapt(name, raw):
    lines = raw.decode().splitlines()
    if name == "go2_gen2_run.py":
        # Check the original paired plan before initialize binds the private
        # copy of the parent. Individual rollouts are validated again below.
        key = 'training = all("train_block" in c for c in trials)'
        _line(lines, key, [key, "from go2_gen2_practical_grip import verify_batch",
                           "verify_batch(trials)"])
    elif name == "go2_compound_trial.py":
        # The nominal mate has neither a surface nor a Domain or motion probe.
        init = "surface_trace = SurfaceTrace(case, robot, ab.trial_floor, mu)"
        _line(lines, init, [init+' if "gen2_surface" in case else None'])
        for call in ("surface_trace.before(k,s)", "surface_trace.after(k)",
                     "evidence.update(surface_trace.export())"):
            _line(lines, call, ["if surface_trace is not None:", "    "+call])
    elif name == "go2_gen2_phase_worker.py":
        _line(lines, "return roles.check_role(case, case.get(\"gen2_screen\"))",
              ["from go2_gen2_practical_grip import original", "return original(case)"])
        # Batch order was checked before initialize. Each _original below
        # now checks the actual parent that initialize bound to the row.
        _line(lines, "roles.check_panel(trials)", [])
        # The two role imports are inference-only. This standalone copy uses
        # its own branch verifier and the original physical path verifier.
        _line(lines, "from . import go2_gen2_phase_roles as roles", [])
        _line(lines, "import go2_gen2_phase_roles as roles", [])
        lines[0] = '"""Private four-axis gripper motion for signed v10 practice pairs.'
    elif name == "go2_gen2_credit_clock.py":
        # The formal schedule maps update 10 to reversal. Never change that
        # version map or make an actor report a fabricated update count.
        _line(lines, "return surface_clock(c, rules)", ["return practical_clock(c, rules)"])
        _line(lines, "from .go2_gen2_surface_credit import surface_clock",
              ["from ..support.go2_gen2_practical_grip import practical_clock"])
        _line(lines, "from go2_gen2_surface_credit import surface_clock",
              ["from go2_gen2_practical_grip import practical_clock"])
    else:
        raise ValueError("unexpected training hook")
    source = ("\n".join(lines)+"\n").encode()
    compile(source, name, "exec")
    return source


def overlay(parent, research, *, authority_pin):
    """Build the changed files for an isolated copy of the inference plant."""
    parent, research = Path(parent), Path(research)
    inputs = {k: _pinned(parent/k, pin) for k, pin in _PARENT.items()}
    files = {k: _pinned(research/("support" if k == "go2_gen2_criteria.py" else "experiments")/k,
                        pin) for k, pin in _CREDIT.items()}
    verifier = "go2_gen2_practical_grip.py"
    files[verifier] = _pinned(research/"support"/verifier, authority_pin)
    for k in ("go2_gen2_run.py", "go2_compound_trial.py", "go2_gen2_phase_worker.py"):
        files[k] = _adapt(k, inputs[k])
    clock = "go2_gen2_credit_clock.py"
    files[clock] = _adapt(clock, files[clock])
    return files
