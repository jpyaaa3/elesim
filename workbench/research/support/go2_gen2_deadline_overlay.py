"""Build deadline-only worker sources without editing the verified parent tree."""
from pathlib import Path


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unknown or already patched worker line " + old)
    return text.replace(old, new)


def _compile(files):
    for name, source in files.items():
        compile(source, name, "exec")
    return files


def inference(parent, research):
    """Return only the two files needed for inference and signed probes."""
    name = "go2_robust_control.py"
    text = (Path(parent)/name).read_text()
    marker = '        elif spec["mode"] == "gen2":'
    text = _replace(text, marker, '''        elif spec["mode"] == "gen2" and "deadline" in spec:
            if __package__:
                from .go2_gen2_deadline import Actor
            else:
                from go2_gen2_deadline import Actor
            self.actor = Actor(spec)
''' + marker)
    actor = "go2_gen2_deadline.py"
    return _compile({name: text.encode(), actor: (Path(research)/"experiments"/actor).read_bytes()})


def _surface(text):
    init = "surface_trace = SurfaceTrace(case, robot, ab.trial_floor, mu)"
    text = _replace(text, init, init+' if "gen2_surface" in case else None')
    # Floor variation does not require moving the arm. The old worker nested
    # these operations under domain/physics_probe, absent from the floor block.
    for depth, call in ((8, "surface_trace.before(k,s)"), (8, "surface_trace.after(k)"),
                        (4, "evidence.update(surface_trace.export())")):
        text = _replace(text, "\n"+" "*(depth+4)+call,
                        "\n"+" "*depth+"if surface_trace is not None:\n"+" "*(depth+4)+call)
    return text


def trial(raw):
    """Gate the phase790 SurfaceTrace when executing an unaltered nominal mate."""
    text = raw.decode()
    if not ("surface_trace = None" in text and "if surface_trace is not None:" in text):
        text = _surface(text)
    marker = "    parser.add_argument('--boot',action='store_true')"
    text = _replace(text, marker, marker+"\n    parser.add_argument('--deadline-collect',action='store_true')")
    marker = "        from go2_robust_train import train"
    text = _replace(text, marker, """        if args.deadline_collect:
            from go2_gen2_deadline_split import collect as train
        else:
            from go2_robust_train import train""")
    compile(text, "go2_compound_trial.py", "exec")
    return text.encode()


def _runner(text):
    legacy = '    if any(c.get("credit_version") == 4 or "gen2_stage_four" in c or "gen2_impacts" in c'
    if legacy in text:
        text = _replace(text, legacy,
                        legacy.replace("if any(", 'if not all(c.get("credit_version") == 5 for c in trials) and any('))
    marker = '    parser.add_argument("--parent", type=Path)'
    text = _replace(text, marker, marker+'\n    parser.add_argument("--deadline-collect", action="store_true")')
    marker = '    if args.parent is not None and not training:'
    text = _replace(text, marker, '''    if args.deadline_collect and (not training or args.parent is None):
        raise ValueError("split acquisition needs a signed plan and its parent")
''' + marker)
    marker = '    return version, checkpoint'
    text = _replace(text, marker, '''    if any("gen2_deadline" in c or c.get("credit_version") == 5 for c in trials):
        if __package__:
            from . import go2_gen2_deadline as policy
            from .go2_gen2_deadline_contract import contract
        else:
            import go2_gen2_deadline as policy
            from go2_gen2_deadline_contract import contract
        for c in trials:
            contract(c)
        policy.read(path, checkpoint, frozen=policy.anchor(trials[0]["robust"]))
''' + marker)
    marker = 'sys.argv=["go2_compound_trial","--boot","--plan",str(args.plan),"--out",str(out)]'
    if text.count(marker) != 2:
        raise ValueError("unknown trial launcher")
    text = text.replace(marker, marker+' + (["--deadline-collect"] if args.deadline_collect else [])')
    marker = '    if training:\n        branch = trials[0]["branch"]'
    return _replace(text, marker, marker.replace("if training:", "if training and not args.deadline_collect:"))


def _trainer(text):
    marker = '    path, checkpoint = Path(initial["path"]), initial["sha256"]'
    text = _replace(text, marker, '''    deadline = any("gen2_deadline" in c or c.get("credit_version") == 5
                   or "deadline" in c["robust"] for c in plan)
    if deadline:
        if __package__:
            from .go2_gen2_deadline_train import register
        else:
            from go2_gen2_deadline_train import register
        loader, writer, credit, update = register(plan)
''' + marker)
    # A registered deadline batch can contain both impact and matched control
    # trajectories. Only the mixed-material prefix verifier accepts this case.
    marker = '        if impacts and (initial["mode"] != "gen2" or not all('
    return _replace(text, marker, marker.replace('if impacts', 'if not deadline and impacts'))


def overlay(parent, research):
    """Experiment-directory files. Stage trial(raw) and plant adapters separately."""
    files = inference(parent, research)
    experiments = Path(research)/"experiments"
    for name in ("go2_gen2_deadline_train.py", "go2_gen2_deadline_contract.py",
                 "go2_gen2_deadline_split.py",
                 "go2_gen2_tracking_credit.py", "go2_robust_reward.py"):
        files[name] = (experiments/name).read_bytes()
    name = "go2_gen2_criteria.py"
    files[name] = (Path(research)/"support"/name).read_bytes()
    name = "go2_robust_train.py"
    files[name] = _trainer((Path(parent)/name).read_text()).encode()
    name = "go2_gen2_run.py"
    files[name] = _runner((Path(parent)/name).read_text()).encode()
    # Aggregation only reads the checkpoint. It must not import the Sim
    # runtime, even indirectly through the online shear basis.
    name = "go2_robust_actor.py"
    text = (Path(parent)/name).read_text()
    text = _replace(text, "    from go2_repair_finish import _reaction_torque\n", "")
    text = _replace(text, "    from .go2_repair_finish import _reaction_torque\n", "")
    marker = "    return _reaction_torque(q, f).ravel()[JOINT_ORDER] / 20."
    text = _replace(text, marker, """    if __package__:
        from .go2_repair_finish import _reaction_torque
    else:
        from go2_repair_finish import _reaction_torque
""" + marker)
    files[name] = text.encode()
    return _compile(files)
