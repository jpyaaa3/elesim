"""Server-side handoff from six replayed updates to the exposed 16-case screen.

Every input is a committed development artifact. Never call the private sampler.
The score of the first eight cases can stop a branch. Passing this screen only
makes the candidate eligible for further checks.
"""
from argparse import ArgumentParser
import os
import json
from pathlib import Path

from . import go2_gen2_deadline_fit as fit
from . import go2_gen2_deadline_selection as panel
from . import go2_gen2_deadline_training_selection as judge
from . import go2_gen2_deadline_training_screen as screen


def verified(folder):
    result = fit.read(folder.parent/"v2-deadline968"/folder.name/"result.json")
    fit.require(result["state"] == "verified", "upstream verification required")
    fit.checked(folder, "review.ok", result["review"])


def lineage(folders, seed):
    fit.require(len(folders) == 6, "incomplete training block")
    for folder in folders:
        verified(folder)
    actors = fit.read(folders[-1]/"paired.json")["actors"]
    final = {}
    parents = []
    for name in ("dr", "nom"):
        branch = name + str(seed)
        actor = actors[branch]
        path = Path(actor["path"])
        fit.require(fit.pin(path) == actor["pin"] and path.name == branch+"-v16.npz",
                    "unverified terminal checkpoint")
        parents.append(dict(checkpoint=path, pin=actor["pin"], variant="actor"))
        final[name] = {"candidate":dict(checkpoint=actor["pin"])}
    fit.require(judge._chain(folders, seed, final), "incomplete paired replay")
    return parents


def sources(base, cfg, actors):
    core = base/cfg["core"]
    tag = "dr"+str(cfg["seed"])
    source = core/tag
    if cfg["panel"] == "pulse":
        core.mkdir(exist_ok=False)
        role = screen.combined(None, base/"v2-screen975-dev", panel.SCREEN, source,
                               actors=actors, template=base/"v2-dev994"/tag/"worker")
        fit.marks(core/"stage.sha256", sorted(p for p in source.rglob("*") if p.is_file()))
    else:
        pulse = base/cfg["previous"]
        verified(pulse)
        first = fit.read(pulse/"registration.json")
        fit.require(first["core"] == core.name and first["seed"] == cfg["seed"], "wrong pulse")
        fit.checked(core,"stage.sha256",first["source"])
        role = first["role"]
    fit.require(fit.pin(source/"role.json") == role, "role changed")
    layout = fit.read(source/"role.json")
    fit.require(judge._check_code(source,layout) == judge.BASELINE_CODE, "different inference code")
    for label, actor in zip(("dr","nom"), actors, strict=True):
        fit.require(layout["pins"]["roles"][label]["actor"] == actor["pin"], "different seed or weights")
    return dict(core=core.name, source=fit.pin(core/"stage.sha256"), role=role, tag=tag)


def decision(result, phase):
    dr = result["summary"]["dr"]
    expected = {"pulse":8, "restart":16}[phase]
    fit.require(dr["measured"] == expected and len(result["parity"]) == 16,
                "missing trials or unequal reload")
    if result["impossible"] or dr["observed"] != expected:
        return "stop"
    if phase == "pulse":
        return "continue"
    if not (result["screen_pass"] and result["training_budget_verified"]):
        return "stop"
    return "further_checks"


def run(kit):
    fit.checked(kit, "files.sha256")
    base = kit.parent
    cfg = fit.read(kit/"request.json")
    seed = cfg["seed"]
    phase = cfg["panel"]
    fit.require(seed in (226101,226102) and int(os.environ["GO2_BOARD"]) == cfg["board"],
                "wrong selection authority")
    controls = base/cfg["baseline"]
    verified(controls)
    panels = [controls]
    chain = [base/name for name in cfg["chain"]]
    actors = lineage(chain, seed)
    if phase == "restart":
        previous = base/cfg["previous"]
        verified(previous)
        if fit.read(previous/"decision.json")["next"] != "continue":
            fit.store(kit/"decision.json", dict(next="skipped", reason="pulse", promote=False))
            fit.marks(kit/"review.ok", [kit/"files.sha256", kit/"decision.json", previous/"decision.json"])
            return
        panels.append(previous)
    reg = sources(base,cfg,actors)
    reg.update(seed=seed, board=cfg["board"], groups={cfg["trial"]:phase})
    fit.store(kit/"registration.json",reg)
    panel.run(kit,False)
    # The physical receipt is retained even if the independent scorer rejects it.
    (kit/"review.ok").rename(kit/"acquisition.ok")
    report = judge.assess(panels+[kit],source=base/"v2-screen975-dev",
                          top=fit.top_of(kit),chains={seed:chain})
    result = report["results"][seed]
    after = decision(result, phase)
    raw = json.dumps(report,sort_keys=True,allow_nan=False,default=lambda x:x.tolist())
    with (kit/"scores.json").open("x") as out:
        out.write(raw)
    summary = dict(next=after, seed=seed, phase=phase, promote=False, sealed=False,
                   results=result["summary"], score=fit.pin(kit/"scores.json"))
    fit.store(kit/"decision.json",summary)
    fit.marks(kit/"review.ok",[kit/n for n in ("registration.json","files.sha256","acquisition.ok",
                                              "decision.json","scores.json")])
    print(summary,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("kit",type=Path)
    run(parser.parse_args().kit.resolve(strict=True))
