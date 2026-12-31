"""Bind the 16 exploratory scenes to paired v9 actors and the preceding v3."""
import json
from pathlib import Path

from .go2_gen2_loaded_schedule import allocation, schedule, successor
from .go2_gen2_screen import digest, resolve

PANELS = {
    "screen36arm": "e716f6cde1270a9a8019cc71fe6ea7cf4f8586e5f71684734c13b86609d6f92f",
    "screen36tip": "ff3cab43e71b6c803dfeaf1b7f745318a8af08e986781198f2a2ea96b8c830d3",
    "screen36hug": "bbb0a87b4a52a49eac7ecde80f4ab0a6ee4db301be80e052c1c41e422ea6299d",
}
SEEDS = (226101, 226102)


def checkpoints(root):
    original = resolve(root/"arm16")
    result = {}
    for seed in SEEDS:
        parents, plans = schedule(root, "edge", seed)
        outputs = {tag: successor(root,"edge",tag,plans[tag],path) for tag,path in parents.items()}
        report = json.loads((root/f"block34-edge-{seed}-paired.json").read_text())
        if (report["seed"] != seed or report["group"] != "edge"
                or report["paired_ticks"] != allocation("edge")[1] or report.get("training_only") is not True
                or report["inputs"] != {tag:digest(path) for tag,path in parents.items()}
                or report["outputs"] != {tag:digest(path) for tag,path in outputs.items()}):
            raise ValueError("unverified final update")
        result.update({tag:str(path.resolve()) for tag,path in outputs.items()})
        result[f"prev{seed}"] = original[f"dr{seed}"]
    return result


def expand(cases, weights):
    if set(weights) != {f"{prefix}{seed}" for prefix in ("dr","nom","prev") for seed in SEEDS}:
        raise ValueError("incomplete stage-two actors")
    actors = {"base": {}}
    for tag, path in sorted(weights.items()):
        expected = "dr"+tag[4:]+"-v3.npz" if tag.startswith("prev") else tag+"-v9.npz"
        if Path(path).name != expected:
            raise ValueError("wrong stage-two weight")
        spec = dict(mode="gen2", path=str(path), sha256=digest(Path(path)))
        actors[tag] = dict(robust=spec)
        if tag.startswith("dr"):
            actors["off"+tag[2:]] = dict(robust=spec, ablate="off")
    return [dict(c, name=tag+"-"+c["name"], gen2_screen=tag, gen2_stage_two=True, **fields)
            for c in cases for tag, fields in actors.items()]


def registered(work):
    public = work/"plans/public.json"
    if digest(public) != PANELS[work.name]:
        raise ValueError("changed stage-two panel")
    weights = checkpoints(work.parent)
    return weights, expand(json.loads(public.read_text()), weights)
