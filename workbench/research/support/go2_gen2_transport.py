"""Public diagnostics using the same registered transport plants as D2."""
import json
from pathlib import Path

from .go2_gen2_screen import ALIGNED_BLOCKS, ALIGNED_INPUTS, digest, resolve

STATIC_PAIRS = {
    "credit42tip": ("trim41tip", "f94e840c79dce1571b543935951d864e2b5f08dcc2b9a07f08b952b82eaac679"),
    "credit42matched": ("trim41matched", "d7c2f980dd6626da5c436fb1b1030bc09820e49e75169a84f8ef0385dfc8a19c"),
}
TRIM_WORKER = {
    "go2_compound_trial.py": "e9536a89e21b814ae6c29d1fb4818554df5f70ca35d54a013c4ac0ea9fefea8f",
    "go2_repair_finish.py": "142de7ee23b90d2d5675ad4ab35c2eb156beac071f4982fa8a811113571f30f3",
    "go2_gen2_stand_trim.py": "ffc7aac141e90d714beb16245b8f55e03fb218b9e3163b22dcad6d373d527427",
    "go2_gen2_carry.py": "40005cfd31863bf80d940d64af7db24ac89febb8786871b457b408b305b993b3",
}
TRIALS = {
    "transfer20tip": ("carry17tip", "f94e840c79dce1571b543935951d864e2b5f08dcc2b9a07f08b952b82eaac679"),
    "transfer20hug": ("rail19cylinder", "ef4bde784e78e0e19d99b4da70874cf1b8bbf63eb96a5968520d1251c4828cbd"),
}


def expand(public, parents):
    if set(parents) != set(ALIGNED_BLOCKS) or len(public) != 8:
        raise ValueError("incomplete transport comparison")
    rows = []
    for c in public:
        rows.append(dict(c, name="base-"+c["name"], gen2_screen="base"))
        for tag in ALIGNED_BLOCKS:
            p = Path(parents[tag])
            spec = dict(mode="gen2", path=str(p), sha256=digest(p))
            rows.append(dict(c, name=tag+"-"+c["name"], gen2_screen=tag, robust=spec))
            if tag.startswith("dr"):
                label = "off"+tag[2:]
                rows.append(dict(c, name=label+"-"+c["name"], gen2_screen=label,
                                 robust=spec, ablate="off"))
    return rows


def registered(root):
    source, pin = (STATIC_PAIRS if root.name in STATIC_PAIRS else TRIALS)[root.name]
    plan = root/"plans/public.json"
    if digest(plan) != pin or digest(root.parent/source/"plans/d2.json") != pin:
        raise ValueError("changed transport reference")
    folder = root/"workbench/research/experiments"
    pins = dict(ALIGNED_INPUTS)
    pins["go2_compound_trial.py"] = "42953b6727115f5a2e45d1c9ff803672ff9ea6e67875c35a31258c73787354b3"
    if root.name in STATIC_PAIRS:
        pins.update(TRIM_WORKER)
    if any(digest(folder/k) != v for k, v in pins.items()):
        raise ValueError("changed support or policy worker")
    parents = resolve(root.parent/"arm16")
    return parents, expand(json.loads(plan.read_text()), parents)
