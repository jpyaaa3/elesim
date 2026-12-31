"""Prepare matched training with the arm and terminal controller used in armscreen15."""
from pathlib import Path
import json
import sys

from workbench.tools.bench.evidence import digest
from .go2_gen2_screen import BLOCKS


def supported_cases(cases):
    result = []
    for case in cases:
        if (case.get("split") != "train" or case.get("path") != "D2"
                or case.get("robust", {}).get("mode") != "gen2"
                or case.get("arm_diagnostics") is not True
                or bool(case.get("dynamic")) == bool(case.get("gen2_ideal"))
                or any(k in case for k in ("gen2_terminal", "gen2_walk_support",
                                           "gen2_dynamic_support", "ablate", "gen2_glide"))):
            raise ValueError("expected original paired D2 training case")
        support = (dict(gen2_dynamic_support="carriage") if case.get("dynamic")
                   else dict(gen2_walk_support="gravity"))
        result.append(dict(case, gen2_terminal="angular135", credit_mode="same_tick", **support))
    return result


def prepare(root):
    plans = {}
    for tag, expected in BLOCKS.items():
        src = root/"paired-v1"/tag/"plans/d2.json"
        if digest(src) != expected:
            raise ValueError("changed training parent " + tag)
        plans[tag] = supported_cases(json.loads(src.read_text()))
    target = root/"paired-aligned-v3"
    target.mkdir(exist_ok=False)
    for tag, cases in plans.items():
        dest = target/tag/"plans/d2.json"
        dest.parent.mkdir(parents=True)
        dest.write_text(json.dumps(cases, sort_keys=True, allow_nan=False))
        print(tag, digest(dest))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
