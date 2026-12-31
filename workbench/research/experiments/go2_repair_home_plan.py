"""Freeze Home control settings once for both the old 287 and the new 14 pairs."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .go2_compound_regression import MODES
from .go2_repair_home import configure_case


@dataclass(frozen=True)
class HomeDesign:
    research_samples: bool
    lateral_moment: float
    lateral_tail: float | None
    forward_landing: list[float] | None
    backward_landing: list[float] | None
    diagonal: list[float] | None
    shift_return: list[float] | None = None
    shear: float | None = None
    last_contact: float | None = None
    receive_mm: float | None = None

    def candidate(self, case):
        # No keying by release time, idle source, friction or evaluation case.
        landing = {"W": self.forward_landing, "S": self.backward_landing}.get(case["key"])
        return configure_case(case, research_samples=self.research_samples, landing=landing,
                              lateral_moment=self.lateral_moment, lateral_tail=self.lateral_tail,
                              diagonal=self.diagonal, shift_return=self.shift_return, shear=self.shear,
                              last_contact=self.last_contact,receive_mm=self.receive_mm)


def paired_plans(old, registration, design):
    original = [c for c in old if c.get("suite") == "R" and c.get("path") == "RHome"]
    held_out = [c for c in registration["conditions"] if c.get("suite") == "R"]
    expected = dict(brake140=140, brake20=20, back5=5, lateral6=6, diagonal32=32,
                    diagonal_extra32=32, pivot48=48, planted4=4)
    if (Counter(c["r_group"] for c in original) != expected
            or len({c["name"] for c in original}) != 287
            or sum(c.get("walk20", False) for c in original) != 20):
        raise ValueError("incomplete or duplicated original R plan")
    if Counter(c["key"] for c in held_out) != Counter(MODES.keys()):
        raise ValueError("expected one new condition per Home direction")
    pairs = {}
    for split, cases in (("full", original), ("novel", held_out)):
        pair_cases = []
        for condition in cases:
            case = dict(condition)
            if split == "novel":
                tag = "N-R-"+case["key"]
                if case.get("condition") != tag or {"path", "name"} & case.keys():
                    raise ValueError("invalid registered R condition")
                case.update(path="RHome", name=f"novel-R-RHome-{case['key']}-000",
                            film=False, boot=True)
            if not case.get("r_home") or case.get("r_research_arm"):
                raise ValueError("R uses the original ideal Home arm")
            pair_cases.extend((case, design.candidate(case)))
        pairs[split] = pair_cases
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("old", "registration", "design", "out"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    design = HomeDesign(**json.loads(args.design.read_text()))
    pairs = paired_plans(json.loads(args.old.read_text()), json.loads(args.registration.read_text()), design)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {"design": asdict(design), "full-pairs": pairs["full"], "novel-pairs": pairs["novel"],
             "full-candidates": [c for c in pairs["full"] if c["path"] != "RHome"]}
    for name, spec in files.items():
        (args.out/(name+".json")).write_text(json.dumps(spec, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
