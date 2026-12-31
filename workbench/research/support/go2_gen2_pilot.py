"""Public actuator/return integrity check. Excluded from candidate budgets."""
import json
from pathlib import Path


def build(public):
    switches = [c for c in public if c["name"].startswith("turn-")]
    if len({c["key"] for c in switches}) != 8 or len(switches) != 8:
        raise ValueError("Incomplete switch set")
    result = []
    for i, c in enumerate(switches + switches[:2]):
        for sign in (1, -1):
            result.append(dict(c, name=f"learn-{i}-{sign}", branch="pilot", split="train",
                               train_block=0, train_budget=10240,
                               robust=dict(mode="gen2", sign=sign, sigma=.12, noise=226010+i)))
    return result


if __name__ == "__main__":
    root = Path("local/go2-gen2-1222g1")
    output = root/"train/plans/d2.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build(json.loads((root/"first/plans/d2.json").read_text())),
                                 sort_keys=True))
