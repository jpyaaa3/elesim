"""Pre-register the public 32-case reference, including the frozen landing profile."""
import json
from pathlib import Path
from workbench.research.experiments.go2_repair_evaluation import controller


def baseline():
    return [controller(dict(name=f"d2-{key}-{n}", key=key, n=n, tail=220), "D2")
            for n in (350,385,432,491) for key in sorted("WQ WE SQ SE AQ AE DQ DE".split())]


if __name__ == "__main__":
    print(json.dumps(baseline(),indent=2))
