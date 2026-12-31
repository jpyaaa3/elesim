"""Balanced, immutable first-stage batches for the stdlib-only scheduler."""
from hashlib import sha256
import json
from pathlib import Path
import sys

SOURCES = {
    "A": "7232ae04875ed3ac55e7807116bca2e64dbbd2c8ef6d538db7bdd22b7c67d721",
    "B": "d6a5fc852042393931fed69f6baaf7b7546226fc22e7085d99f3f6b7eec84fec",
}
DIRECTIONS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
SWITCHES = ("turn_on", "turn_off", "left", "right")


def batches(source):
    seen = set()
    for split, expected in SOURCES.items():
        data = (source / (split+".json")).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("changed development inputs")
        lookup = {c["name"]: c for c in json.loads(data)}
        for r in range(4):
            group = []
            for i, key in enumerate(DIRECTIONS):
                for kind in ((r+i)%4, SWITCHES[(r-i)%4]):
                    c = lookup.pop(f"{split}-{key}-{kind}")
                    if c["scene"] in seen or c["split"] != split or c["key"] != key:
                        raise ValueError("duplicate or misplaced scene")
                    seen.add(c["scene"])
                    group.append(dict(c, gen2_dynamic_support="carriage") if c.get("dynamic")
                                 else dict(c, gen2_walk_support="gravity"))
            yield f"dev16{split.lower()}{r}", json.dumps(group, sort_keys=True, allow_nan=False).encode()
        if lookup:
            raise ValueError("unused cases")


if __name__ == "__main__":
    for name, data in batches(Path(sys.argv[1])):
        print(f'    "{name}": "{sha256(data).hexdigest()}",')
