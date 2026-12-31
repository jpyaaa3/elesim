"""Read-only minimum exclusions for prospective public-simulator teacher training.

Pass one training prototype per row *before* binding controllers or seeds.
No sealed inputs, draws, simulations, registrations or output files are used.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import sys

if __name__ == "__main__":
    # Match the public handoff CLI. Never import a worker from the supplied BASE.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

from .go2_gen2_deadline_transfer_pairs import contents, read, require
from ..support import go2_gen2_deadline_training as train
from ..support.go2_gen2_deadline_training_protected import exclusions


QUALIFICATION = "4e9422d1e138ecfd4f7e1ee0b7d89f05bef48d740510a4a38eae8fca8b4aba94"
SPLITS = "23d75b96cf21b89b53ad6d7d332ddadf7fa58dd7150e288cfed59bfe4051bdcf"
TRAINING = "749cd9e5d2457c8ffc8f49885dded689e6b8071435f703b33fb0323710a2f393"
DRILL = "86840e7aac901a3789efadcecef7591da0a0206bf9c05519841becf274e4c641"


@dataclass(frozen=True)
class Inventory:
    scenes: frozenset[str]
    families: frozenset[str]
    legacy_without_family: int

    def check(self, rows):
        """Reject repeats in the source ledgers and within a new draw."""
        scenes, families = set(), set()
        for i, row in enumerate(rows):
            require(row.get("split") == "train" and "deadline_trial" not in row,
                    f"row {i}: expected a training prototype")
            scene, family = train.physical_id(row), train.family(row)
            require(row.get("scene", scene) == scene and row.get("family", family) == family,
                    f"row {i}: inconsistent identity")
            require(scene not in self.scenes and scene not in scenes, f"row {i}: repeated scene")
            require(family not in self.families and family not in families, f"row {i}: repeated family")
            scenes.add(scene)
            families.add(family)
        require(scenes, "empty teacher draw")
        return dict(training_only=True, promote=False, scenes=len(scenes), families=len(families),
                    legacy_without_family=self.legacy_without_family, full_separation_proven=False)


def _history(base):
    """Only the legacy deny-list hashes and signed public training rows are read."""
    registered = read(base/"v2-brake780/registered.json", TRAINING)
    files = contents(base/"v2-drill779/inputs.sha256", DRILL)
    pins = {name:pin for pin, name in (line.split() for line in files.decode().splitlines())}
    require(registered["training_only"] and not registered["promote"]
            and pins["plans/excluded.json"] == registered["prior"], "wrong training lineage")
    # The local copy is named 778. Its bytes must match 779's signed plan list.
    folder = base/"v2-drill778"
    denied = read(folder/"excluded.json", registered["prior"])
    cases = []
    for branch, ids in registered["scenes"].items():
        name = branch+".json"
        rows = read(folder/name, pins["plans/"+name])
        require(all(r["branch"] == branch and r["split"] == "train"
                    and r["scene"] == train.physical_id(r) for r in rows)
                and {r["scene"] for r in rows} == set(ids), "unmatched v10 training inputs")
        cases.extend(rows)
    return frozenset(denied), train.inventory(cases)


def _public(base):
    folder = base/"v2-qualification1182"
    record = read(folder/"qualification.json", QUALIFICATION)
    ledger = read(folder/"splits.json", SPLITS)
    require(record["inventory"] == SPLITS and record["counts"] == exclusions(ledger),
            "different public exclusion chain")
    aliases = read(base/"v2-public-halfload/restart.json", record["halfload"])
    # This public 750 g variant shares selection families, not physical IDs.
    require(sorted(r["scene"] for r in aliases) == record["aliases"]
            and all(r["split"] == "screen" and r["scene"] == train.physical_id(r)
                    and train.family(r) in ledger["selection"]["family"] for r in aliases),
            "different selection aliases")
    return ledger, record["aliases"]


def inventory(base):
    base = Path(base)
    ledger, aliases = _public(base)
    denied, v10 = _history(base)
    scenes = frozenset(aliases).union(v10["scene"], *(v["scene"] for v in ledger.values()))
    families = frozenset(v10["family"]).union(*(v["family"] for v in ledger.values()))
    # IDs in the deny-list may also appear in a newer signed family inventory.
    # Never attempt to recover a missing family from a withheld input.
    return Inventory(scenes | denied, families, len(denied - scenes))


def check_candidates(base, rows):
    return inventory(base).check(rows)


def report(base):
    data = inventory(base)
    return ("# MPPI 교사 훈련용 최소 제외 목록\n\n"
            f"중복 제거 후 물리 장면 지문 {len(data.scenes):,}개와 알려진 원형 지문 "
            f"{len(data.families):,}개를 제외한다. 과거 제외 지문 중 {data.legacy_without_family:,}개는 "
            "원형을 확인할 수 없어 완전한 원형 분리는 미입증이다.\n\n"
            "제외 목록에는 예약 지문도 포함된다. 실제 실행 수와 구분한다. "
            "미사용 입력은 읽지 않았으며 이 검사는 학습이나 승격을 승인하지 않는다.\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, metavar="BASE")
    print(report(cli.parse_args().base), end="")
