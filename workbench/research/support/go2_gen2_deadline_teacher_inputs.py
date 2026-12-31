"""Eight training-only, unbound stop/restart prototypes for a future teacher comparison.

Only signed training inputs, public donor proofs and exclusion fingerprints enter
this preflight. The D2 wrapper uses the frozen reader's 'screen' wire format.
It grants no evaluation, training, submission or promotion authority.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

from ..analysis import go2_gen2_deadline_teacher_exclusions as exclusions
from ..analysis.go2_compound_score import commanded
from ..analysis.go2_gen2_deadline_transfer_pairs import read, require
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_deadline_contract import digest
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..experiments.go2_gen2_surface import surface
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger
from .go2_gen2_criteria import RANDOM, criteria
from .go2_gen2_deadline_qualification import _at_release


PARENT = "75006e442c6dd656edab2bf1b157a66f65104095a9fef079e5a582aa2359bce9"
PLAN = "4ef3368cf59fc6e9eb86928cfcb964e3bf416f3623a6864f233e175bb4e3bbb2"
DRIVES = (("WQ", "AE"), ("AQ", "WE"), ("WQ", "SE"), ("AQ", "DE"))
STOP, RESUME, RELEASE, END = 180, 400, 560, 860


def _donors(base):
    """Recreate the exact 1206 carrier clocks without sourcing any trial outcomes."""
    prior = read(base/"v2-frozen1206/inputs.json", PARENT)
    public = read(base/"v2-qualification1182/qualification.json", exclusions.QUALIFICATION)
    require(prior["draw"] == exclusions.QUALIFICATION and public["donors"] == ledger.DONORS
            and all(prior["jobs"][job]["inputs"] == public["panels"]
                    for job in ("120610", "120620")), "different public carrier provenance")
    folder = base/"v2-input975-split"
    pins = read(folder/"inputs.json", ledger.DONORS)
    result = {}
    for mode, update, mass in (("G", 2, .5), ("H", 3, 1.)):
        name = f"226102-{train.UPDATES[update].name}.json"
        sources = read(folder/name, pins[name])
        train._validate(226102, update, sources, ())
        for key in ("WQ", "AQ"):
            source, = [r for r in sources if r["key"] == key]
            proof, = [p for p in public["proof"] if p["mode"] == mode and p["key"] == key]
            donor = _at_release(source) if mode == "G" else source
            plant = donor["gen2_carry"]["expected"]
            require(proof["source"] == digest(source) and proof["certified"] == digest(donor)
                    and plant["mode"] == mode and plant["payload"]["mass_kg"] == mass
                    and ("gen2_brake_sweep" in donor) == (mode == "G"),
                    "changed 1206 arm schedule or assembly")
            result[mode, key] = donor, proof["source"]
    return result


def _row(donor, original_pin, mode, second):
    key = donor["key"]
    meta = dict(group="teacher", training_only=True, execute=False, promote=False,
                donor=digest(donor), original=original_pin,
                source={k: donor[k] for k in frozen.CHANGED if k in donor})
    row = dict(donor, name=f"teacher-{mode}-{key}-{second}", split="screen",
               n=RELEASE, gen2_restart="stand", deadline_trial=meta,
               switch=[[STOP, [0., 0., 0.]], [RESUME, velocity(second).tolist()]],
               gen2_surface=dict(normal=[1., 0.], offset_m=0., before=.8, after=.8))
    row["scene"] = ledger._identity(row)
    require(frozen.original(row) == donor and restart_clock(row) == (STOP, RESUME, RELEASE)
            and row["tail"] == END-RELEASE and row.get("settle", 180) == 180
            and criteria(row) == RANDOM and surface(row)[2].tolist() == [.8, .8]
            and not {"gen2_impacts", "gen2_terrain", "robust", "boot", "ablate"}.intersection(row),
            "unmatched teacher prototype")
    return deepcopy(row)


def _projection(row, arm):
    """Hash-only training representation of the certified arm samples.

    The G carrier continues past the final release. Extend the zero command
    only on this projection. The actual row must keep its 560-tick release.
    """
    projected = dict(row, split="train")
    del projected["deadline_trial"]
    if "gen2_brake_sweep" in projected:
        del projected["gen2_brake_sweep"]
        projected["gen2_probe"] = dict(row["gen2_probe"], q=arm.tolist())
        if len(arm) > row["n"]:
            projected.update(n=len(arm), switch=[*row["switch"], [row["n"], [0., 0., 0.]]])
    require(train.physical_id(projected) == row["scene"], "different expanded physical identity")
    return projected


def _record(row, projected, arm, second):
    spec = row["gen2_carry"]["expected"]
    clock = [[0, velocity(row["key"]).tolist()], *row["switch"], [RELEASE, [0., 0., 0.]]]
    commands = commanded(row, END)[:END]
    q = arm[np.minimum(np.arange(END), len(arm)-1)]
    probe = np.asarray(row["gen2_probe"]["q"])
    start = row.get("gen2_brake_sweep", {}).get("start", 0)
    require(np.array_equal(q, probe[np.clip(np.arange(END)-start, 0, len(probe)-1)])
            and np.array_equal(commands, commanded(projected, END)[:END]),
            "inconsistent input clock")
    return dict(name=row["name"], mode=spec["mode"], kg=spec["payload"]["mass_kg"],
                first=row["key"], second=second, clock=clock, scene=row["scene"],
                family=train.family(row), projected_family=train.family(projected),
                donor=row["deadline_trial"]["donor"], model=spec["model_sha256"],
                arm_sha256=sha256(q.astype("<f8").tobytes()).hexdigest(),
                command_sha256=sha256(commands.astype("<f8").tobytes()).hexdigest(),
                d2_sha256=digest(row))


def _check(records, projections, inventory):
    # Sweep expansion changes the family representation, so exclude both.
    audit = inventory.check(projections)
    seen = set(inventory.families)
    for item in records:
        families = {item["family"], item["projected_family"]}
        require(families.isdisjoint(seen), "repeated teacher family or alias")
        seen.update(families)
    require(len(records) == audit["scenes"] == audit["families"] == 8, "incomplete draw")
    return dict(audit, excluded_scenes=len(inventory.scenes),
                excluded_families=len(inventory.families))


def prepare(base):
    """Return unbound D2-compatible rows and a controller-independent clock inventory."""
    base = Path(base)
    donors = _donors(base)
    rows, records, projections = [], [], []
    for mode in ("G", "H"):
        group = []
        for first, second in DRIVES:
            donor, pin = donors[mode, first]
            row = _row(donor, pin, mode, second)
            source = frozen.original(row)
            arm = frozen._targets(source)
            projected = _projection(row, arm)
            records.append(_record(row, projected, arm, second))
            group.append(source)
            projections.append(projected)
            rows.append(row)
        frozen.carry.common_plant(group)
    audit = _check(records, projections, exclusions.inventory(base))
    manifest = dict(audit, parent=PARENT, donors=ledger.DONORS, execute=False, train=False,
                    input_only=True, sealed=False, dt_s=.01, settle=180, stop=STOP,
                    resume=RESUME, release=RELEASE, end_exclusive=END, tail=END-RELEASE,
                    mu=.8, terrain="flat", impacts=False, records=records)
    require(digest(manifest) == PLAN, "different teacher prototype registration")
    return rows, dict(manifest, sha256=PLAN)


def fingerprints(base):
    """No XML, worker sources, actor bindings or arm samples in this result."""
    return prepare(base)[1]


def report(info):
    return ("# MPPI 교사 비교용 훈련 입력\n\n"
            "그리퍼 500g과 감싸기 1kg에 네 명령을 적용한 8개 원형이다. "
            "10ms 간격으로 180틱에 정지하고 400틱에 재출발한다. "
            "560틱에 최종 정지한 뒤 300틱을 관찰한다.\n\n"
            f"기존 장면 {info['excluded_scenes']:,}개와 알려진 원형 "
            f"{info['excluded_families']:,}개를 제외했다. 과거 지문 "
            f"{info['legacy_without_family']:,}개는 원형 미상으로 완전한 분리는 미입증이다. "
            "실행·학습·승격은 승인하지 않는다.\n\n"
            f"입력 지문 `{info['sha256']}`\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, metavar="BASE")
    cli.add_argument("--json", action="store_true", help="print only the input manifest")
    args = cli.parse_args()
    info = fingerprints(args.base)
    print(json.dumps(info, sort_keys=True, allow_nan=False) if args.json else report(info), end="\n")
