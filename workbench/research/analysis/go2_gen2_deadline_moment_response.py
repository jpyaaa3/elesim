"""Three-way physical response to the first changed 1233 motor write, public data only.

Use the same Sim app and common/protocol PYTHONPATH as the 1233 provenance audit.
Select partial results with repeated --suffix, e.g. --suffix 11 --suffix 12.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_moment_report as audit
from .go2_gen2_deadline_failure_clock import leg_motion
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


DELAYS = (2, 8, 17)
NAMES = ("v10", "감쇠", "반대")


@dataclass(frozen=True)
class Trace:
    states: np.ndarray
    writes: np.ndarray
    fault: str

    def __post_init__(self):
        x, w = self.states, self.writes
        n = len(w)
        require(n > 0 and x.shape == (n+1, 59) and w.shape == (n, 19)
                and np.isfinite(x).all() and np.isfinite(w).all()
                and np.array_equal(x[:, 0], np.arange(n+1))
                and (w[:, 0] == 1.).all() and np.isin(w[:, 1], (0., 1.)).all(),
                "invalid physical or writer clock")


def first(before, after, declared):
    """Find the earliest *issued* change independently of the CTS request or trigger."""
    a, b = before.writes, after.writes
    n = min(len(a), len(b))
    changed = np.flatnonzero((a[:n, 1] != b[:n, 1]) |
                             (a[:n, -12:] != b[:n, -12:]).any(axis=1))
    j = int(changed[0]) if len(changed) else None
    require(j == declared, "wrong first write")
    if j is None:
        require(np.array_equal(before.states, after.states) and before.fault == after.fault,
                "changed outcome without a write")
        return None
    require(a[j, 1] == b[j, 1] == 0. and
            np.array_equal(before.states[:j+1], after.states[:j+1]),
            "different pre-write state or motor mode")
    return b[j, -12:] - a[j, -12:]


@dataclass(frozen=True)
class Sample:
    rl: float
    rr: float
    roll: float
    pitch: float
    wx: float
    wy: float

    @property
    def support(self):
        return ("–", "L", "R", "LR")[int(self.rl > 5.) + 2*int(self.rr > 5.)]

    @property
    def metrics(self):
        return self.rl, self.rr, max(abs(self.roll), abs(self.pitch)), np.hypot(self.wx, self.wy)


def at(trace, tick):
    """The terminal observation is valid. Later samples must never reuse it."""
    if tick >= len(trace.states):
        return None
    require(tick >= 0, "negative physical clock")
    return Sample(*trace.states[tick, [12, 13, 4, 5, 17, 18]])


def directions(triple):
    """Strict bracketing of the parent. A tie, including zero loads, is not a reversal."""
    if any(s is None for s in triple):
        return None
    base, damp, reverse = (s.metrics for s in triple)
    return tuple("↓" if d < b < r else "↑" if d > b > r else "·"
                 for b, d, r in zip(base, damp, reverse, strict=True))


def cohort(traces, rows):
    """Group only first writes at the same state, excluding later, history-dependent stops."""
    require(0 in traces and traces.keys()-{0} == rows.keys() and rows and rows.keys() <= {1, 2},
            "wrong sign selection")
    groups = {}
    for sign, row in rows.items():
        j = row["writer"]["first"]
        delta = first(traces[0], traces[sign], j)
        if j is None:
            continue
        stop, = [s for s in row["stops"] if s["first_local"] == j]
        t = stop["release"]
        require(0 < t <= j < t+24 and np.array_equal(delta, stop["torque_delta_nm"]),
                "wrong stop or applied torque")
        u = leg_motion(traces[0].states[t-1, 56:59])
        key = j, t, u
        groups.setdefault(key, {})[sign] = delta
    for (j, t, command), deltas in sorted(groups.items()):
        # Clipping can change the magnitudes or eliminate a component entirely.
        # Require counteracting torque on at least one joint and no cooperating pair.
        opposed = False
        if len(deltas) == 2:
            product = deltas[1]*deltas[2]
            opposed = bool((product < 0.).any() and not (product > 0.).any())
        indices = [0, *sorted(deltas)]
        for delay in DELAYS:
            samples = [at(traces[i], j+delay) for i in indices]
            yield dict(j=j, release=t, command=command, ms=delay*10, indices=indices,
                       samples=samples, opposed=opposed,
                       signs=directions(samples) if opposed else None)


def load(base, series, stored, digest):
    require(stored["evidence"]["hash"] == digest, "wrong archive")
    with source(base/("v2-raw"+series), stored) as z:
        trace = Trace(z["rows"], z["write"], str(z["fault"]))
    require(len(trace.writes) == stored["ticks"] and trace.fault == stored["fault"],
            "different terminal state")
    return trace


def panel(base, prefix, suffixes, jobs, stage, inputs):
    seed = 226100 + int(prefix)
    controls = audit.original.baseline(base, seed)
    parent = controls[1]["parent"]
    rows, scores = {}, {}
    for suffix in suffixes:
        sign = int(suffix[1])
        rows[sign], _ = audit.checked(base, suffix, controls, jobs, stage, inputs)
        scores[sign] = read(base/("v2-control1233"+suffix)/"scores.json")["records"]["parent"]
        require(scores[sign].keys() == rows[sign].keys() == parent.keys(), "different 1233 panel")
    for scene, ref in sorted(parent.items(), key=lambda kv: (kv[1]["arm"]["mode"], kv[1]["key"])):
        same = {i: records[scene] for i, records in rows.items()}
        pin, = {r["hashes"][0] for r in same.values()}
        traces = {0: load(base,"1206",ref,pin)}
        for i, row in same.items():
            require((row["scene"],row["arm"],row["key"]) == (scene,ref["arm"]["mode"],ref["key"]),
                    "different case")
            traces[i] = load(base,"1233",scores[i][scene],row["hashes"][1])
        yield seed, ref["arm"]["mode"], ref["key"], scene[:8], traces, same


def line(name, r):
    def cell(fn):
        return " / ".join("OOB" if s is None else fn(s) for s in r["samples"])
    loads = cell(lambda s: f"{s.rl:.2f},{s.rr:.2f} {s.support}")
    angles = cell(lambda s: f"{s.roll:+.3f},{s.pitch:+.3f}")
    rates = cell(lambda s: f"{s.wx:+.3f},{s.wy:+.3f}")
    label = "/".join(NAMES[i] for i in r["indices"])
    signs = "".join(r["signs"]) if r["signs"] else "OOB" if r["opposed"] else "미대조"
    return (f"|{name}|{r['command']}|{r['j']} (+{10*(r['j']-r['release'])})|{label}|"
            f"{r['ms']}|{loads}|{angles}|{rates}|{signs}|")


def render(panels, suffixes):
    detail, protection, coverage, signs = [], [], [], []
    for seed, arm, key, scene, traces, rows in panels:
        name = f"{seed} {arm} {key} {scene}"
        data = list(cohort(traces,rows))
        for sign in sorted(rows):
            coverage.append((seed, sign, rows[sign]["writer"]["first"] is not None))
        for r in data:
            detail.append(line(name,r))
            if r["opposed"]:
                signs.append((seed, r["ms"], r["signs"]))
        if any(z.fault for z in traces.values()):
            for sign,z in sorted(traces.items()):
                s = at(z,len(z.writes))
                protection.append(f"|{name}|{NAMES[sign]}|{z.fault or '완주'}|{len(z.writes)}|"
                                  f"{s.rl:.2f},{s.rr:.2f} {s.support}|{s.roll:+.3f},{s.pitch:+.3f}|"
                                  f"{'OOB' if z.fault else '–'}|")
    counts,summary = [],[]
    for seed in sorted({s for s,_,_ in coverage}):
        for sign in (1,2):
            matches = [hit for s,i,hit in coverage if (s,i)==(seed,sign)]
            if matches:
                counts.append(f"|{seed}|{NAMES[sign]}|{len(matches)}|{sum(matches)}|{matches.count(False)}|")
        for delay in DELAYS:
            selected = [a for s,ms,a in signs if (s,ms)==(seed,delay*10)]
            if not selected:
                continue
            complete = [a for a in selected if a is not None]
            columns = [" / ".join(str(sum(a[i]==v for a in complete)) for v in ("↓","↑","·"))
                       for i in range(4)]
            summary.append(f"|{seed}|{10*delay}|{len(complete)}|{len(selected)-len(complete)}|"
                           +"|".join(columns)+"|")
    return "\n".join([
        "# 1233 · 최초 토크 차이 이후 양방향 응답", "",
        f"공개 1206 v10과 1233 {', '.join(sorted(suffixes))}을 비교했다. 시드별 같은 장면에서 "
        "모터 기록을 다시 대조해 첫 출력 차이 j까지 물리 상태가 일치하는지 확인했다. "
        "출력이 같은 장면은 끝까지 상태와 보호 사유가 같다. 학습·승급 판정은 하지 않는다.", "",
        "|시드|설정|검산|변경|동일|","|---|---|---|---|---|",*counts,"",
        "## 같은 틱에 반대 토크가 실제 전달된 장면", "",
        "한 관절 이상이 반대로 변하고 같은 방향으로 변한 관절이 없는 경우만 센다. "
        "각 칸은 감쇠 < 원본 < 반대 / 감쇠 > 원본 > 반대 / 그 외 건수다. 동률은 그 외에 포함한다. "
        "기울기는 롤·피치 중 절댓값 최대, 각속도는 몸통 x·y 성분의 벡터 크기다. "
        "방향은 반올림 전에 판정했고 작거나 일시적인 차이도 포함한다.", "",
        *(["|시드|ms|3자 관측|OOB|RL|RR|기울기|각속도|","|---|---|---|---|---|---|---|---|",*summary]
          if summary else ["같은 시드에서 두 부호를 대조할 수 있는 장면이 없다."]), "",
        "## 장면별 첫 개입", "",
        "G는 그리퍼, H는 감싸기다. 장면명은 최초 명령이며 직전 열은 실제 정지 직전 명령이다. "
        "j의 괄호는 정지 요청 후 ms다. 이후 시각은 j부터 세고 후속 제어의 영향도 포함한다. "
        "각 실행 값은 설정 순서로 나란히 표시했다. L·R은 왼쪽·오른쪽 뒷발 하중이 5N을 넘는 경우다. "
        "–는 둘 다 5N 이하라는 뜻이다. 이 지표만으로 전도 여부를 정하지 않는다. "
        "기호는 RL·RR·기울기·각속도 순으로 위 세 범주를 ↓·↑·가운뎃점으로 나타낸다.", "",
        "|시드·장면|직전|j (+ms)|설정|ms|RL,RR N 지지|롤,피치 °|ωx,ωy rad/s|방향|",
        "|---|---|---|---|---|---|---|---|---|",*detail,"",
        "## 한 실행이라도 보호 종료된 장면", "",
        "각 실행 자체의 마지막 관측값이다. OOB는 기록 범위 밖이다. 보호 뒤의 상태와 전도 여부는 추정하지 않았다.", "",
        "|시드·장면|설정|종료|마지막 틱|RL,RR N 지지|롤,피치 °|종료 뒤|",
        "|---|---|---|---|---|---|---|",*protection,""])


def report(base, stage, inputs, suffixes):
    require(suffixes and set(suffixes) <= set(audit.pairs.SUFFIXES)
            and len(set(suffixes)) == len(suffixes), "invalid 1233 selection")
    contents(base/"v2-frozen1233/stage.sha256", stage)
    jobs, _, _ = audit.pairs.frozen_jobs(base, inputs)
    panels = (record for prefix in sorted({s[0] for s in suffixes})
              for record in panel(base,prefix,sorted(s for s in suffixes if s[0]==prefix),
                                  jobs,stage,inputs))
    return render(panels, suffixes)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--stage", required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--suffix", choices=audit.pairs.SUFFIXES, action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or audit.pairs.SUFFIXES), end="")
