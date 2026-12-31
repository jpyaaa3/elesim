"""Replay the 1233 public support-moment probes and compare them to 1206 v10."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_moment_pairs as pairs
from . import go2_gen2_deadline_receive_gates as gates
from . import go2_gen2_deadline_rehost_report as original
from .go2_gen2_deadline_clip_clock import FEET
from .go2_gen2_deadline_compress_report import pair
from .go2_gen2_deadline_failure_clock import leg_motion, longest
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_pick_report import distance_line, prior_failure
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


OFFSETS = (1, 8, 24)
JOINTS = tuple(leg+"_"+joint for leg in FEET for joint in ("hip", "thigh", "calf"))


def response(x, start, end):
    """The first state that can reflect write j is j+1, even on a CTS update."""
    require(0 <= start and end < len(x), "bad response clock")
    if end <= start:
        return None
    post = x[start+1:end+1]
    low = post[:, 10:14] <= 5.
    def duration(i, j):
        return 10*longest(low[:, i] & low[:, j])
    def sample(k):
        if start+k > end:
            return None
        state = x[start+k]
        return (float(state[4]), float(state[5]), float(state[17]), float(state[18]),
                tuple(state[10:14]))
    return dict(ms=10*len(post), samples=[sample(k) for k in OFFSETS],
                roll=float(abs(post[:, 4]).max()), pitch=float(abs(post[:, 5]).max()),
                left=duration(0, 2), right=duration(1, 3), rear=duration(2, 3),
                tail=None if len(low)<10 else tuple(np.flatnonzero(low[-10:].all(axis=0))))


def intervention(x, y, stop, first):
    """Use each stop's own local action, including a later action on a divergent state."""
    t, k = stop["release"], stop["first_local"]
    active = stop["local_ticks"]
    require(k == (active[0] if active else None), "wrong local action")
    if k is None:
        return None
    require(t > 0 and t <= stop["trigger"] <= k < t+24 and k < len(y)-1
            and first is not None and first <= k, "invalid correction clock")
    command = leg_motion(y[t-1, 56:59])
    require(command in ("WQ","WE","AQ","AE","DQ","DE"), "unexpected turn")
    delta = np.asarray(stop["torque_delta_nm"])
    ground = np.asarray(stop["ground_n"])
    target = np.asarray(stop["step"])
    require(delta.shape == (12,) and ground.shape == (4,) and target.shape == (2,)
            and np.isfinite(np.r_[delta,ground,target]).all() and np.any(delta),
            "missing motor change")
    joint = int(abs(delta).argmax())
    until = t+300 if stop["restart"] is None else stop["restart"]
    a, b = min(until,len(x)-1), min(until,len(y)-1)
    require(k < b <= t+300, "action after stop")
    # Use the common prefix for angle peaks and support loss. Terminal loads
    # separately cover each run's actual endpoint, including protection.
    return dict(command=command, phase="최종" if stop["restart"] is None else "중간",
                direct=k == first, tick=k, release=t, trigger=stop["trigger"],
                active=len(active), joint=JOINTS[joint], delta=delta[joint],
                ground=ground, target=target, left=response(x,k,min(a,b)),
                right=response(y,k,min(a,b)), ends=(response(x,k,a),response(y,k,b)))


def observed(a, b, old, new, seed, row):
    x, y = gates.replay(a, old, seed), gates.replay(b, new, seed)
    stops = gates.stops(x, y, old, new)
    first = row["writer"]["first"]
    actions = [intervention(x,y,s,first) for s in row["stops"]]
    actions = [s for s in actions if s is not None]
    if first is None:
        require(not actions and row["original"] == row["pulse"] and np.array_equal(x,y)
                and all(s.before == s.after for s in stops), "changed unedited outcome")
    else:
        require(actions and actions[0]["direct"] and np.array_equal(x[:first+1],y[:first+1])
                and row["writer"]["mode"] == "torque_Nm", "wrong first physical write")
    return dict(row, stops=stops, actions=actions, early=prior_failure(row),
                peak_deg=(old["stop"]["tilt"], new["stop"]["tilt"]),
                excess_ticks=(old["stop"]["excess_ticks"], new["stop"]["excess_ticks"]))


def checked(base, suffix, controls, jobs, stage, inputs):
    number = "1233"+suffix
    name = "v2-control"+number
    job = jobs[number]
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    queue = base/"v2-deadline968"/name
    result = read(queue/"result.json")
    require(result["state"] == "verified" and result["code"] == 0
            and sha256(contents(queue/"job.json")).hexdigest() == result["request"]
            and read(queue/"job.json")["priority"] == job["priority"], "different admission")
    original.engine(base, number, job, False)
    launcher = contents(base/name/"run.sh").decode().splitlines()
    require(f"export GO2_REHOST_INPUTS={inputs}" in launcher
            and f'test "$(sha256sum stage.sha256 | cut -c1-64)" = {stage}' in launcher,
            "different launch pins")
    scores, missing, _ = pairs.provenance(base, number, seed, job, study=study)
    prior, baseline = controls
    contents(base/job["reference"]/"scores.json", job["reference_scores"])
    path = base/"v2-review1233"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified support moment study")
    a, b = base/"v2-raw1206", base/"v2-raw1233"
    rows, samples = {}, {}
    for scene, older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a, b, older, newer, seed, (study, set(scores)))
        rows[scene] = row
        with source(a, older) as left, source(b, newer) as right:
            samples[scene] = observed(left, right, older, newer, seed, row)
    changed = sum(r["writer"]["first"] is not None for r in rows.values())
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name, sha256(contents(path)).hexdigest(), str(changed)], "server audit mismatch")
    return rows, samples


def vector(values, fmt):
    return "/".join(format(v,fmt) for v in values)


def detail(label, action):
    def age(key):
        return (action[key]-action["release"])*10
    def last(side):
        if not side or side["tail"] is None:
            return "–"
        return "·".join(FEET[i] for i in side["tail"]) or "없음"
    name = f"|{label}{action['phase']} {action['command']}|"
    direct = "최초" if action["direct"] else "후속"
    command = (f"{name}{direct}|{age('trigger')}|{age('tick')}|{action['active']}|"
               f"{vector(action['target'],'+.3f')}|{vector(action['ground'],'+.2f')}|"
               f"{action['joint']} {action['delta']:+.5f}|")
    a, b = action["left"], action["right"]
    snapshots = []
    for index, delay in enumerate(OFFSETS):
        samples = [s["samples"][index] if s else None for s in (a,b)]
        def cell(i):
            if i == 4:
                return pair(*(vector(s[i],".1f") if s else None for s in samples))
            return pair(*(s[i] if s else None for s in samples), "+.4f")
        snapshots.append(f"{name}{delay*10}|"+"|".join(cell(i) for i in range(5))+"|")
    def metric(key, fmt=""):
        return pair(*(s[key] if s else None for s in (a,b)), fmt)
    ends = action["ends"]
    support = (f"{name}{a['ms'] if a else '–'}|{metric('roll','.3f')}|{metric('pitch','.3f')}|"
               f"{metric('rear')}|{metric('left')}|{metric('right')}|"
               f"{pair(*(s['ms'] if s else None for s in ends))}|{pair(*(last(s) for s in ends))}|")
    return command, snapshots, support


def failures(label, row):
    def first(key):
        event = row[key]["first_violation"]
        if event is None:
            return "–"
        return f"{event['tick']} {event['reason']}"
    j = row["writer"]["first"]
    status = "출력 동일" if j is None else "이미 미달" if row["early"] else (
        "기존 통과" if row["original"]["passed"] else "미달 전")
    return (f"|{label}{'–' if j is None else j}|{status}|{first('original')}|{first('pulse')}|"
            f"{pair(*row['peak_deg'],'.4f')}|{pair(*row['excess_ticks'])}|")


def report(base, stage, inputs, suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(set(suffixes)) == len(suffixes), "invalid 1233 selection")
    contents(base/"v2-frozen1233/stage.sha256", stage)
    jobs, _, _ = pairs.frozen_jobs(base, inputs)
    controls = {}
    totals, changes, actions, states, support, safety, failures_at, hold, travel = ([] for _ in range(9))
    for suffix in sorted(suffixes):
        seed = 226100+int(suffix[0])
        if seed not in controls:
            controls[seed] = original.baseline(base,seed)
        _, samples = checked(base, suffix, controls[seed], jobs, stage, inputs)
        rows = sorted(samples.values(), key=lambda r: (r["arm"], r["key"], r["scene"]))
        label = "감쇠" if suffix[-1] == "1" else "반대"
        planned = sum(bool(r["active_ticks"]) for r in rows)
        written = sum(bool(r["actions"]) for r in rows)
        early = sum(r["early"] for r in rows)
        for key, title in (("original", "v10"), ("pulse", label)):
            counts = "–|–|–|–|" if key == "original" else f"{planned}|{written}|{early}|{len(rows)-written}|"
            totals.append(summarize(rows,seed,key,title)
                          +f"{sum(r[key]['precise_stand'] for r in rows)}|"+counts)
        prefix = f"{seed}|{label}|"
        changes.append(gates.summary(prefix,rows))
        for row in rows:
            name = prefix+f"{row['arm']} {row['key']} {row['scene'][:8]}|"
            safety.append(gates.scene_lines(prefix,row)[0])
            if row["actions"] or row["original"]["first_violation"]:
                failures_at.append(failures(name,row))
            for action in row["actions"]:
                command, samples_at, after = detail(name,action)
                actions.append(command)
                states.extend(samples_at)
                support.append(after)
            if row["actions"]:
                for stop in row["stops"]:
                    hold.append(gates.stop_lines(name,stop)[0])
                    travel.append(distance_line(name,stop))
    return "\n".join([
        "# 1233 · 감속 중 지지발 수직력 배분", "",
        f"GPU1 공개 대조 {len(suffixes)}/4묶음. 시드와 방향마다 같은 16장면에서 1206 v10 원본 → 변경 순이다. "
        "G는 그리퍼 500g, H는 감싸기 1kg이다. 좌우 발의 표기 순서는 FL/FR/RL/RR이다. 학습과 승급은 없다.", "",
        "|시드|설정|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|최종 정밀 기립|보정 요청|모터 변경|이미 미달|출력 동일|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", *totals, "",
        "회복·상실은 종합 판정이 바뀐 장면 수다. 첫 모터 변경과 같은 틱까지 관측된 원본 위반은 이미 미달로 센다. "
        "해당 위반은 그 명령으로 되돌릴 수 없다. 출력이 같을 때는 물리 상태와 판정도 같은지 검산했다.", "",
        "|시드|설정|회복|상실|고정 수|원본 중앙값 °|변경 중앙값 °|10% 감소|개선 요건|거리 증가 / 완전 관측|거리 미비교|정밀 상실|퇴보·확인 장면|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|", *changes, "",
        "기존 개선 요건은 순복구 또는 원본에서 첫 미달이 기울기인 고정 집단의 최초 초과량 중앙값 10% 감소다. "
        "통과는 0, 다른 사유 미달은 비교 불가다. 거리와 정밀 상실은 모터 변경 장면의 중간·최종 정지별로 센다. "
        "정밀은 별도 진단이다. 신규 보호·성공 상실·안전 악화·거리 증가는 확대 중단 사유다.", "",
        "## 실제 토크가 달라진 정지", "",
        "각 정지 요청부터 첫 보정과 실제 토크가 바뀐 시각이다. 최초는 원본과 같은 상태다. 후속은 앞선 변경의 영향이 "
        "남은 상태에서 같은 시각의 자체 보정 전후를 대조했다. 토크 차이는 첫 변경 틱의 클립 후 절댓값 최대 관절이다. "
        "모멘트는 수평 몸통축 기준 목표 반력 모멘트다. 지면에 가하는 힘은 위가 양수다.", "",
        "|시드|설정|시작 장면|직전 명령|개입|첫 보정 ms|첫 출력 ms|출력 틱 수|목표 x/y Nm|지면 힘 변화 N|토크 차이 Nm|",
        "|---|---|---|---|---|---|---|---|---|---|---|", *actions, "",
        "## 각 정지에서 첫 토크 변경 후 반응", "",
        "시각은 해당 정지에서 토크가 처음 바뀐 시점 기준이다. 후속은 원본과 같은 시각의 경로 비교로 앞선 효과를 포함한다. "
        "각속도는 몸통 x/y축, 하중은 발별 실측 수직력이다. 양쪽이 함께 관측된 시점만 비교한다.", "",
        "|시드|설정|시작 장면|직전 명령|경과 ms|롤 °|피치 °|각속도 x rad/s|각속도 y rad/s|하중 N|",
        "|---|---|---|---|---|---|---|---|---|---|", *states, "",
        "## 후속 지지와 보호 직전", "",
        "첫 출력 10ms 뒤부터 재출발 요청 또는 먼저 끝난 정지까지 최대 절댓값과 두 발 모두 5N 이하인 최장 연속 시간을 비교했다. "
        "마지막 두 열은 각자 관측한 시간과 마지막 100ms 내내 5N 이하였던 발이다. 보호 종료 이후의 전도 여부는 알 수 없다.", "",
        "|시드|설정|시작 장면|직전 명령|공통 ms|롤 °|피치 °|양 뒷발 ms|왼쪽 두 발 ms|오른쪽 두 발 ms|각 관측 ms|끝 저하중 발|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|", *support, "",
        "## 출력 변경 장면의 기립과 거리", "",
        "중간 220틱, 최종 300틱의 끝까지 유지한 틱 수를 괄호에 넣었다. 재출발은 요청부터 첫 새 CTS까지다.", "",
        "|시드|설정|시작 장면|정지|관측 틱|기능|정밀|재출발 ms|", "|---|---|---|---|---|---|---|---|", *hold, "",
        "정지 거리는 요청 지점 대비 XY 순변위다. 둘 다 끝까지 관측된 정지에서 반올림 전에 비교했다. "
        "공통 차이는 같은 관측 시점까지 변경에서 원본을 뺀 값이다. –는 미관측 또는 해당 없음이다.", "",
        "|시드|설정|시작 장면|정지|거리|순변위 mm|최대 이탈 mm|공통 틱|공통 변위 차이 mm|공통 최대 차이 mm|",
        "|---|---|---|---|---|---|---|---|---|---|", *travel, "",
        "## 전체 장면의 판정과 첫 미달", "",
        "|시드|설정|장면|모터|종합|균형|기능 기립|명령|보호 종료|퇴보·확인 항목|",
        "|---|---|---|---|---|---|---|---|---|---|", *safety, "",
        "아래는 출력이 바뀌었거나 원본이 미달한 장면이다. 시각은 시행 시작부터 센 물리 틱이다. "
        "최대각과 초과 틱은 중단까지 관측한 롤·피치 기준이다.", "",
        "|시드|설정|시작 장면|첫 모터 변경|개입 시점|원본 첫 미달|변경 첫 미달|최대각 °|초과 틱|",
        "|---|---|---|---|---|---|---|---|---|", *failures_at, ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--stage", required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--suffix", choices=pairs.SUFFIXES, action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or pairs.SUFFIXES), end="")
