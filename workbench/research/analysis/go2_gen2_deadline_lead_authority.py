"""Audit pre-contact command opportunities on exposed 1206 and 1215 v10 traces."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from . import go2_gen2_deadline_edge_pairs as match
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_failure_clock import leg_motion
from .go2_gen2_deadline_rehost_report import baseline, contents, require, source
from ..support.go2_gen2_deadline_swing_pulse import relative_height


def trigger(obs, target, start):
    """First eligible update at this release. No future contact or height enters the decision."""
    vx, vy, turn = obs[start-1, :3]
    if vx <= 0. or vy or not turn:
        return None
    for k in range(start+start%2, start+9, 2):
        loads = obs[k-1:k+1, 12:14]
        for i in (0,1):
            if ((loads[:, i] <= 5.).all() and (loads[:, 1-i] > 7.).all()
                    and not target[k, 14+i:26:4].any()):
                return k, i
    return None


def opportunity(obs, target, start):
    """The observed first crossing bounds the offline opportunity, never the action."""
    eligible = trigger(obs, target, start)
    if eligible is None:
        return None
    k, leg = eligible
    crossings = np.flatnonzero(obs[k+1:start+25,12+leg] > 5.)
    if not len(crossings):
        return dict(leg=leg, begin=k-start, contact=None)
    touchdown = k+1+int(crossings[0])
    # The final low-to-low difference ends at state touchdown-1. The
    # write at touchdown-1 cannot change that already measured state.
    ticks = range(k,touchdown,2)
    return dict(leg=leg, begin=k-start, contact=touchdown-start, updates=len(ticks),
                before_speed=sum(i < touchdown-1 for i in ticks),
                rise=1000.*(relative_height(obs[k])-relative_height(obs[k-2]))[leg])


def front_counts(obs, target, start):
    ticks = np.arange(start+start%2, start+24, 2)
    low = obs[ticks,12:14] <= 7.
    basis = np.stack([brake._basis(obs[i]) for i in ticks])
    def active(a):
        return (a.reshape(-1,3,4)[:,:,:2] != 0.).any(axis=1)
    unit, requested, applied = (active(a) for a in
                                (basis, target[ticks,2:14], target[ticks,14:26]))
    return dict(low=int(low.sum()), high=int((~low).sum()), basis=int(unit[low].sum()),
                direct=int(requested[low].sum()), applied=int(applied[low].sum()),
                support=int(applied[~low].sum()))


def audit(z, row, start, seed, weights):
    check_archive(z,row,"parent",seed)
    result = brake.window(z,start,weights)
    require(result["complete"], "incomplete 240 ms")
    f, y, phase = z["robust_feedback"], z["robust_targets"], z["robust_phase"]
    require(phase[start-1] == "walk" and leg_motion(f[start-1,:3]) in ("WE","WQ")
            and np.array_equal(f[start-1:start+25,12:16],z["rows"][start-1:start+25,10:14]),
            "not a synchronized turn stop")
    return dict(seed=seed, command=leg_motion(f[start-1,:3]), passed=row["passed"],
                first=not np.any(phase[:start]=="decel"), timing=opportunity(f,y,start),
                torques=result["delivered_ticks"], peak=result["peak_nm"], **front_counts(f,y,start))


def collect(base):
    original, matched, weights = [], [], {}
    for seed in (226101,226102):
        path = base/f"v2-handoff1198/weights/dr{seed}-v10.npz"
        with np.load(BytesIO(contents(path,brake.V10[seed])), allow_pickle=False) as cp:
            weights[seed] = cp["actor"][brake.BRAKE]
        for row in baseline(base,seed)[1]["parent"].values():
            with source(base/"v2-raw1206",row) as z:
                f = z["robust_feedback"]
                for stop in [*row["tracking"]["pauses"],row["stop"]]:
                    t = stop["release"]
                    if t < len(f) and leg_motion(f[t-1,:3]) in ("WQ","WE"):
                        label = row["arm"]["mode"]+" "+row["key"]
                        original.append(dict(label=label, **audit(z,row,t,seed,weights[seed])))
    for scene,pair in match.split(base):
        for seed,(item,row) in pair.items():
            with source(base/"v2-match1215",row) as z:
                matched.append(dict(label=scene[:12],
                                    **audit(z,row,item["release"],seed,weights[seed])))
    require(len(original) == len(matched) == 6 and all(r["first"] for r in original),
            "unexpected public inventory")
    return original, matched


def report(base):
    lines = ["# 전진 선회 감속의 학습 출력과 앞발 보정 가능 시간", "",
             "기존 공개 기록만 사용했다. 앞발 표본은 50Hz 갱신마다 좌우를 따로 세었다. "
             "저하중은 7N 이하이며 기저·요청·적용은 각각 단위 이득, 실제 정책 출력, 제한 후 관절 보정이 "
             "0이 아닌 횟수다. 토크는 관측과 기본 목표를 고정한 채 제동 보정만 0으로 감쇠시킨 경우와 비교했다. "
             "기존 모터 제한을 적용하고 100Hz에서 한 관절이라도 차이가 있는 틱과 최대 절댓값을 기록했다.", "",
             "진입은 감속 시작 0~80ms의 짝수 갱신 중 같은 앞발 두 연속 표본이 5N 이하, 반대 발은 7N 초과이고 "
             "해당 앞발의 기존 보정이 0인 첫 시점이다. 높이 변화는 그때까지 20ms 동안 몸통 원점에 대한 발의 "
             "수직 변위이며 진입 판단에 쓰지 않았다. 첫 하중은 해당 발이 처음 5N을 넘은 시점이다.", "",
             "갱신은 진입부터 첫 하중 직전까지 가능한 20ms 명령 수다. 속도 열은 첫 하중 직전 두 저하중 "
             "표본 간 속도에 영향을 줄 시간이 있던 명령 수다. 실제 작동 횟수나 착지 변화량은 아니다. "
             "첫 감속이 아닌 행의 괄호는 해당 정지에 새로 허용한다고 가정한 시간이며 실제 규칙에서는 제외한다.", ""]
    for title, rows in zip(("1206 · 팔 하중과 시작 키","1215 · 장면 지문"),collect(base)):
        lines += ["## "+title,"",
                  "|장면|시드|직전|종합|≤7N 표본·기저·요청·적용|>7N 적용/표본|토크 틱/24 · Nm|첫 감속|발·진입→첫 하중 ms|높이 변화 mm|갱신·속도|",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows,key=lambda v:(v["label"],v["seed"])):
            hit = r["timing"]
            timing, height, counts = "없음","—","—"
            if hit:
                foot = ("FL","FR")[hit["leg"]]
                contact = hit["contact"]
                timing = f"{foot} {10*hit['begin']}→"+("미확인" if contact is None else str(10*contact))
                if contact is not None:
                    height = f"{hit['rise']:+.2f}"
                    counts = f"{hit['updates']} · {hit['before_speed']}"
                if not r["first"]:
                    timing, height, counts = (f"({v})" for v in (timing,height,counts))
            lines.append(f"|{r['label']}|{r['seed']}|{r['command']}|{'통과' if r['passed'] else '미달'}|"
                         f"{r['low']} · {r['basis']} · {r['direct']} · {r['applied']}|{r['support']}/{r['high']}|"
                         f"{r['torques']}/24 · {r['peak']:.4f}|{'예' if r['first'] else '아니오'}|"
                         f"{timing}|{height}|{counts}|")
        def total(key):
            return sum(r[key] for r in rows)
        opportunities = sum(bool(r["first"] and r["timing"]) for r in rows)
        lines += ["",f"저하중 앞발 직접 적용 {total('applied')}/{total('low')}, "
                  f"7N 초과 적용 {total('support')}/{total('high')}, 토크 차이 {total('torques')}/{24*len(rows)}틱. "
                  f"분석한 감속 중 첫 감속으로 한정했을 때 진입 가능한 경우는 {opportunities}/{len(rows)}회였다.",""]
    lines += ["높은 하중을 받는 발을 통해 간접 효과도 생길 수 있다. 이 계산은 저하중인 발의 직접 제어 가능성과 "
              "시간만 확인했다. 최초 하중과 연속 지지 확인은 구분한다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(report(cli.parse_args().base.resolve()), end="")
