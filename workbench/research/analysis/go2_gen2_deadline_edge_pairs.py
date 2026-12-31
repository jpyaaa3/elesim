"""Compare all identical final stops with split outcomes in the public 1214 table."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_edge_cohort as cohort
from .go2_gen2_deadline_transfer_pairs import read, source, require
from .go2_gen2_deadline_touch_moment import arrivals
from .go2_gen2_deadline_rear import FEET

PIN = "908aca33340c95aceef45da39a3e23c7753cbe96e17b8c0582518e24f6747bd2"


def split(base):
    path = base/"v2-edge1214world/edge.json"
    inventory = read(path,PIN)["records"]
    cohort.table(base,path)
    grouped = defaultdict(dict)
    for name,pin in read(base/"v2-causes1173/pins.json",cohort.PINS).items():
        panel = read(base/name,pin)
        seed = panel["seed"]
        for scene,row in panel["records"]["parent"].items():
            item = inventory[row["evidence"]["hash"]]
            require(row["scene"] == scene and item["final"] == row["stop"]["release"]
                    and seed not in grouped[scene], "different public pairing")
            grouped[scene][seed] = (item,row)
    require(len(grouped) == 96 and all(set(pair)=={226101,226102} for pair in grouped.values()),
            "incomplete public archive")
    for scene,pair in sorted(grouped.items()):
        if len({row["passed"] for _,row in pair.values()}) < 2:
            continue
        if any(item["release"] is None or item["release"] != item["final"] for item,_ in pair.values()):
            continue
        require(len({(r["release"],r["clock"]["last_request"],r["clock"]["payload"])
                     for r,_ in pair.values()}) == 1, "command or mass changed")
        yield scene,pair


def metrics(z, item, row):
    rec = cohort.timeline.clock(row,z)
    require(rec == item["clock"] and rec["terrain"] is None, "unexpected scene or phase")
    k = item["release"]
    x = z["rows"]
    c = cohort.center(z,x)
    check = cohort.distances(x,c,k+24,False)
    require(check and item["edge"], "no front support")
    np.testing.assert_allclose([check["static"],check["projection"]["30"]],
        [item["edge"]["static"],item["edge"]["projection"]["30"]],atol=1.e-6,rtol=0.)
    yaw = np.deg2rad(x[k,6])
    axis = [np.cos(yaw), np.sin(yaw)]
    feet = x[:,44:56].reshape(-1,4,3)
    loads = x[:,10:14]
    bearing = [FEET[i] for i in np.flatnonzero(loads[k] > 5.)]
    events = []
    for j,i in arrivals(loads,k):
        if i >= 2:
            continue
        ahead = 1000.*(feet[j,i,:2]-c[j,:2])@axis
        events.append(f"{FEET[i]} {(j-k)*10}ms {ahead:.0f}mm")
    return dict(bearing="+".join(bearing) or "없음", speed=float(x[k,14:16]@axis),
                pitch=float(x[k,5]), events=", ".join(events) or "없음",
                edge=check["projection"]["30"], command=x[:k+1,56:59])


def table(base):
    lines = ["# 같은 장면에서 학습 시드에 따라 전진 선회 정지 결과가 갈린 경우", "",
             "1214의 최종 정지 중 한쪽은 전체 성공, 반대쪽은 정지 기울기가 첫 위반인 모든 쌍이다. "
             "각 쌍의 입력 명령 이력과 정지 요청 틱은 같다. 출발부터 정책이 달라 정지 요청 때의 "
             "실제 자세와 지지 상태는 이미 다르다. 모두 1kg 감싸기다.", "",
             "|장면 지문 앞자리|명령|시드|결과|요청 때 지지발|몸통 전진 m/s|피치 °|앞발 재접촉과 질량중심 앞 거리|240ms 여유 mm|",
             "|---|---|---|---|---|---|---|---|---|"]
    for scene,pair in split(base):
        commands = []
        for seed,(item,row) in sorted(pair.items(),key=lambda p:not p[1][1]["passed"]):
            with source(base/"v2-match1215",row) as z:
                r = metrics(z,item,row)
            commands.append(r["command"])
            c = item["clock"]
            require(c["payload"]==1., "changed payload")
            outcome = "통과" if row["passed"] else {"roll":"롤", "pitch":"피치"}[c["tilt_axis"]]
            lines.append(f"|{scene[:12]}|{c['last_request']}|{seed}|{outcome}|{r['bearing']}|"
                         f"{r['speed']:.3f}|{r['pitch']:.2f}|{r['events']}|{r['edge']:+.1f}|")
        require(np.array_equal(*commands),"different input command sequence")
    lines += ["", "지지는 5N 초과, 재접촉은 해당 발이 두 번 연속 5N 이하인 뒤 처음 5N을 넘은 표본이다. "
              "재접촉 거리는 요청 당시 정면에 투영했다. 240ms 여유는 두 앞발을 잇는 선의 수직 방향 거리이며 "
              "질량중심의 직전 30ms 속도를 반영했다. 서로 다른 두 거리다. "
              "관측 시점에 일어난 변화만 보여 주며 제동만 바꾼 효과는 아니다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(table(cli.parse_args().base.resolve()),end="")
