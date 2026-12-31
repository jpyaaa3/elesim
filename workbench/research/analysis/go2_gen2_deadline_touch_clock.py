"""Separate elapsed time from toe motion for the two signed 1206 comparisons."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_report as report
from .go2_gen2_deadline_transfer_pairs import read,source,require


def matched(before, after, release, tick, landing, leg):
    require(release >= 0 and all(release < t <= release+24 for t in (tick,landing)),
            "wrong contact window")
    yaw = np.deg2rad(before[release,6])
    forward = np.array([np.cos(yaw),np.sin(yaw)])*1000.
    toe = slice(44+3*leg,46+3*leg)
    # Separate at the original clock, then advance the corrected foot only.
    instant = (after[tick,toe]-before[tick,toe])@forward
    time = (after[landing,toe]-after[tick,toe])@forward
    body = (after[landing,1:3]-before[tick,1:3])@forward
    return dict(instant=instant,time=time,body=body,total=instant+time)


def table(base,seeds):
    lines = ["# 착지 확인 시각과 같은 시각의 발 위치", "",
             "공개 1206의 기존 판정을 그대로 유지했다. 최초 하중은 보정 명령 뒤 처음 5N을 넘은 물리 표본, "
             "확인은 두 표본 연속 5N을 넘은 두 번째 시점이다. 시간은 보정 명령 기준이다. "
             "위치는 정지 직전 몸통 정면에 평행한 수평축으로 계산했다.", "",
             "|시드|장면|목표|최초 하중 ms|확인 ms|같은 시각 차이 mm|확인 시차 동안 이동 mm|합계 mm|몸통 이동 차이 mm|",
             "|---|---|---|---|---|---|---|---|---|"]
    field = base/"v2-raw1206"
    for seed in seeds:
        controls = report.baseline(base,seed)
        for sign in (1,2):
            records = report.checked(base,seed,sign,controls,False)
            name = f"v2-control1206{seed-226100}{sign}"
            scores = read(base/name/"scores.json")["records"]["parent"]
            for scene,item in sorted(records.items(),key=lambda x:(x[1]["arm"],x[1]["key"])):
                if not item["leg"]:
                    continue
                cached = item["landing"]
                k = item["writer"]["trigger"]
                leg = ("FL","FR").index(item["leg"])
                require(all(cached[t]["landed"] for t in ("original","pulse")), "incomplete landing")
                with source(field,controls[1]["parent"][scene]) as a, source(field,scores[scene]) as b:
                    original,changed = a["rows"],b["rows"]
                    old, new = (cached[t]["tick"] for t in ("original","pulse"))
                    first = next(i for i in range(k+1,new+1) if changed[i,10+leg] > 5.)
                    values = matched(original, changed, item["release"], old, new, leg)
                    np.testing.assert_allclose(values["total"],1000*cached["shift_m"][0],atol=1.e-8)
                    np.testing.assert_allclose(values["total"]-values["body"],
                                               1000*cached["relative_shift_m"][0],atol=1.e-8)
                lines.append(f"|{seed}|{item['arm']} {item['key']}|{'앞' if sign==1 else '뒤'}|"
                             f"{(first-k)*10}|{(new-k)*10}|{values['instant']:+.3f}|{values['time']:+.3f}|"
                             f"{values['total']:+.3f}|{values['body']:+.3f}|")
    lines += ["", "같은 시각 차이는 원본이 착지 확인된 틱에 두 발 위치를 비교한다. "
              "여기에 보정한 발이 그 틱에서 자신의 착지 확인 시점까지 이동한 양을 더하면 서로 다른 확인 시점에서의 차이가 된다. "
              "합계에서 같은 두 시점의 몸통 위치 차이를 빼면 몸통에 대한 상대 이동이다. "
              "발 위치 차이는 지속적으로 지지한 발의 미끄럼 거리와 구분한다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--seed",type=int,choices=(226101,226102),action="append")
    args = cli.parse_args()
    print(table(args.base.resolve(),args.seed or (226101,226102)),end="")
