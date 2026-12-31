"""Offline signed test of one unloaded-foot target before the CTS torque writer."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ..support.go2_gen2_deadline_swing_pulse import toe_goal
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_transfer_pairs import read, require, source
from ..experiments.go2_robust_control import LIMIT, SLEW
from ..support.go2_gen2_deadline_register_pulse import REFERENCES


def probe(z, t):
    _, torque, demand, sent, lower, upper = motor(z)
    obs, targets = z["robust_feedback"], z["robust_targets"]
    examples = []
    for k in range(t+t%2, t+24, 2):
        require(torque[k] and z["robust_phase"][k] == "decel", "not in brake")
        loads = obs[k-1:k+1, 12:14]
        for foot in (0, 1):
            if not ((loads[:, foot] <= 5.).all() and (loads[:, 1-foot] > 7.).all()):
                continue
            # This is an independent one-update probe. Do not use the next
            # sample to choose the action. Leave all existing corrections in.
            q = targets[k, 38:50]
            prev, current = targets[k-1:k+1, 14:26]
            ids = np.arange(foot, 12, 4)
            budget = min(LIMIT-max(abs(current[ids])), SLEW-max(abs(current[ids]-prev[ids])))
            if budget <= 1.e-10:
                continue
            require(abs(current[ids]).max() == 0., "active foot correction")
            trials = []
            for sign in (-1,1):
                dq, x = toe_goal(q, obs[k, 3:6], foot, sign, budget)
                require(np.max(abs(current+dq)) <= LIMIT+1.e-10 and
                        np.max(abs(current+dq-prev)) <= SLEW+1.e-10, "unbounded proposal")
                writer = np.clip(demand[k]+20.*dq, lower[k], upper[k])
                diff = writer-sent[k]
                require(not np.delete(diff, ids).any(), "changed support leg")
                _, capacity = toe_goal(q, obs[k, 3:6], foot, sign, LIMIT)
                trials.append((1000*x, abs(diff).max(), 1000*capacity))
            examples.append((k-t, foot, *trials))
    return examples


def report(base):
    lines = ["# 제동 중 저하중 앞발의 전후 목표를 직접 바꿨을 때의 계산", "",
             "1193의 관측과 몸통 자세를 고정하고 저하중 앞발 한쪽의 목표만 수평 전후로 바꿨다. "
             "50Hz 제동 갱신 시점과 직전 10ms 표본에서 한쪽 앞발이 5N 이하, 다른 앞발이 7N 초과일 때만 계산했다. "
             "좌우에 같은 식을 쓴다. 상하 및 옆 방향은 유지한다. 매 계산은 원래 기록에서 출발한다.", "",
             "관절별 20ms당 0.01rad와 총 0.04rad 제한을 기존 보정과 함께 적용했다. "
             "한 번에 가능한 목표 이동과 제한 후 토크 명령의 최대 차이는 모든 적격 표본의 범위다. "
             "마지막 열은 변화율을 제외한 0.04rad만 고려한 기구학 참고치로 실제로 적용하지 않았다. "
             "어느 열도 실제 발 이동량이나 성공 확률을 나타내지 않는다.", "",
             "|시드|시작|발|부호|적격 ms|한 번의 목표 이동 mm|토크 차이 Nm|정적 참고 mm|",
             "|---|---|---|---|---|---|---|---|"]
    for i, number in enumerate(("119310","119320"), 1):
        scores = read(base/("v2-control"+number)/"scores.json", REFERENCES[number]["scores"])
        for row in scores["records"]["parent"].values():
            with source(base/"v2-raw1193", row) as z:
                check_archive(z, row, "parent", 226100+i)
                for stop in [*row["tracking"]["pauses"], row["stop"]]:
                    t = stop["release"]
                    if t >= len(z["write"]):
                        continue
                    x, y, yaw = z["robust_feedback"][t-1,:3]
                    if x <= 0. or y or not yaw:
                        continue
                    selected = probe(z,t)
                    for foot, name in enumerate(("FL","FR")):
                        items = [s for s in selected if s[1] == foot]
                        if not items:
                            continue
                        ticks = ", ".join(str(s[0]*10) for s in items)
                        for idx, label in ((2,"뒤"), (3,"앞")):
                            a = np.abs([s[idx] for s in items])
                            limits = "|".join(f"{min(v):.3f}~{max(v):.3f}" for v in a.T)
                            lines.append(f"|{226100+i}|{row['arm']['mode']} {row['key']}|{name}|{label}|{ticks}|{limits}|")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(report(parser.parse_args().base))
