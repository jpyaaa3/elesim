"""Check whether a learned gain can directly change an unloaded front leg."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source
from ..support.go2_gen2_deadline_register_pulse import REFERENCES, V10


def measure(z, t, w):
    brake.window(z, t, w)
    obs = z["robust_feedback"]
    ticks = np.arange(t+t%2, t+24, 2)
    # Separate direct action authority from the already trained CTS target.
    basis = np.stack([brake._basis(obs[k]) for k in ticks]).reshape(-1,3,4)
    goals = z["robust_targets"][ticks, 26:38].reshape(-1,3,4)
    applied = z["robust_targets"][ticks, 14:26].reshape(-1,3,4)
    raw = z["robust_policy_raw"][ticks].reshape(-1,3,4)
    legs = []
    for i in (0, 1):
        low = obs[ticks, 12+i] <= 7.
        if not low.any():
            continue
        relevant = lambda a: a[low, :, i]
        legs.append(dict(leg=("FL","FR")[i], samples=int(low.sum()),
                         authority=float(abs(relevant(basis)).max()),
                         direct=float(abs(relevant(raw)).max()),
                         actual=float(abs(relevant(applied)).max()),
                         base_range=float(np.ptp(relevant(goals), axis=0).max())))
    return legs


def report(base):
    lines = ["# v10 제동 시 앞발에 학습 보정이 전달되는 범위", "",
             "1193에서 정지 직전 실제 명령이 전진 선회인 경우를 모두 확인했다. 키는 시작 명령이다. "
             "50Hz로 갱신되는 처음 240ms에서 전달 하중이 7N 이하인 앞발만 따로 봤다. "
             "7N은 기존 제동 보정의 하중 가중치가 0이 되는 경계다. 실제 접촉 소실을 뜻하지 않는다.", "",
             "저장한 v10 가중치와 관측값으로 정책의 이득 및 모든 보정 방향을 재계산하고 모터 기록과 비교했다. "
             "단위 이득은 이득을 1로 뒀을 때 가능한 직접 보정의 관절별 최대 절댓값이다. "
             "기본 목표의 범위는 저하중 구간 중 각 관절 최댓값과 최솟값 차이 중 가장 큰 값이다.", "",
             "|시드|장면|발|저하중 표본|단위 이득 rad|학습 요청 rad|제한 뒤 보정 rad|기본 목표 범위 rad|",
             "|---|---|---|---|---|---|---|---|"]
    for i, number in enumerate(("119310", "119320"), 1):
        seed = 226100+i
        file = base/f"v2-handoff1198/weights/dr{seed}-v10.npz"
        with np.load(BytesIO(contents(file, V10[seed])), allow_pickle=False) as weights:
            w = weights["actor"][brake.BRAKE]
        scores = read(base/("v2-control"+number)/"scores.json", REFERENCES[number]["scores"])
        for r in scores["records"]["parent"].values():
            with source(base/"v2-raw1193", r) as z:
                check_archive(z, r, "parent", seed)
                obs = z["robust_feedback"]
                for s in [*r["tracking"]["pauses"], r["stop"]]:
                    t = s["release"]
                    if t >= len(obs):
                        continue
                    x,y,yaw = obs[t-1, :3]
                    if x <= 0. or y or not yaw:
                        continue
                    for a in measure(z, t, w):
                        lines.append(f"|{seed}|{r['arm']['mode']} {r['key']}|{a['leg']}|{a['samples']}|"
                                     f"{a['authority']:.8g}|{a['direct']:.8g}|{a['actual']:.8g}|"
                                     f"{a['base_range']:.5f}|")
    return "\n".join(lines+["", "이득만 조절해도 다른 지지발을 통해 몸체와 착지점이 간접적으로 달라질 수 있다. "
        "표는 해당 순간 저하중인 다리의 직접 명령만 다룬다. 이 결과만으로 실패 원인이나 새로운 행동의 효과를 확정할 수 없다."])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(report(parser.parse_args().base))
