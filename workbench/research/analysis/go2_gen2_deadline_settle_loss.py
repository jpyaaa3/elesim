"""Trace the one lost reference scene among 32 paired v10 public regressions."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_rehost_report import baseline, require, source, read
from .go2_gen2_deadline_clip_clock import motor


def measure(z, release):
    physical = motor(z)[0]
    phase = z["robust_phase"]
    target, feedback = z["robust_targets"], z["robust_feedback"]
    n = len(target)
    hold = int(np.flatnonzero((np.arange(n)>=release)&(phase=="hold"))[0])
    start = int(np.flatnonzero((np.arange(n)>=release)&(phase=="settle"))[0])
    require(start+1 < hold and (phase[start:hold]=="settle").all(), "not a single settling interval")
    loads = feedback[start:hold,15]
    require(np.array_equal(loads,physical[start:hold,13]), "different RR load clock")
    y = target[start:hold]
    require(np.all(y[:,1]==1) and np.array_equal(y[:,49],y[:,37]+y[:,25]), "unexpected leg order")
    peak = start+1+int(np.argmax(np.abs(np.diff(y[:,49]))))
    terminal = z["terminal_trace"]
    window = terminal[np.isin(terminal[:,0],[peak-1,peak])]
    require(window.shape == (2,39) and np.array_equal(window[:,0], [peak-1,peak])
            and np.array_equal(window[:,26]+window[:,38],target[peak-1:peak+1,37]),
            "incorrect terminal chronology")
    a,b = target[peak-1:peak+1]
    difference = np.array([window[1,38]-window[0,38], window[1,26]-window[0,26], b[25]-a[25]])
    np.testing.assert_allclose(difference.sum(),b[49]-a[49],rtol=0.,atol=1.e-12)
    return dict(steps=len(loads), hold=hold, crossings=np.count_nonzero(np.diff(loads<=5.)),
                low=np.count_nonzero(loads<=5.), peak=peak, change=b[49]-a[49], terms=difference,
                loads=physical[peak-1:peak+2,13], end=physical[hold:hold+2,13],
                release_pitch=physical[release,5], release_roll=physical[release,4])


def report(base):
    trials = {}
    lost = []
    for seed in (226101, 226102):
        _,records = baseline(base, seed)
        trials[seed] = records
        for scene, row in records["parent"].items():
            if records["off"][scene]["passed"] and not row["passed"]:
                lost.append((seed, scene))
    require(len(lost)==1, "different regression")
    seed, scene = lost[0]
    parent = trials[seed]["parent"][scene]
    require(seed == 226102 and parent["key"] == "SQ" and parent["arm"]["mode"] == "H"
            and parent["fault"] == "unloaded_stand", "different failed scene")
    inputs = read(base/"v2-raw1206/jobs-control120620b0/optimized/manifest.json")["inputs"]["research"]
    for path in (base/"v2-tail1208/frozen").glob("*.py"):
        require(sha256(path.read_bytes()).hexdigest() == inputs[path.name]["sha256"],path)
    lines = ["# 학습 보정 후 기존 성공을 잃은 한 장면", "",
        "두 시드의 16개 공개 장면씩을 비교했다. 보정 끔에서 성공하고 v10에서 실패한 유일한 쌍은 "
        "시드 226102에서 1kg을 감싼 후진 선회였다. 오른쪽 뒷발 하중은 정착 구간의 실측과 전달값이 같다. "
        "정착은 마지막 발을 옮긴 다음 settle에 진입해서 hold로 바뀌기 전까지다. hold 진입 자체가 Stand 합격을 뜻하지 않는다.", "",
        "|시드|보정|정지 요청 시 롤·피치 °|정착 ms|5N 이하 ms|5N 경계 통과|최대 한 틱 무릎 목표 변화 °|보호 종료|",
        "|---|---|---|---|---|---|---|---|"]
    for s,cases in trials.items():
        for mode in ("off", "parent"):
            row = cases[mode][scene]
            release = row["stop"]["release"]
            with source(base/"v2-raw1206",row) as z:
                m = measure(z,release)
            lines.append(f"|{s}|{'끔' if mode=='off' else 'v10'}|{m['release_roll']:+.2f}·"
                         f"{m['release_pitch']:+.2f}|{m['steps']*10}|{m['low']*10}|{m['crossings']}|"
                         f"{abs(np.degrees(m['change'])):.3f}|{row['fault'] or '없음'}|")
    terms = np.degrees(m["terms"])
    values = " → ".join(f"{x:.1f}" for x in m["loads"])
    lines += ["",f"시드 {seed} v10의 최대 변화는 {m['peak']-1}→{m['peak']}틱이었다. "
        f"최종 위치 명령 변화 {np.degrees(m['change']):+.4f}°를 분해하면 "
        f"말단 보정 전 목표 {terms[0]:+.4f}°, 말단 보정 {terms[1]:+.4f}°, 학습 보정 {terms[2]:+.4f}°다. "
        f"직전·해당·다음 표본의 오른쪽 뒷발 하중은 {values}N이었다. 관절이 10ms 동안 그만큼 실제로 움직였다는 뜻은 아니다.",
        "",f"정지 요청 후 {(m['hold']-release)*10}ms에 hold로 전환된 시점과 다음 틱의 하중은 "
        f"{m['end'][0]:.2f}→{m['end'][1]:.2f}N이었다. "
        "정지 요청 전부터 두 실행의 자세가 달라졌다. 이 기록은 그 순간의 직접 명령 기여만 분리한다. "
        "어느 시점의 학습 행동이 이 상태로 이어졌는지 또는 지면 보정만 바꾸면 회복되는지는 확인하지 않았다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
