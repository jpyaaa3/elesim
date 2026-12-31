"""1224. Reconstruct the signed support opportunities on unmodified public traces."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_tripod_entry as entry
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_retention_pairs import check_start
from ..support.go2_gen2_deadline_hind_retention import HindRetention, SIGNS


def replay(z, t):
    x,torque,_,issued,lower,upper=motor(z)
    y,obs,phase=z["robust_targets"],z["robust_feedback"],z["robust_phase"]
    traces=[]
    for study in SIGNS:
        probe=HindRetention(study)
        for k,r in enumerate(y):
            probe.apply(k,phase[k],bool(r[1]),obs[k],r[26:38],r[14:26])
        traces.append(np.stack(probe.log))
    ticks=[np.flatnonzero(a.any(1)) for a in traces]
    if not ticks[0].size:
        entry.require(not ticks[1].size,"one-sided onset")
        return
    k=int(ticks[0][0])
    leg=int(np.flatnonzero(traces[0][k])[0])-8
    entry.require(leg in (2,3) and k==ticks[1][0] and t+24<len(x) and torque[t:t+24].all(),
                  "invalid onset, leg, or episode")
    np.testing.assert_array_equal(obs[t-1:t+24,12:16],x[t-1:t+24,10:14])
    check_start(phase,obs,y[:,26:38],t,k,leg)
    j=8+leg
    raw=20*(y[k,38+j]-x[k,20+j])-.5*x[k,32+j]
    gains=[np.clip(raw+20*a[k,j],lower[k,j],upper[k,j])-issued[k,j] for a in traces]
    entry.require(gains[0]>0.>gains[1],"saturated motor or opposite projection")
    # Both after-trigger clocks are retrospective and do not enter the policy.
    age=np.arange(k+1,t+25)
    loss=age[x[age,10+leg]<=5.]
    opposite=5-leg
    loads=x[:,[10+opposite,10+(3-opposite)]]
    receive=age[(loads[age]>5.).all(1)&(loads[age-1]>5.).all(1)]
    def mark(indices):
        return "–" if not len(indices) else str(10*(indices[0]-t))
    q_before,q_after=y[[k-1,k],26+j]
    effort=issued[[k-1,k],j]
    detail=(f"|{10*(k-t)}|{('RL','RR')[leg-2]}|{q_before:.3f} → {q_after:.3f}|"
            f"{effort[0]:+.3f} → {effort[1]:+.3f}|{gains[0]:+.3f} / {gains[1]:+.3f}|"
            f"{x[k,10+leg]:.1f}|{mark(loss)}|{mark(receive)}|")
    return detail


def report(base):
    out=["# 1224 · 보정 전 뒷다리 모터와 접촉 순서","",
         "1206 원본 16장면에 두 시드와 보정 켬·끔을 적용한 64개 기록이다. 실제 쓰인 토크와 제어 모드를 "
         "대조했다. 두 방향의 개입은 기존 관측에서 계산한 첫 출력 차이만 표시한다. 아직 1225의 물리 결과가 아니다.",
         "개입 조건을 만족한 기록만 표시한다. 직전 10ms와 개입 틱의 해당 종아리 기본 관절 목표와 "
         "최종 토크를 비교한다. 시간은 첫 정지 요청 이후 ms다. 이탈은 개입 후 해당 발이 처음 5N 이하가 된 시각, "
         "수신은 그 반대 대각선 두 발이 각각 5N을 넘은 두 연속 표본 중 두 번째다. 240ms까지 없으면 –로 썼다.","",
         "|시드|설정|시작|직전|개입|발|CTS rad|원래 Nm|예상 차이 ± Nm|하중 N|이탈|수신|",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n=0
    for seed in (226101,226102):
        panel=entry.baseline(base,seed)[1]
        for role in ("parent","off"):
            for _,r in sorted(panel[role].items()):
                with entry.source(base/"v2-raw1206",r) as z:
                    entry.check_archive(z,r,role,seed)
                    n+=1
                    start=(r["tracking"]["pauses"] or [r["stop"]])[0]["release"]
                    details=replay(z,start)
                    if details is not None:
                        direction=entry.leg_motion(z["robust_feedback"][start-1,:3])
                        out.append(f'|{seed}|{role}|{r["arm"]["mode"]} {r["key"]}|{direction}'+details)
    entry.require(n==64,"incomplete 1206 controls")
    return "\n".join(out+[""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
