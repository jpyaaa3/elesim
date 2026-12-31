"""1230. Exposed v10 stops only. FK closure, rear toe reach and first command direction."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_tripod_entry as entry
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_hind_height import split_height
from ..support.go2_gen2_deadline_hind_receive import HindReceive, SIGNS


def measure(z, t):
    x,torque,demand,issued,lower,upper=motor(z)
    y,obs,phase=z["robust_targets"],z["robust_feedback"],z["robust_phase"]
    controls=[]
    for study in SIGNS:
        probe=HindReceive(study)
        for k,r in enumerate(y):
            probe.apply(k,phase[k],bool(r[1]),obs[k],r[26:38],r[14:26])
        controls.append(probe)
    traces=[np.stack(p.log) for p in controls]
    writes=[np.flatnonzero(tr.any(1)) for tr in traces]
    if not writes[0].size:
        entry.require(not writes[1].size,"one-sided intervention")
        return None
    k=int(writes[0][0])
    leg=controls[0].leg
    entry.require(leg in (2,3) and leg==controls[1].leg and k==writes[1][0]
                  and t<=k<=t+8 and k%2==0 and t+24<len(x)
                  and torque[t:t+24].all() and (phase[t:t+24]=="decel").all(),"invalid brake")
    np.testing.assert_array_equal(obs[t-1:t+24,12:16],x[t-1:t+24,10:14])
    f=x[t:t+25]
    roll,pitch=np.deg2rad(f[:,4:6]).T
    up=np.stack((-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)),axis=1)
    q=f[:,20:32].reshape(-1,3,4).transpose(0,2,1)
    toes=entry.feet(q)
    np.testing.assert_allclose(f[:,3,None]+np.einsum("ij,ikj->ik",up,toes),
                               f[:,46:56:3],atol=1.e-6,rtol=0.)
    parts=split_height(f[:,3],up,toes)
    # Verify the effect of the first saturated PD write with independent FK differences.
    gains=[]
    for offsets in traces:
        applied=np.clip(demand[k]+20.*offsets[k],lower[k],upper[k])-issued[k]
        change=applied.reshape(3,4).T/20.
        heights=entry.feet(q[k-t]+change)-toes[k-t]
        gains.append(1000.*(heights[leg]@up[k-t]))
    entry.require(gains[0]<0.<gains[1],"unobservable or reversed first write")
    points=[]
    for age in (10,20,40,80,110,160,240):
        i=age//10
        row=y[t+i-1]
        pose=row[38:50].reshape(3,4).T
        raw=row[26:38].reshape(3,4).T
        goal=entry.clearance(f[i,3],up[i],pose)[leg]
        lo,_=entry.lowest(f[i,3],up[i],raw)
        actual=f[i,46+3*leg]-entry.RADIUS
        components=[parts[key][:i,leg].sum() for key in ("base","attitude","joint")]
        points.append([age,f[i,10+leg],*(1000.*np.array([actual,goal,lo[leg],*components]))])
    return (10*(k-t),leg,f[k-t,10+leg],gains,points)


def report(base):
    entry.check_model()
    header=["# 1230 · 감속 때 하중이 빠지는 뒷발의 높이","",
            "기존 1206 v10 두 시드의 공개 32회에서 첫 정지에만 적용한 계산이다. "
            "각 장면의 실제 CTS와 원래 학습 출력, 관절과 하중을 고정하고 1231 양방향 보정의 첫 변경을 계산했다. "
            "모터 한계 적용 뒤 토크 차이를 강성으로 나눠 현재 관절각에 더한 등가 높이 변화다. "
            "실제 발이 이만큼 이동한 것으로 해석하지 않는다.","",
            "|시드|시작|직전|수신 발|첫 개입 ms|당시 하중 N|내림 환산 mm|반대 환산 mm|",
            "|---|---|---|---|---|---|---|---|"]
    body=["","## 원본의 하중과 높이","",
          "정지 요청 후 시각이다. 밑면은 실측 발 중심에서 충돌구 반지름 22mm를 뺐다. "
          "목표는 직전 10ms의 PD 목표를 이번 몸통 자세에 그대로 대입한 값이다. "
          "하한은 기존 CTS 목표에 ±0.04rad를 각 축에 허용하되 변화율과 동역학은 무시한 정적 하한이다. "
          "마지막 세 열은 매 10ms마다 몸통 높이, 방향, 관절 순으로 움직였을 때의 누적 변화다. "
          "정지 시작 높이를 더하면 실측 밑면 높이가 된다. 높이는 모두 mm다.","",
          "|시드|시작|ms|하중 N|밑면|목표|하한|몸통 상승|기울기|다리 운동|",
          "|---|---|---|---|---|---|---|---|---|---|"]
    n=0
    for seed in (226101,226102):
        records=entry.baseline(base,seed)[1]["parent"]
        for _,r in sorted(records.items()):
            with entry.source(base/"v2-raw1206",r) as z:
                entry.check_archive(z,r,"parent",seed)
                n+=1
                t=(r["tracking"]["pauses"] or [r["stop"]])[0]["release"]
                values=measure(z,t)
                if values is None:
                    continue
                ms,leg,force,gains,rows=values
                direction=entry.leg_motion(z["robust_feedback"][t-1,:3])
                key=f"|{seed}|{r['arm']['mode']} {r['key']}|"
                header.append(f"{key}{direction}|{('RL','RR')[leg-2]}|{ms}|{force:.2f}|"
                              f"{gains[0]:+.3f}|{gains[1]:+.3f}|")
                for age,*data in rows:
                    body.append(f"{key}{age}|"+"|".join(f"{a:.2f}" for a in data)+"|")
    entry.require(n==32,"incomplete 1206 controls")
    return "\n".join(header+body+[""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
