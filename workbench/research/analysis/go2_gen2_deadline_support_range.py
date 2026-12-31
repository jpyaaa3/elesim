"""Diagnostic only. Hold the measured feet fixed and redistribute vertical loads."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_pitch_clock as clock
from .go2_gen2_deadline_transfer_pairs import require, source


def span(x, loads):
    """Return weighted mean contact position and potential pitch relief, in SI."""
    require(x.shape==loads.shape==(10,4) and np.isfinite(x).all()
            and np.isfinite(loads).all() and np.min(loads)>=0., "invalid foot samples")
    weights=np.convolve(np.ones(8),np.ones(3))*.01/3.
    impulses=weights[:,None]*loads
    total=impulses.sum()
    require(total>0., "no vertical load")
    result=[(impulses*x).sum()/total]
    for threshold in (0.,5.):
        eligible=loads>threshold
        # Below the threshold, leave the measured load exactly where it was.
        front=np.where(eligible,x,-np.inf).max(1,keepdims=True)
        result.append((impulses*np.where(eligible,front-x,0.)).sum())
    return np.array(result)


def free_pitch(positions,loads):
    """Maximum increase of sum(x*Fz) at unchanged total Fz and sum(y*Fz)."""
    require(positions.shape==(4,2) and loads.shape==(4,) and np.isfinite(positions).all()
            and np.isfinite(loads).all() and (loads>=0.).all(), "invalid foot geometry")
    mask=loads>5.
    if mask.sum()<2:
        return 0.
    x,y=positions[mask].T
    load=loads[mask]
    total=load.sum()
    target=load@y/total
    # A vertex with two equality constraints needs at most two nonzero loads.
    best=load@x
    for i,j in combinations(range(len(load)),2):
        if abs(y[i]-target)<1.e-12:
            best=max(best,x[i]*total)
        if abs(y[j]-target)<1.e-12:
            best=max(best,x[j]*total)
        if y[i]!=y[j]:
            weight=(target-y[j])/(y[i]-y[j])
            if 0.<=weight<=1.:
                best=max(best,total*(weight*x[i]+(1-weight)*x[j]))
    return best-load@x


def pitch_samples(z,t,ix):
    rows=z["rows"]
    yaw=np.deg2rad(rows[t,6])
    axes=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    cm=clock.edge.center(z,rows)
    feet=rows[ix,44:56].reshape(-1,4,3)
    rel=(feet[:,:,:2]-cm[ix,None,:2])@axes
    force=rows[ix,10:14]
    np.testing.assert_array_equal(force,z["gen2_reaction"][ix-1,:,2])
    return np.array([free_pitch(p,f) for p,f in zip(rel,force,strict=True)])


def roll_fixed(z,t):
    relief=pitch_samples(z,t,np.arange(t-2,t+24))
    weights=np.convolve(np.ones(8),np.ones(3))*.01/3.
    return np.array([weights@relief[k:k+10] for k in (0,8,16)])


def sample(z,t):
    series,leverage=clock.profile(z,t)
    rows=z["rows"]
    indices=np.arange(t+14,t+24)
    force=rows[indices,10:14]
    np.testing.assert_array_equal(force,z["gen2_reaction"][indices-1,:,2])
    feet=rows[indices,44:56].reshape(10,4,3)
    cm=clock.edge.center(z,rows)[indices]
    yaw=np.deg2rad(rows[t,6])
    axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    mean,free,loaded=span((feet-cm[:,None,:])@axis,force)
    return np.r_[leverage[2,3],mean*1000,series[6,3],free,loaded,roll_fixed(z,t)]


def report(base):
    cases=list(clock.edge.cohort.collect(base,sample))
    require(len(cases)==26 and len({r["scene"] for r in cases})==15,"different exposed cohort")
    lines=["# 감속 후반에 발 위치를 그대로 두고 하중만 옮기는 경우", "",
           "1217의 평지 감싸기 15장면 26회를 다시 읽었다. 1221의 160~240ms 행과 같은 시각에 해당하는 "
           "140~230ms의 100Hz 표본을 1·2·3·3·3·3·3·3·2·1로 가중했다. "
           "각 시점의 발 중심을 지면으로 투영하고 정지 요청 당시 정면축에서 질량중심에 대한 위치를 계산했다.", "",
           "시점별로 접촉 중인 발 중 가장 앞에 있는 한 발에 나머지 접촉발의 수직 하중을 전부 옮긴다고 가정했다. "
           "문턱 이하의 발은 하중을 보내지도 받지도 않는다. 0N·5N 문턱을 각각 넘는 발만 썼다. "
           "표의 여유는 이 가정에서 줄일 수 있는 앞쏠림 방향의 각운동량이다. 하중 합과 수평력, 발 위치, "
           "그때까지의 운동은 고정한다. 롤과 마찰 한계, 관절 출력 한계를 무시했다.", "",
           "위치는 mm, 피치 각운동량과 여유는 kg·m²/s다. 각 열의 중앙값과 240ms 피치 각운동량이 "
           "해당 여유를 초과한 개별 횟수를 구분한다. 앞쏠림을 0까지 줄여야 통과한다는 뜻은 아니다.", "",
           "|대상|수|역산 위치|반력 표본 위치|피치|여유 0N|여유 5N|초과 0N|초과 5N|",
           "|---|---|---|---|---|---|---|---|---|"]
    later=[]
    def emit(key,values):
        a=np.stack(values)
        lines.append(f"|{key}|{len(a)}|"+"|".join(f"{v:+.3f}" for v in np.median(a[:,:5],axis=0))+
                     f"|{sum(a[:,2]>a[:,3])}|{sum(a[:,2]>a[:,4])}|")
        require((a[:,7]<=a[:,4]+1.e-10).all(), "roll constraint increased available moment")
        later.append(f"|{key}|{len(a)}|"+"|".join(f"{v:.5f}" for v in np.median(a[:,5:],axis=0))+"|")
    for ok in (True,False):
        emit("통과" if ok else "미달",[r["extra"] for r in cases if r["ok"]==ok])
    windows=[]
    for seed in (226101,226102):
        records=clock.edge.cohort.entry.baseline(base,seed)[1]["parent"]
        for _,row in sorted(records.items()):
            with source(base/"v2-raw1206",row) as z:
                clock.edge.cohort.entry.check_archive(z,row,"parent",seed)
                t=(row["tracking"]["pauses"] or [row["stop"]])[0]["release"]
                if t<len(z["robust_phase"]) and row["arm"]["mode"]=="H" and (
                        clock.edge.cohort.entry.leg_motion(z["robust_feedback"][t-1,:3]) in ("WQ","WE")):
                    available=pitch_samples(z,t,np.arange(t+1,t+25))
                    ticks=", ".join(str(10*(k+1)) for k in np.flatnonzero(available>1.e-8))
                    windows.append(f'|{seed} H {row["key"]}|{ticks or "–"}|{.01*available.sum():.4f}|')
                    emit(f'{seed} H {row["key"]}',[sample(z,t)])
    require(len(windows)==4,"different 1kg reference")
    error=np.array([abs(r["extra"][0]-r["extra"][1]) for r in cases])
    return "\n".join([*lines,"",f"1206의 1kg 감싸기 원본은 위 26회와 따로 표시했다. 26회에서 두 위치 차이의 절댓값은 "
                      f"중앙값 {np.median(error):.2f}mm, 최대 {error.max():.2f}mm다. 하위 물리 스텝의 접촉력 적분치가 아닌 "
                      "표본이고, 팔 자세 복원과 속도 정리도 운동량 계산에 영향을 줄 수 있다. "
                      "따라서 이 수치는 고정한 표본에서의 여유이며 실제 제동이 불가능하다는 증거는 아니다.","",
                      "## 좌우로 기울이는 수직력 모멘트를 매 순간 보존한 경우","",
                      "5N 초과 발의 수직력 합과 그 힘이 정지 당시 정면축에 주는 모멘트를 유지했다. "
                      "시점마다 가능한 한두 발 조합을 모두 비교해 앞쏠림을 가장 많이 줄이는 경우를 구했다. "
                      "단위는 kg·m²/s다. 표의 시각은 1221과 같은 후행 평균의 끝이다. "
                      "0~80ms에는 정지 요청 전 표본도 있어 제어 가능한 구간으로 간주하면 안 된다. "
                      "이 값은 좌우 각도를 유지한다는 보장이 아니며 접촉 순서나 발 위치를 바꾸면 다시 계산해야 한다.","",
                      "|대상|수|0~80ms|80~160ms|160~240ms|","|---|---|---|---|---|",*later,"",
                      "## 정지 요청 이후의 표본만 다시 센 경우","",
                      "요청 이전과 요청 시점의 하중은 뺐다. 요청 뒤 10~240ms에서 위 계산의 여유가 있는 "
                      "표본 시각과 10ms 직사각형 적분을 보인다. 시점은 힘을 기록한 때다. 50Hz 제어가 "
                      "그 순간에 해당 힘을 만들어 낼 수 있다고 가정하지 않는다.","",
                      "|대상|여유가 있는 하중 표본 ms|합계 kg·m²/s|","|---|---|---|",*windows,""])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    print(report(parser.parse_args().base.resolve()),end="")
