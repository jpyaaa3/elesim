"""Can any admissible v10 brake gain match the first 1218 torque at this state?"""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from . import go2_gen2_deadline_tripod_cohort as cohort
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_transfer_pairs import contents, require, source
from ..support import go2_gen2_deadline_compress as compress


def best_gain(slope, low, high, target):
    """Minimise ||clip(g*slope,low,high)-target|| on the closed interval [-1,1]."""
    require(slope.ndim==1 and slope.size and
            all(x.shape==slope.shape and np.isfinite(x).all() for x in (slope,low,high,target))
            and (low<=high).all(), "invalid clipped gain problem")
    moving = slope!=0.
    knots = np.unique(np.clip(np.r_[-1.,1.,low[moving]/slope[moving],high[moving]/slope[moving]],-1.,1.))
    candidates = list(knots)
    for a,b in zip(knots[:-1],knots[1:]):
        midpoint = (a+b)*.5*slope
        free = (midpoint>low)&(midpoint<high)
        linear = slope[free]
        if linear@linear:
            optimum = linear@target[free]/(linear@linear)
            candidates.append(np.clip(optimum,a,b))
    g = np.array(candidates)
    errors = np.linalg.norm(np.clip(g[:,None]*slope,low,high)-target,axis=1)
    index = np.argmin(errors)
    return g[index],errors[index]


def first_request(z, start):
    """The previous observed tick and immediately preceding actor action suffice."""
    f,y = z["robust_feedback"],z["robust_targets"]
    for k in range(start+start%2,start+9,2):
        jac = compress.vertical_jacobian(f[k])
        desired = compress.request(f[k-1],f[k],1,jac)
        applied = compress.advance(np.zeros(12),y[k,14:26],desired,y[k-1,14:26])
        if applied.any():
            return k,applied
    return None


def project(z,t,weights):
    check = brake.window(z,t,weights)
    require(check["complete"],"short brake")
    match = first_request(z,t)
    if match is None:
        return None
    k,delta = match
    x,torque,demand,issued,minimum,maximum = motor(z)
    y = z["robust_targets"]
    previous,applied = y[k-1,14:26],y[k,14:26]
    i = int(z["rl_index"][k//2,brake.BRAKE])
    require(torque[k] and i>=0,"no native brake choice")
    native = np.tanh(z["rl_options"][i,2])
    # window() has independently checked this actor direction against the
    # delivered sample. Use the exact logged product, retaining float32 effects.
    require(abs(native)>1.e-8, "unidentified unit direction")
    basis = z["robust_policy_raw"][k]/native
    np.testing.assert_allclose(basis,brake._basis(z["robust_feedback"][k]),rtol=2.e-6,atol=1.e-8)
    # Work in Nm relative to the unbounded CTS demand. The motor limit
    # can collapse both ends of the available interval to the same value.
    origin = demand[k]-20.*applied
    lower,upper = minimum[k]-origin, maximum[k]-origin
    def effort(action):
        return np.clip(20.*action,lower,upper)
    low = effort(np.maximum(-.04,previous-.01))
    high = effort(np.minimum(.04,previous+.01))
    original = np.clip(20.*basis*native,low,high)
    np.testing.assert_allclose(original+origin,issued[k],atol=1.e-11,rtol=0.)
    goal = effort(applied+delta)
    distance = np.linalg.norm(goal-original)
    require(distance>1.e-9,"first request has no motor effect")
    gain,error = best_gain(20.*basis,low,high,goal)
    require(error<=distance+1.e-10,"minimum worse than native gain")
    return dict(tick=k,ms=(k-t)*10,native=native,gain=gain,distance=distance,
                error=error,fraction=error/distance,torque=goal+origin)


def weights(base,seed):
    path = base/f"v2-handoff1198/weights/dr{seed}-v10.npz"
    with np.load(BytesIO(contents(path,brake.V10[seed])),allow_pickle=False) as checkpoint:
        return checkpoint["actor"][brake.BRAKE]


def original_rows(base):
    for seed in (226101,226102):
        actor = weights(base,seed)
        for scene,row in cohort.entry.baseline(base,seed)[1]["parent"].items():
            with source(base/"v2-raw1206",row) as z:
                cohort.entry.check_archive(z,row,"parent",seed)
                t = (row["tracking"]["pauses"] or [row["stop"]])[0]["release"]
                if t>=len(z["robust_phase"]) or cohort.entry.leg_motion(
                        z["robust_feedback"][t-1,:3]) not in ("WQ","WE"):
                    continue
                require(not (z["robust_phase"][:t]=="decel").any(),"unexpected previous stop")
                result = project(z,t,actor)
                yield seed,scene,row["arm"]["mode"]+" "+row["key"],result


def report(base):
    lines = ["# 기존 v10의 제동 이득만 바꿨을 때 가능한 첫 모터 출력", "",
             "1206 원본의 전진 선회 첫 정지에서 1218 굽힘 요청을 처음 보낼 수 있는 순간을 찾았다. "
             "같은 상태·CTS 목표·직전 보정에서 기존 제동 채널의 이득 하나를 −1부터 +1까지 "
             "자유롭게 선택했다. 기존 변화율과 관절별 보정 한계, 속도별 토크 제한을 적용했다. "
             "이득에 대해 구간별 선형인 토크의 오차 제곱합을 각 구간 내부와 양 끝에서 최소화했다.", "",
             "변경량은 1218 요청을 적용한 토크와 원래 토크의 차이, 잔차는 기존 이득만으로 "
             "가장 가깝게 맞췄을 때의 차이다. 둘 다 12관절 토크의 유클리드 노름이다. "
             "이득을 시점마다 자유롭게 골라도 같은 첫 출력을 만들 수 있는지에만 답한다. "
             "다른 제어로 같은 보행 결과를 얻을 수 있는지, 어느 쪽이 더 안정적인지는 알 수 없다.", "",
             "|시드|시작|개입 ms|원래 이득|가장 가까운 이득|변경량 Nm|잔차 Nm|남은 비율|",
             "|---|---|---|---|---|---|---|---|"]
    records=list(original_rows(base))
    require(len(records)==6 and all(v[-1] for v in records),"unexpected first turn sample")
    for seed,_,label,x in sorted(records,key=lambda row:(row[0],row[2])):
        lines.append(f"|{seed}|{label}|{x['ms']}|{x['native']:+.5f}|{x['gain']:+.5f}|"
                     f"{x['distance']:.5f}|{x['error']:.5f}|{100*x['fraction']:.1f}%|")
    return "\n".join([*lines,""])


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
