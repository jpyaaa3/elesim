"""Measure one-step sensitivity of the frozen CTS support output to actual command changes."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_tripod_entry import baseline, check_archive, leg_motion, require, source
from .go2_gen2_deadline_transfer_pairs import contents


def attribute(previous, held, vx, wz, actual):
    """Average both input orders. Terms are incremental changes of clipped motor torque."""
    direct_x = ((vx-held)+(actual-wz))*.5
    direct_turn = ((wz-held)+(actual-vx))*.5
    rest = held-previous
    np.testing.assert_allclose(direct_x+direct_turn+rest,actual-previous,rtol=0.,atol=1.e-10)
    return direct_x,direct_turn,rest


def actor():
    from .go2_gen2_deadline_cts_history import CTS, diagonal, torch
    torch.set_num_threads(1)
    path=Path(diagonal.__file__).parent/"diagonal_cts.pt"
    contents(path,CTS)
    return torch.jit.load(str(path),map_location="cpu").eval()


def forecast(model, frames, state, previous, command, right):
    from .go2_gen2_deadline_cts_history import diagonal, Rotation
    sample=SimpleNamespace(omega=state[None,9:12],rot=Rotation.from_euler("xyz",state[None,3:6]).inv(),
                           q=state[None,16:28],dq=state[None,28:40])
    gait=SimpleNamespace(frames=frames.copy(),action=previous[None],diagonal_actor=model)
    diagonal.predict(gait,sample,command[None],right)
    return gait


def window(model,z,t):
    trace, obs=z["trace"],z["robust_feedback"]
    _,torque,demand,issued,lo,hi=motor(z)
    warm=z["trim_warm"][-20:,6:10]
    right=bool(warm[:,2:].sum()>=.32*max(1.,warm.sum()) and obs[t-1,2]<0.)
    require(t>=14 and t%2==0 and torque[t-12:t+13].all() and
            np.all(z["robust_phase"][t:t+13]=="decel"),"invalid public brake")
    frames=np.zeros((1,5,45),dtype=np.float32)
    for k in range(t-12,t+13,2):
        def prediction(command):
            return forecast(model,frames,obs[k],trace[k-1,27:39],command,right)
        actual=trace[k,:3]
        original=prediction(actual)
        if k>=t-2:
            err=np.max(np.abs(original.action[0]-trace[k,27:39]))
            require(err<5.e-6, ("unverified CTS",k,err,right))
        if k>=t:
            prior=trace[k-2,:3]
            require(prior[1]==actual[1]==0.,"unexpected lateral request")
            def motor_at(command):
                change=prediction(np.asarray(command)).cts[0]-original.cts[0]
                return np.clip(demand[k]+20.*change,lo[k],hi[k])
            held=motor_at(prior)
            vx=motor_at([actual[0],0.,prior[2]])
            wz=motor_at([prior[0],0.,actual[2]])
            terms=attribute(issued[k-2],held,vx,wz,issued[k])
            yield k-t,np.r_[prior[0],actual[0],prior[2],actual[2],issued[k-2,11],issued[k,11],
                             held[11],[v[11] for v in terms],err]
        frames=original.frames


def examples(base):
    for seed in (226101,226102):
        records=baseline(base,seed)[1]
        for role in ("parent","off"):
            for _,row in sorted(records[role].items()):
                t=(row["tracking"]["pauses"] or [row["stop"]])[0]["release"]
                with source(base/"v2-raw1206",row) as z:
                    case=check_archive(z,row,role,seed)
                    obs=z["robust_feedback"]
                    if t>=len(obs) or leg_motion(obs[t-1,:3]) not in ("WE","WQ"):
                        continue
                    require(case["reflect_current"] and not case.get("observation_lead")
                            and not z["servo_gain"].size,"unexpected model")
                    yield seed,role,row["arm"]["mode"]+" "+row["key"],z,t


def drive(z,t):
    """Separate the recorded PD terms, without substituting a command or a state."""
    x,torque,demand,issued,_,_=motor(z)
    y=z["robust_targets"]
    require(t>=0 and t+6<len(torque) and torque[t:t+7].all()
            and (z["robust_phase"][t:t+7]=="decel").all(), "incomplete torque onset")
    terms=np.column_stack([20.*y[:,37],20.*y[:,25],-20.*x[:-1,31],-.5*x[:-1,43],
                           issued[:,11]-demand[:,11]])
    for begin,end in ((0,6),(2,4)):
        k,j=t+begin,t+end
        delta=terms[j]-terms[k]
        np.testing.assert_allclose(delta.sum(),issued[j,11]-issued[k,11],rtol=0.,atol=1.e-10)
        unchanged=np.all(z["trace"][k:j+1,:3]==z["trace"][k,:3])
        yield begin,end,unchanged,issued[k,11],issued[j,11],delta


def drive_report(base):
    lines=["# 1226 보충 · 오른뒷발 종아리 모터 지령이 줄어든 경로","",
           "같은 1206의 정지 요청 직후 0~60ms와 그 안의 20~40ms 두 구간이다. "
           "세 속도 입력이 모든 10ms 표본에서 같았는지를 표시한다. "
           "기존 CTS의 목표 관절각, 추가 학습 보정, 실측 각도와 각속도, 모터 한계의 "
           "각 항이 시작과 끝에서 얼마나 달라졌는지 Nm로 표시했다. "
           "다섯 항의 합은 지령의 변화량이다. 제어기에 전달된 관측 경로가 달라지는 효과까지 "
           "학습 보정 항으로 세지 않는다. 현재 명령 하나를 바꿔 계산한 표와 더할 수 없다.","",
           "|시드|설정|시작|구간 ms|속도 명령 불변|모터 지령|CTS 목표|학습 보정|실측 각도|실측 각속도|한계|",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    count=0
    for seed,role,label,z,t in examples(base):
        for start,end,same,x,y,terms in drive(z,t):
            lines.append(f"|{seed}|{role}|{label}|{start*10}~{end*10}|{'예' if same else '아니오'}|"
                         f"{x:+.3f} → {y:+.3f}|"+"|".join(f"{v:+.3f}" for v in terms)+"|")
            count+=1
    require(count==24,"incomplete PD audit")
    return "\n".join([*lines,""])


def report(base):
    model=actor()
    lines=["# 1226 · 속도 명령이 한 번 바뀔 때 오른뒷발 종아리 토크 변화","",
           "1206 첫 전진 선회 정지 12회다. 1224에 사용한 여섯 장면·시드 조합에서 학습 보정을 켠 경우와 끈 경우를 비교한다. "
           "모두 관찰한 지지 뒷발이 오른발이었다. 현재 CTS 입력의 전진속도와 회전속도를 직전 20ms의 값으로 각각 또는 모두 되돌렸다. "
           "관측값, 이전 행동, 과거 네 프레임과 나머지 보정을 고정하고 실제 모터 한계를 적용했다. 다음 틱의 운동은 계산하지 않았다.", "",
           "전진과 회전 기여는 두 순서로 명령을 바꿔 계산한 변화의 평균이다. "
           "나머지는 이전 출력과 현재 두 명령을 모두 유지한 출력 사이의 차이다. 관절 상태, 이전 행동, 과거 명령 등을 포함한다. "
           "각 행의 세 기여를 합하면 직전 20ms 대비 모터 토크 변화가 된다. 속도 단위는 m/s와 rad/s, 토크는 Nm다.", "",
           "|시드|설정|시작|ms|전진|회전|실측|둘 다 유지|전진 기여|회전 기여|나머지|",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    errors=[]
    for seed,role,label,z,t in examples(base):
        for tick,v in window(model,z,t):
            errors.append(v[-1])
            lines.append(f"|{seed}|{role}|{label}|{10*tick}|"+
                         "|".join(f"{v[i]:+.3f} → {v[i+1]:+.3f}" for i in (0,2,4))+"|"+
                         "|".join(f"{u:+.3f}" for u in v[6:10])+"|")
    require(len(errors)==84,"incomplete 1206 public cohort")
    return "\n".join([*lines,"",f"공개 {len(errors)}개 명령의 원래 CTS 행동 최대 재현 오차는 {max(errors):.3g}다.",""])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--drive",action="store_true")
    args=parser.parse_args()
    print((drive_report if args.drive else report)(args.base.resolve()),end="")
