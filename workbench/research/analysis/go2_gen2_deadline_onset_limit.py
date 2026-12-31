"""Largest first CTS command at the two original command sums and slew bounds."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .go2_gen2_deadline_clip_clock import require


def latest(ramp):
    """Compute an upper bound on input, not on the nonlinear actor's output.

    Both endpoints lie on a CTS sample. Variables are only the unfrozen
    100 Hz tail including the terminal zero. With a fixed turn ratio the
    speed constraints also enforce the same limits on the yaw input.
    """
    require(ramp.shape==(25,) and np.isfinite(ramp).all() and ramp[0]>0.
            and ramp[-1]==0. and np.all(np.diff(ramp)<=0.),"invalid speed ramp")
    k=int(np.flatnonzero(ramp[::2]<ramp[0])[0])*2
    require(k<24,"no free CTS sample")
    old=ramp[k:]
    eye=np.eye(len(old))
    bands=[]
    for stride in (1,2):
        rows=eye[::stride]
        # drop = previous - current = offset - D @ x
        d=np.diff(rows,axis=0,prepend=np.zeros_like(rows[:1]))
        offset=np.zeros(len(rows))
        offset[0]=ramp[k-stride]
        peak=np.max(-np.diff(ramp[k-stride::stride]))
        bands.extend(((d,offset),(-d,peak-offset)))
    a,b=(np.concatenate(group) for group in zip(*bands,strict=True))
    c=np.stack((eye.sum(0),eye[::2].sum(0),eye[-1]))
    areas=c@old
    cost=-eye[0]
    fit=linprog(cost,A_ub=a,b_ub=b,A_eq=c,b_eq=areas,bounds=(0.,None),method="highs")
    require(fit.success,"no solution despite original being feasible")
    v=fit.x
    # Check both the proposed plan and the dual upper bound for the first value.
    y,h=fit.ineqlin.marginals,fit.eqlin.marginals
    require(v.min()>=-1.e-8 and v[0]>=old[0]-1.e-8 and np.max(a@v-b)<=1.e-8
            and np.max(abs(c@v-areas))<=1.e-8 and np.max(y)<=1.e-8
            and np.max(a.T@y+c.T@h-cost)<=1.e-8
            and abs(b@y+areas@h+v[0])<=1.e-8,"unverified speed optimum")
    return k,np.r_[ramp[:k],v]


def report(base):
    from . import go2_gen2_deadline_onset_preflight as pre
    ct=pre.ct
    actor=ct.actor()
    lines=["# 1229 · 감속 명령 합을 유지할 때의 첫 명령 상한","",
           "1206 v10의 첫 전진 선회 정지에서 첫 CTS 속도 감소 직전까지 그대로 두었다. "
           "이후 100Hz와 50Hz에서 각각 원래의 명령 합, 기존 최대 낙폭 이내, 단조 감소, "
           "회전 비율과 240ms의 0 종단을 유지한다. 우선회처럼 1227이 적용되지 않는 사례도 계산했다.","",
           "표의 상한은 첫 전진 명령에만 적용된다. 그 명령에서 고정 관측과 같은 CTS로 "
           "한 번 재계산한 오른뒷발 종아리 토크는 토크의 상한이 아니다. "
           "처음 3회 명령은 20ms 간격이며 뒤로 미룬 감속이 한꺼번에 몰릴 수 있다. "
           "속도는 m/s, 토크는 Nm다. 제어기에 적용하지 않았다.","",
           "|시드|시작|첫 감소 ms|직전|원본|상한부터 세 명령|직전 토크|원래 토크|상한 입력의 토크|",
           "|---|---|---|---|---|---|---|---|---|"]
    n=0
    for seed,role,label,z,t in ct.examples(base):
        if role!="parent":
            continue
        trace=z["trace"]
        vel=trace[t:t+25,:3]
        require(t%2==0 and vel[0,2]!=0. and not vel[:,1].any() and
                (z["robust_phase"][t:t+24]=="decel").all(),"different onset")
        direction=vel[0]/vel[0,0]
        np.testing.assert_allclose(vel,vel[:,0,None]*direction,rtol=0.,atol=1.e-7)
        k,new=latest(vel[:,0])
        prior=trace[t+k-2,26]
        before,after=pre.evaluate(actor,z,t,t+k,new[k]*direction)
        three=" → ".join(f"{v:.4f}" for v in new[k:k+5:2])
        lines.append(f"|{seed}|{label}|{10*k}|{vel[k-2,0]:.4f}|{vel[k,0]:.4f}|{three}|"
                     f"{prior:+.3f}|{before[11]:+.3f}|{after[11]:+.3f}|")
        n+=1
    require(n==6,"missing exposed turns")
    return "\n".join([*lines,""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
