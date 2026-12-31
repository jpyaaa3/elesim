"""Audit proposed 1227 command onset and first predicted output on exposed traces only."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from . import go2_gen2_deadline_calf_inputs as ct
from .go2_gen2_deadline_onset_pairs import check_onset,commands,commands100,stop_plan
from ..support import go2_gen2_deadline_onset as strategy


def log_for(z, row, case, scenes):
    data=z["trace"]
    phase=z["robust_phase"]
    command_clock=(z["write"][:,1]==0.)
    f=z["robust_feedback"]
    ages=np.full(len(data),-1)
    for start,reset,_ in stop_plan(row):
        if start>=len(data):
            continue
        end=len(data) if reset is None else min(len(data),reset)
        ages[start:end]=np.arange(end-start)
    model=strategy.Onset()
    for k,age in enumerate(ages):
        t=k-age if age>=0 else k
        u=data[t,:3]
        sample=NS(loads=f[None,k,12:16])
        # Confirm timing opportunities, not whether a real departure gate
        # has closed. Closed-loop evidence still has to verify application.
        brake=NS(departing=None)
        if u[0]>0. and age>=0 and t+24<len(data):
            brake.ramp_factor=lambda i:data[t+i,0]/u[0]
        model.apply(k,age,not k%2 and command_clock[k],brake,sample,u,data[k,:3])
    log=np.stack(model.rows)
    strategy.verify(case,dict(robust_feedback=f,trace=log[:,7:10],robust_phase=phase,cts_load_ramp=log),
                    ("onset-flat",scenes))
    return log


def evaluate(model,z,t,k,cmd):
    trace,f=z["trace"],z["robust_feedback"]
    warm=z["trim_warm"][-20:,6:10]
    right=bool(warm[:,2:].sum()>=.32*max(1.,warm.sum()) and f[t-1,2]<0.)
    _,torque,demand,issued,lo,hi=ct.motor(z)
    ct.require(k>=12 and not k%2 and torque[k],"missing CTS history")
    frames=np.zeros((1,5,45),dtype=np.float32)
    for j in range(k-8,k,2):
        frames=ct.forecast(model,frames,f[j],trace[j-1,27:39],trace[j,:3],right).frames
    def infer(command):
        return ct.forecast(model,frames,f[k],trace[k-1,27:39],command,right)
    original=infer(trace[k,:3])
    ct.require(np.max(abs(original.action[0]-trace[k,27:39]))<5.e-6,"unverified original")
    proposal=infer(cmd)
    applied=np.clip(demand[k]+20.*(proposal.cts[0]-original.cts[0]),lo[k],hi[k])
    return issued[k],applied


def report(base):
    model=ct.actor()
    out=["# 1227 진단 전 명령 시계와 첫 토크 계산","",
         "기존 1206의 v10 32회에서 관측과 원래 감속 기록을 고정했다. "
         "착지 대기가 끝난 것으로 가정한 계산이다. 실제 발동과 이후 동작은 별도 물리 실행으로 확인한다. "
         "최초 명령 변경 한 번에 대해서만 원본 CTS 행동을 재현하고 나머지 보정은 고정했다.","",
         "|시드|시작|직전|ms|전진 m/s|종아리|기존 Nm|예상 Nm|12관절 최대 변화 Nm|",
         "|---|---|---|---|---|---|---|---|---|"]
    count=0
    for seed in (226101,226102):
        records=ct.baseline(base,seed)[1]["parent"]
        for row in records.values():
            with ct.source(base/"v2-raw1206",row) as z:
                case=ct.check_archive(z,row,"parent",seed)
                log=log_for(z,row,case,set(records))
                count+=1
                for k in np.flatnonzero(log[:,0]==log[:,3]):
                    t=int(k-log[k,1])
                    check_onset(log,t,k,commands(log,t,k),commands100(log,t,k))
                    f=z["robust_feedback"]
                    side=int(np.argmax(f[k,14:16]))
                    old,new=evaluate(model,z,t,k,log[k,7:10])
                    out.append(f'|{seed}|{row["arm"]["mode"]} {row["key"]}|{ct.leg_motion(f[t-1,:3])}|'
                               f'{10*(k-t)}|{log[k,4]:.4f} → {log[k,7]:.4f}|{("RL","RR")[side]}|'
                               f'{old[10+side]:+.4f}|{new[10+side]:+.4f}|{max(abs(old-new)):.4f}|')
    ct.require(count==32,"missing baseline")
    return "\n".join(out+[""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
