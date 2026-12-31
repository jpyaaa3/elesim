"""Frozen-state pure-vertical J^T effort, never a realized reaction estimate."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rise as rise
from .go2_gen2_deadline_transfer_pairs import require, source


def jacobian(q, axes):
    # Each coordinate enters through a rotated rigid link. For one rotation,
    # (f(x+h)-f(x-h))/(2 sin(h)) is exact up to floating point error.
    parts = []
    h = .001
    for offset in np.eye(3)*h:
        delta = rise.cohort.entry.feet(q+offset)-rise.cohort.entry.feet(q-offset)
        parts.append(np.einsum("til,tl->ti",delta,axes)/(2.*np.sin(h)))
    return np.stack(parts,axis=-1)


def effort(j, residual, loads):
    require(j.shape==residual.shape==(8,4,3) and loads.shape==(8,4)
            and np.isfinite(j).all() and np.isfinite(loads).all()
            and np.max(abs(residual))<=.040000000001, "wrong support window")
    # Positive upward virtual force at the toe reduces the requested push on
    # the floor. Kp=20 in CTS torque mode. No horizontal increment here.
    margin = np.maximum(.04-np.sign(j)*residual,0.)
    capacity = np.divide(20.*margin,abs(j),out=np.full_like(margin,np.inf),where=j!=0.)
    return np.minimum(np.min(capacity,axis=-1),np.maximum(loads-5.,0.)).sum(1)


def equivalent(forces,mass):
    require(forces.shape==(8,) and np.isfinite(forces).all() and np.all(forces>=0.)
            and mass>0 and np.isfinite(mass), "invalid force or mass")
    return .01*forces.sum()/mass, 1000*.01**2*(forces@(7.5-np.arange(8)))/mass


def report(base):
    rise.cohort.entry.check_model()
    lines = ["# 감속 첫 80ms의 수직력 보정 규모", "",
             "1206 원본의 감싸기 1kg 전진 선회 중간 정지다. 자세를 매 틱 원본에 고정하고 "
             "순수 수직 방향에만 기존 ±0.04rad 잔여 범위를 쓴다. 하중이 5N 이하인 발은 빼고 "
             "나머지는 5N을 남기는 만큼만 줄인다. 각 발에서 지면을 누르는 힘을 줄이는 방향으로 "
             "발끝의 수직 야코비안과 CTS 강성 20Nm/rad를 적용했다.", "",
             "각 10ms 동안 계산한 힘 차이가 그대로 외력 차이가 된다고 가정하고 운반물 포함 총질량으로 "
             "나눠 두 번 적분했다. 50Hz 유지와 변화율·토크 한도도 생략했다. 접촉 운동과 "
             "관절 운동이 변하는 실제 물리에서의 상한이나 실험 효과로 해석할 수 없다.", "",
             "|시드|키|질량 kg|실측 질량중심 상승 mm|가정한 힘 감소 평균 N|속도 차이 크기 m/s|높이 차이 크기 mm|",
             "|---|---|---|---|---|---|---|"]
    for seed in (226101,226102):
        seen=set()
        for row in rise.lead.original.baseline(base,seed)[1]["parent"].values():
            key=row["key"]
            if row["arm"]["mode"]!="H" or key not in ("WE","WQ"):
                continue
            with source(base/"v2-raw1206",row) as z:
                rise.cohort.entry.check_archive(z,row,"parent",seed)
                t = row["tracking"]["pauses"][0]["release"]
                require(key not in seen and rise.cohort.entry.leg_motion(z["robust_feedback"][t-1,:3])==key,
                        "different brake")
                seen.add(key)
                rise.cohort.entry.inspect(z,t)
                obs = rise.sample(z,t)
                f = z["rows"][t:t+8]
                q = f[:,20:32].reshape(8,3,4).transpose(0,2,1)
                j = jacobian(q,np.stack([rise.up(x) for x in f]))
                residual = z["robust_targets"][t:t+8,14:26].reshape(8,3,4).transpose(0,2,1)
                forces = effort(j,residual,f[:,10:14])
                mass = z["g2_mass"].astype(float).sum()
                dv,dz = equivalent(forces,mass)
                lines.append(f"|{seed}|{key}|{mass:.3f}|{obs[8]:+.2f}|{forces.mean():.2f}|"
                             f"{dv:.4f}|{dz:.2f}|")
        require(seen=={"WQ","WE"}, "missing stop")
    return "\n".join([*lines,""])


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
