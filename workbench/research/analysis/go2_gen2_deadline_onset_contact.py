"""Compare outgoing and incoming contact after the matched 1227 command change."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_onset_report as audit
from . import go2_gen2_deadline_tripod_entry as entry
from .go2_gen2_deadline_retention_report import handoff
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


def contact(x,t,k,leg):
    end=t+24
    require(x.shape[1:]==(59,) and 0<=t<=k<end<len(x) and leg in (2,3),"incomplete contact clock")
    sl=slice(k+1,end+1)
    load=x[:,10:14]
    loss,pair=handoff(load,leg,t,k,end)
    receiver=5-leg
    front=leg-2
    def first(j):
        idx=np.flatnonzero(load[sl,j]>5.)
        return None if not len(idx) else 10*(k+1+int(idx[0])-t)
    frames=x[sl]
    roll,pitch=np.deg2rad(frames[:,4:6]).T
    up=np.stack((-np.sin(pitch),np.sin(roll)*np.cos(pitch),np.cos(roll)*np.cos(pitch)),axis=1)
    legs=frames[:,20:32].reshape(-1,3,4).transpose(0,2,1)
    centre=frames[:,3,None]+np.einsum("tj,tij->ti",up,entry.feet(legs))
    np.testing.assert_allclose(centre,frames[:,46:56:3],atol=1.e-6,rtol=0.)
    return (loss,first(front),first(receiver),pair,
            1000.*(centre[-1,receiver]-entry.RADIUS),
            1000.*(centre[-1,leg]-entry.RADIUS))


def report(base,stage,inputs,suffixes):
    entry.check_model()
    contents(base/"v2-frozen1227/stage.sha256",stage)
    jobs,_,_=audit.pairs.frozen_jobs(base,inputs)
    text=["# 1227 · 첫 명령 변경 뒤의 하중 인계","",
          "1206 원본 → 감속 재분배 순이다. 정지 요청을 0ms로 두고 첫 변경 바로 다음 표본부터 "
          "240ms까지 센다. 기존 지지 뒷발의 첫 5N 이하와 반대 대각선 앞발·뒷발의 첫 5N 초과, "
          "두 발이 연속 두 번 5N을 넘긴 두 번째 시각을 구분한다. –는 이 구간에 없었다는 뜻이다.","",
          "마지막 두 열은 240ms의 실제 발 충돌구 중심 높이에서 반지름 22mm를 뺀 값이다. "
          "평지 모델에서 관절과 몸통 자세로 높이를 다시 확인했다. 음수는 접촉 모델에서의 침투다.","",
          "|시드|시작|기존 발|기존 하중 저하 ms|새 앞발 ms|새 뒷발 ms|새 발쌍 확인 ms|새 뒷발 높이 mm|기존 뒷발 높이 mm|",
          "|---|---|---|---|---|---|---|---|---|"]
    require(suffixes and set(suffixes)<={"11","21"} and len(suffixes)==len(set(suffixes)),
            "invalid contact selection")
    for suffix in suffixes:
        seed=226100+int(suffix[0])
        control=audit.original.baseline(base,seed)
        rows,changed=audit.checked(base,suffix,control,jobs,stage,inputs)
        scores=read(base/("v2-control1227"+suffix)/"scores.json")["records"]["parent"]
        for scene in sorted(changed):
            stop=changed[scene][0]
            t,k=stop["release"],stop["trigger"]
            with source(base/"v2-raw1206",control[1]["parent"][scene]) as a, \
                    source(base/"v2-raw1227",scores[scene]) as b:
                x,y=a["rows"],b["rows"]
                np.testing.assert_array_equal(x[:k+1],y[:k+1])
                leg=int(np.argmax(x[k,12:14]))+2
                before,after=contact(x,t,k,leg),contact(y,t,k,leg)
            vals=[audit.pair(i,j) if col<4 else audit.pair(i,j,"+.2f")
                  for col,(i,j) in enumerate(zip(before,after,strict=True))]
            row=rows[scene]
            text.append(f"|{seed}|{row['arm']} {row['key']}|{('RL','RR')[leg-2]}|"+"|".join(vals)+"|")
    return "\n".join(text+[""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=("11","21"),action="append")
    args=cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or ["11","21"]),end="")
