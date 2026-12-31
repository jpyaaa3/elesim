from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_clock_cross import check_prefix, crossed
from workbench.research.experiments.go2_robust_reserve_cases import _hashes


def inputs():
    rows=[]
    for n in (359,383):
        for sign in (-1,1):
            clocks={s:[[0,1],[98,2],[246,1],[n-14,2]] for s in ('loads','arm','joints')}
            clocks['imu']=[[t,3-d] for t,d in clocks['loads']]
            row=dict(n=n,split='train',key='WE',events=[],dynamic=False,train_block=0,
                     train_budget=1,train_slot=0,train_reserve=False,name=f'{n}-{sign}',
                     suite='E2',family=7,delay='dynamic',robust=dict(explore=3,sign=sign),
                     physical=dict(delay_ticks=clocks))
            row.update(_hashes(row))
            rows.append(row)
    return rows


def test_crossed_schedule_and_source_integrity():
    source=inputs()
    old=deepcopy(source)
    cases=crossed(source)
    assert old==source
    for i,c in enumerate(cases):
        assert c['split']=='development' and 'train_block' not in c
        assert c['command_hash']==source[i]['command_hash']
        assert c['environment_hash']==source[i^2]['environment_hash']
    source[0]['physical']['com_mm']=[0,5]
    with pytest.raises(ValueError):
        crossed(source)


def test_prefix_covers_later_stop_and_isolates_sensor_shift():
    histories={}
    for n in (359,383):
        for switch in (345,369):
            for choice in (0,1):
                histories[n,switch,choice]={k:(np.arange(n)>=switch+i).astype(float)
                                            for i,k in enumerate(('rl_clock','write','rows'))}
    check_prefix(histories)
    histories[383,369,1]['write'][370]+=1
    with pytest.raises(ValueError,match='leaked'):
        check_prefix(histories)


def test_same_approach_with_shifted_disturbance_is_separate():
    from workbench.research.analysis.go2_robust_release_effect import classify
    a,_,b,_=inputs()
    a['seed']=b['seed']=72
    r=dict(command='WE',stops=[359,383],identical=False)
    assert classify(r,a,b)=='approach_changed'
    r['identical']=True
    assert classify(r,a,b)=='schedule_changed'
    b['environment_hash']=a['environment_hash']
    assert classify(r,a,b)=='fixed_world'
    b['seed']=73
    with pytest.raises(ValueError):
        classify(r,a,b)
