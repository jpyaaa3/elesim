"""Paired sensitivity of a contact-state nearest-neighbour Stand controller.

Calibration sees only two sets of paired proprioceptive measurements. The
source action number, scenario name and outcome are never input to the fit or
to the run-time distance. Existing signatures remain the only landing bank.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def dominant_offset(pin, servo):
    """Find the most energetic direction of *paired* arm response changes."""
    pin, servo = np.asarray(pin,dtype=float), np.asarray(servo,dtype=float)
    if pin.shape != servo.shape or pin.ndim != 2 or len(pin) < 2:
        raise ValueError('expected pairs of state vectors')
    error = pin-servo
    if not np.isfinite(error).all():
        raise ValueError('invalid state')
    _,s,v = np.linalg.svd(error, full_matrices=False)
    if s[0] < 1.e-9 or s[0]-s[1] < 1.e-7:
        raise ValueError('no identifiable offset direction')
    axis = v[0].copy()
    # Make the serialized axis independent of sign conventions of the SVD.
    if axis[np.argmax(abs(axis))] < 0:
        axis *= -1.
    return axis, float(s[0]**2/np.square(s).sum())


def nearest(state, signatures, axis=None):
    """Select from measured state, optionally ignoring a single response direction."""
    delta = np.atleast_2d(state)[:,None,:]-np.asarray(signatures)
    if axis is not None:
        axis = np.asarray(axis)
        if axis.shape != (delta.shape[2],) or not abs(np.linalg.norm(axis)-1.) < 1.e-8:
            raise ValueError('the offset axis must have unit norm')
        delta = delta-(delta@axis)[:,:,None]*axis
    return np.linalg.norm(delta,axis=2).argmin(1)


def translation_bound(observed, reference):
    """Necessary condition for a common translation to preserve nearest labels.

    If xi-b and xj-b both prefer distinct prototypes yi and yj, adding the two
    strict nearest inequalities yields (xi-xj).(yi-yj)>0, independent of b.
    """
    count = len(observed)
    if count > 12:
        raise ValueError('evaluate this exact diagnostic on a small set')
    bad = {}
    for i,j in combinations(range(count),2):
        delta = reference[i]-reference[j]
        dot = (observed[i]-observed[j])@delta
        if np.linalg.norm(delta) and dot < 0:
            bad[i,j] = float(dot)
    for k in range(count,0,-1):
        if any(not any(edge in bad for edge in combinations(group,2))
               for group in combinations(range(count),k)):
            return k,bad
    raise AssertionError('a single state should always be admissible')


def _sample(file):
    with np.load(file,allow_pickle=False) as z:
        case = json.loads(str(z['case']))
        if case['key'] != 'S' or str(z['fault']):
            raise ValueError(f'expected complete backward data in {file}')
        measurement = z['r_brake_signature'][0].copy()
        start = case['n']
        stop = z['rows'][start:start+46]
        actual = np.r_[stop[-1,20:32],.08*stop[-1,32:44]]
        np.testing.assert_allclose(actual, measurement, atol=1.e-6, rtol=0.)
        # Only pairing uses the common experimental inputs.
        pair = tuple(case.get(k) for k in ('n','wait','source','half','heading','mu'))
        return pair,measurement,stop,bool(case.get('r_research_arm'))


def fit(root, bank, axis_file, output):
    if __package__:
        from .go2_compound_regression import _slip
    else:
        from go2_compound_regression import _slip
    raw, servo = {}, {}
    for pattern in ('home1-pin-S-*','home1-servo-S-*','homePD-servo-S-*','home2-newpd-S-*'):
        for path in sorted(root.glob(pattern+'.npz')):
            token,x,stop,pd = _sample(path)
            records = servo if pd else raw
            if token in records:
                raise ValueError('duplicate paired state')
            records[token] = x, stop, path.name
    if set(raw) != set(servo) or len(raw) != 5:
        raise ValueError('incomplete paired states')
    pin,y = (np.stack([source[k][0] for k in raw]) for source in (raw,servo))
    with np.load(bank,allow_pickle=False) as z:
        refs = z['signatures'].copy()
        if float(z['start']) != .45:
            raise ValueError('handover tick changed')
    # Fit and leave-one-pair-out estimates see no table assignment.
    axis, explained = dominant_offset(pin,y)
    residual = pin-y
    mean_fraction = len(pin)*np.square(residual.mean(0)).sum()/np.square(residual).sum()
    means = (residual.sum(0)-residual)/(len(pin)-1)
    folds = []
    for i,state in enumerate(pin):
        direction,_ = dominant_offset(np.delete(pin,i,0),np.delete(y,i,0))
        folds.append(nearest(state,refs,direction)[0])
    label = nearest(y,refs)
    bound,bad = translation_bound(pin,refs[label])
    methods = dict(raw=nearest(pin,refs), mean=nearest(pin-residual.mean(0),refs),
                   mean_fold=nearest(pin-means,refs), axis=nearest(pin,refs,axis),
                   axis_fold=np.array(folds))
    record = dict(source='paired_joint_states', axis=axis.tolist(),
                  bank_sha256=sha256(bank.read_bytes()).hexdigest())
    axis_file.write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
    lines = ['# 후진 착지표와 팔 반력','',
             '다리 관절각 12개와 각속도에 0.08초를 곱한 12개 성분을 제동 0.45초에 읽었다. '
             '팔을 고정한 궤적과 위치 서보 궤적은 같은 출발 요청으로 짝지었다. '
             '제어기 입력에는 관절 관측만 사용했다. 아래 숫자는 기존 착지표에서 고른 행 번호다. '
             '서보와 같은 행을 골랐다는 사실만으로 물리 통과는 입증되지 않는다.','',
             '|고정팔 시행|서보|기존|평균 제거|평균 제외 검산|주축 제거|주축 제외 검산|10 mm 최초 위반 ms|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,(token,(_,stop,name)) in enumerate(raw.items()):
        fail = next((10*t for t in range(1,len(stop)) if _slip(stop[:t+1])>.01),None)
        lines.append('|'+'|'.join([name,str(label[i]),*[str(v[i]) for v in methods.values()],
                                   str(fail) if fail is not None else '–'])+'|')
    lines += ['|서보와 같은 선택 수|–|'+'|'.join(str((label==v).sum()) for v in methods.values())+'|–|','',
              f'공통 평균은 두 관측 차이의 제곱합 중 {100*mean_fraction:.2f}%, '
              f'주축 하나는 {100*explained:.2f}%를 설명한다. 제외 검산에서는 해당 한 쌍을 빼고 '
              '오차를 추정했다. 기존 착지표는 그대로여서 독립된 미사용 검증과는 구분한다.','',
              '두 관측 xᵢ, xⱼ에 같은 벡터를 더해 기존 표 yᵢ, yⱼ를 각각 더 가까운 표로 만들려면 '
              '(xᵢ−xⱼ)·(yᵢ−yⱼ)가 양수여야 한다. 각 거리 제곱을 비교한 두 부등식을 더하면 '
              '공통 이동이 소거된다. 아래의 음수 쌍 때문에 동시에 맞출 수 있는 경우는 최대 '
              f'{bound}/{len(raw)}건이다.','']
    for (i,j),dot in bad.items():
        lines.append(f'- {list(raw.values())[i][2]}와 {list(raw.values())[j][2]}의 내적은 {dot:.6f}다.')
    lines += ['','접지 밀림은 실제 최초 한계 초과 시점을 기록했다. 착지표를 고르기 전에 이미 '
              '초과한 경우에는 이후 표 선택만으로 기존 정밀 제동 기준을 만족시킬 수 없다. '
              '제동 후반의 하중 유지와 기립이 개선되는지 별도로 본다.','']
    output.write_text('\n'.join(lines),encoding='utf-8')


def run(root, axis_file):
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(Path(__file__).parent))
    import go2_flat_ab as ab
    from go2_compound_batch import Plant
    from go2_repair_home_parity import _read,replay
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.straight_stand import StandTrajectory
    keys = ['W-000','W-120','W-140']+[f'S-{i:03d}' for i in range(5)]
    trials = [_read(root,key) for key in keys]
    model = json.loads(axis_file.read_text())
    path = Path(__file__).parent/'home_gait/backward_28_stand_return.npz'
    if sha256(path.read_bytes()).hexdigest() != model['bank_sha256']:
        raise ValueError('landing bank differs')
    with np.load(path,allow_pickle=False) as bank:
        refs = bank['signatures']
    for trial in trials:
        if trial['name'].startswith('S'):
            state = trial['rows'][trial['begin']]
            x = np.r_[state[20:32],.08*state[32:44]]
            if nearest(x,refs)[0] != trial['profile']:
                raise ValueError('inconsistent original profile')
            selected = int(nearest(x,refs,model['axis'])[0])
            print('OFFSET_SELECTION',trial['name'],trial['profile'],selected,flush=True)
            trial['profile'] = selected
    cfg = ab.load_app_config('/opt/elesim/config/config.yaml',mode='remote')
    plant = Plant(ab,cfg,predict)
    snapshot, applied = replay(plant,trials,StandTrajectory)
    for trial,rows,targets in zip(trials,snapshot,applied,strict=True):
        at = trial['begin']
        if abs(targets[at]-trial['targets'][0]).max() > 1.e-5:
            raise RuntimeError('changed the overlapping command')
    if plant.attempts:
        raise RuntimeError('unexpected solver access')
    out = root/'home-offset-axis.npz'
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out,cases=keys,snapshots=snapshot,targets=applied,
                        begins=[r['begin'] for r in trials],profiles=[r['profile'] for r in trials],
                        response_axis=model['axis'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    offline = sub.add_parser('fit')
    for name in ('root','bank','axis','report'):
        offline.add_argument(name,type=Path)
    live = sub.add_parser('replay')
    live.add_argument('--out',type=Path,required=True)
    live.add_argument('--axis',type=Path,required=True)
    args = p.parse_args()
    if args.action == 'fit':
        fit(args.root,args.bank,args.axis,args.report)
    else:
        run(args.out,args.axis)
