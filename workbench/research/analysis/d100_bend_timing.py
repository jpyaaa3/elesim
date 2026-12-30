"""Compare D100 terminal Bend timing trials with their own unmodified replay."""
import argparse
from html import escape
from pathlib import Path

import numpy as np

from .d100_contact import Diagnostic, write_table
from .d100_serial_report import read_case
from workbench.research.experiments.mobile_manipulation.d100_serial import metrics


def verify_trial(ref, trial):
    a, b = ref.summary, trial.summary
    for key in ('source_sha256', 'pid', 'current_raw', 'place', 'mode', 'fixed'):
        assert a[key] == b[key], key
    for key in ('packet_sha256', 'dt_s', 'nominal', 'pause_ms', 'time_origin'):
        # A nominal control may use a different capture of the same trajectory.
        if key != 'packet_sha256' or not a['capture']['nominal']:
            assert a['capture'][key] == b['capture'][key], key
    np.testing.assert_array_equal(ref.time, trial.time)
    first = np.flatnonzero((trial.target != ref.target).any(axis=1))[0]
    assert trial.time[first] > 11.24
    np.testing.assert_array_equal(ref.q[:first], trial.q[:first])
    np.testing.assert_array_equal(ref.p[:first], trial.p[:first])
    np.testing.assert_array_equal(ref.target[ref.time >= 14.7], trial.target[ref.time >= 14.7])
    axes = 3 if b['capture']['bend2_only'] else 2
    np.testing.assert_array_equal(ref.target[:, :axes], trial.target[:, :axes])
    bias = b['capture'].get('bend2_bias')
    if bias is not None:
        # Bend2 has five equal hinges and the native shaft spans 4095 ticks.
        step = 2*np.pi / (5*4095)
        extra = (ref.target[:, 3] - trial.target[:, 3])/step
        np.testing.assert_allclose(extra, np.rint(extra), atol=1e-8)
        assert np.rint(extra.min()) == 0 and np.rint(extra.max()) == bias
        np.testing.assert_array_equal(ref.target[ref.time >= 14.63], trial.target[ref.time >= 14.63])
        return

    def ordered_targets(d):
        bend = d.target[:, axes:]
        return bend[np.r_[True, (np.diff(bend, axis=0) != 0).any(axis=1)]]

    np.testing.assert_array_equal(ordered_targets(ref), ordered_targets(trial))


def measure(file, d, ref):
    row, _ = read_case(file.with_suffix('.json'))
    key = d.summary['capture']
    loads = d.loads['node3']
    indices = np.flatnonzero(loads > 1.)
    if len(indices):
        first = indices[0]
        row.update(node3_s=d.time[first], node3_min_after_N=loads[first:].min(),
                   node3_mean_final_z_N=d.fz['node3'][-400:].mean())
    if len(d.reset):
        start = d.reset[0]
        row['max_from_first_reset_mm'] = 1000*np.linalg.norm(
            d.center[start:]-d.center[start].astype('f'), axis=1).max()
    # A common clock avoids comparing two different settling durations.
    late = d.window(round(14.7/d.dt), len(d.time)-1)
    row.update(variant=file.parent.name, bend_end=key.get('bend_end') or 1469,
               bend2_bias=key.get('bend2_bias') or 0,
               peak_gripper_N=d.loads['gripper_base'][d.time >= 11.24].max(),
               peak_100ms_gripper_N=np.convolve(d.loads['gripper_base'][d.time >= 11.24],
                                                np.ones(40)/40, mode='valid').max(),
               bend2_only=key.get('bend2_only', False), estimated_writes=key.get('estimated_writes', 0),
               late_rise_mm=late['rise_mm'], late_center_mm=late['center_mm'],
               original_target_excess_s=metrics(d.q, ref.target, d.dt)['first_excess_s'])
    return row


def timeline_cell(row):
    # Show all restarts, even when a trial succeeded by settling earlier.
    start = 20 - row['final_hold_s'] + .0025

    def x(t):
        return 40*(t-10)

    ticks = ''.join(f'<path d="M{x(t)} 4v20" stroke="#cbd5da"/>' for t in range(11, 20))
    resets = ''.join(f'<path d="M{x(float(t))} 6v16" stroke="#b94322" stroke-width="2"/>'
                     for t in row['resets_s'].split() if float(t) >= 10)
    node = row.get('node3_s')
    dot = f'<circle cx="{x(node)}" cy="14" r="4" fill="#244c9b"/>' if node is not None else ''
    return (f'<svg width="400" height="28" viewBox="0 0 400 28">'
            f'<rect y="8" width="400" height="12" fill="#edf2f4"/>{ticks}'
            f'<path d="M{max(0,x(start))} 14H400" stroke="#69c7ae" stroke-width="9"/>'
            f'<path d="M200 0v28" stroke="#243648" stroke-dasharray="3 2"/>{resets}{dot}</svg>')


def report(rows):
    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>D100 179번 · 마지막 조임 비교</title>
<style>body{font:15px/1.55 system-ui;color:#193445;margin:32px auto;padding:0 16px;max-width:1140px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:6px 9px;border-bottom:1px solid #d8e3e7}td:first-child,th:first-child{text-align:left}
th{background:#f2f6f7}svg{display:block;margin:auto}p{color:#526675}h2{margin-bottom:6px}
strong{color:#07745c}b{color:#b94322}</style>
<h1>D100 179번 · 마지막 Bend 조임</h1>
<p>Genesis · 300 g 원통 · 20초 재생 · 추종 8 mm 및 0.12 rad · 10 mm 이내 5초 연속 유지</p>
<p>각 줄의 시간축은 10~20초이며 한 칸은 1초다. 점선은 15초, 붉은 선은 10 mm 초과로 유지 시간을 다시 센 시각이다.
파란 점은 node3 법선력이 1 N을 넘은 시각, 녹색은 종료 직전 연속 유지 구간이다.</p>
<p>밑판 힘은 11.24초부터 그리퍼 밑판에 작용한 법선력의 100 ms 이동평균 중 최댓값이다.
보정량은 Bend2 모터의 추가 조임이며 14.60초에 0으로 돌아온다. 새 송신 시각은 인접한 기록 사이에서 추정했다.</p>''']
    for run in sorted({r['run'] for r in rows}, key=lambda k: (k == 'nominal', k)):
        title = '10 ms 정시 대조' if run == 'nominal' else escape(run[-4:])
        if run.endswith('a007'):
            title += ' · Pilot 일시 정지'
        parts.append(f'<h2>{title}</h2><div style="overflow:auto"><table><tr>'
                     '<th>조건</th><th style="text-align:center">10초 ───────── 15초 ───────── 20초</th>'
                     '<th>node3</th><th>유지 시간 초기화</th><th>최장 유지</th><th>밑판 힘</th><th>판정</th></tr>')
        for r in (r for r in rows if r['run'] == run):
            name = '원본'
            if r['bend2_bias']:
                name = f"Bend2 +{r['bend2_bias']}틱"
            elif r['bend_end'] != 1469:
                axes = 'Bend2' if r['bend2_only'] else '두 Bend'
                name = f"{axes} {r['bend_end']/100:.2f}초에 종료"
            result = '<strong>통과</strong>' if r['passed'] else '<b>미달</b>'
            node = f"{r['node3_s']:.4f}초" if 'node3_s' in r else '없음'
            times = ', '.join(r['resets_s'].split()) or '없음'
            parts.append(f"<tr><td>{name}</td><td>{timeline_cell(r)}</td><td>{node}</td>"
                         f"<td>{times}</td><td>{r['hold_s']:.4f}초</td>"
                         f"<td>{r['peak_100ms_gripper_N']:.1f} N</td><td>{result}</td></tr>")
        parts.append('</table></div>')
    return '\n'.join(parts) + '</html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('variants', nargs='+', type=Path)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--html', type=Path)
    args = parser.parse_args()
    rows = []
    files = [file for folder in args.variants for file in sorted(folder.glob('*_step.npz'))]
    if not files:
        parser.error('No trials to compare')
    for name in sorted({p.name for p in files}):
        base = args.baseline / name
        ref = Diagnostic(base, None)
        original = measure(base, ref, ref)
        rows.append(original)
        for file in files:
            if file.name != name:
                continue
            trial = Diagnostic(file, None)
            verify_trial(ref, trial)
            row = measure(file, trial, ref)
            if 'node3_s' in row and 'node3_s' in original:
                row['earlier_s'] = original['node3_s'] - row['node3_s']
            rows.append(row)
            print(row['variant'], row['run'], row.get('node3_s'), row['resets_s'],
                  row['hold_s'], row['passed'])
    write_table(args.csv, rows)
    if args.html:
        args.html.write_text(report(rows))


if __name__ == '__main__':
    main()
