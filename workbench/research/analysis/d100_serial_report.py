"""Compare recorded D100 register commands and Genesis contact traces."""
import csv
import json
import math
from html import escape
from pathlib import Path
import sys

import numpy as np

from workbench.research.experiments.mobile_manipulation.d100_serial import LIMITS

COLORS = ('#ac3f1f', '#006f71')
MODES = ('profile', 'step')


def read_case(path):
    data = json.loads(path.read_text())
    s, trace = data['summary'], data['trace']
    a = np.array([r['q'] for r in trace])
    q = np.array([r['target'] for r in trace])
    requested = np.array([r['pilot'] for r in trace])
    times = np.array([r['time_s'] for r in trace])
    hold = np.array([r['hold_s'] for r in trace])
    assert np.allclose(times, np.arange(8001)*.0025)
    assert np.count_nonzero(np.diff(q, axis=0).any(axis=1)) == s['capture']['updates']
    error = abs(a-q)
    latest = abs(a-requested)
    assert np.allclose(error.max(axis=0), s['shaft_tracking']['peak'])
    assert np.allclose(latest.max(axis=0), s['pilot_tracking']['peak'])
    assert s['passed'] == bool((error <= LIMITS).all() and (latest <= LIMITS).all()
        and s['body_stop_tick'] < 0 and s['first_fault'] is None and any(t['success'] for t in trace))
    reset = np.flatnonzero((hold[:-1] >= .2) & (np.diff(hold)<0))
    # HoldTracker restarts at one tick only if contact is still eligible but
    # accumulated hand-relative slip exceeded the limit.
    slip_reset = reset[hold[reset+1] == s['capture']['dt_s']]
    row = dict(run=path.stem.rsplit('_', 1)[0], mode=s['mode'], passed=s['passed'],
        linear_mm=error[:,0].max()*1000, roll_deg=np.degrees(error[:,1].max()),
        bend1_deg=np.degrees(error[:,2].max()), bend2_deg=np.degrees(error[:,3].max()),
        pilot_roll_deg=np.degrees(latest[:,1].max()),
        first_excess_s=s['shaft_tracking']['first_excess_s'],
        first_pilot_excess_s=s['pilot_tracking']['first_excess_s'],
        first_grasp_s=None if s['first_grasp'] is None else s['first_grasp']*.0025,
        hold_s=s['best_hold'], first_success_s=s['first_success_s'],
        tracking_pass=bool((error <= LIMITS).all() and (latest <= LIMITS).all()),
        hold_pass=any(t['success'] for t in trace),
        body_stop=s['body_stop_tick'] >= 0, physical_fault=s['first_fault'] is not None,
        peak_clearance_mm=s['peak_clearance']*1000,
        final_contact_fraction=trace[-1]['contact_fraction'],
        final_clearance_mm=trace[-1]['clearance_m']*1000,
        slip_resets=len(slip_reset),
        peak_node_spread_rad=np.max([r['joint_spread_rad'] for r in trace]),
        resets_s=' '.join(f'{times[i+1]:.4f}' for i in reset),
        pre_reset_slip_mm=' '.join(f"{trace[i]['slip_m']*1000:.3f}" for i in reset),
        max_delay_ms=s['capture']['max_latch_delay_ms'])
    capture = s['capture']
    series = (np.degrees(error[:,1]), hold, np.array([r['clearance_m']*1000 for r in trace]))
    if capture.get('prepared'):
        # The prepared trajectory has no per-sample Pilot dispatch timestamps.
        # Both references use the Jetson clock, including the unrounded q.
        row['applied_q_roll_deg'] = row.pop('pilot_roll_deg')
        row['first_applied_q_excess_s'] = row.pop('first_pilot_excess_s')
        row.update(nominal=capture['nominal'], pause_ms=capture['pause_ms'],
                   time_origin=capture['time_origin'], updates=capture['updates'],
                   last_packet_s=capture['last_packet_s'],
                   applied_q_linear_mm=latest[:, 0].max()*1000,
                   applied_q_bend1_deg=np.degrees(latest[:, 2].max()),
                   applied_q_bend2_deg=np.degrees(latest[:, 3].max()),
                   final_hold_s=hold[-1], final_success=trace[-1]['success'])
        series += (np.array([r['slip_m']*1000 for r in trace]),)
    return row, series


def chart(title, series, limit, maximum, colors=COLORS):
    lines = [f'<h3>{title}</h3><svg viewBox="0 0 920 188" role="img" aria-label="{title}">']
    def y(v):
        return 152-v*136/maximum
    for second in range(0,21,2):
        x = 50+second*41
        lines.append(f'<path d="M{x},10V152" class="grid"/><text x="{x}" y="174">{second}s</text>')
    for v in (0, maximum):
        lines.append(f'<path d="M50,{y(v)}H870" class="grid"/><text x="21" y="{y(v)+4}">{v:g}</text>')
    for data, color in zip(series, colors):
        # Retain peaks and resets even when several samples share a screen pixel.
        bins = data[:-1].reshape(-1, 8)
        indices = np.sort(np.stack([bins.argmin(1),bins.argmax(1)], axis=1),axis=1)
        keep = np.r_[0,(indices+8*np.arange(len(bins))[:,None]).ravel(),len(data)-1]
        points = ' '.join(f'{50+i*.1025:.2f},{y(data[i]):.2f}' for i in keep)
        lines.append(f'<polyline points="{points}" stroke="{color}" stroke-width="1.7" fill="none"/>')
    lines.append(f'<path d="M50,{y(limit)}H870" stroke="#48596b" stroke-dasharray="4 4"/>'
                 f'<text x="895" y="{y(limit)+4}">{limit:.2f}</text></svg>')
    return ''.join(lines)


def build(folder):
    rows, groups = [], {}
    cases = [p for mode in MODES for p in folder.glob(f'*_{mode}.json')]
    if not cases:
        raise ValueError('No D100 serial replays found')
    for path in sorted(cases, key=lambda p: (p.name.startswith('nominal'), p.name)):
        row, arrays = read_case(path)
        groups.setdefault(row['run'], {})[row['mode']] = arrays
        rows.append(row)
    prepared = 'time_origin' in rows[0]
    assert all(('time_origin' in row) == prepared for row in rows)
    modes = ('step',) if prepared else MODES
    assert all(set(values)==set(modes) for values in groups.values())
    with (folder/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    html = ['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D100 · Genesis 재생</title><style>
body{font:16px/1.55 system-ui;color:#162d3b;background:#f4f6f7;max-width:980px;margin:auto;padding:24px}
h1{letter-spacing:-1px}p{color:#455e6c}table,details{background:white;border-radius:12px;width:100%;margin:16px 0}
td,th{text-align:right;padding:9px;font-variant-numeric:tabular-nums;border-bottom:1px solid #edf0f2}
td:first-child,th:first-child{text-align:left}summary{padding:18px;font-weight:bold;cursor:pointer}
h3{font-size:15px;margin:10px 18px}text{font:12px system-ui;fill:#435964;text-anchor:middle}
.grid{stroke:#dee4e7}svg{display:block;width:100%}div{overflow:auto}table{white-space:nowrap;font-size:14px}
.ok{color:#006f71}.fail{color:#ac3f1f}small{color:#506777}details p{margin:8px 18px}
thead th{background:#e7eff2}td:first-child,th:first-child{position:sticky;left:0;background:#f7fafb}
</style><small>EleSim　/　Genesis　/　Robot 179</small><h1>D100 원통 파지와 Roll 추종</h1>''']
    if prepared:
        html.extend(prepared_summary(rows))
    else:
        html.extend(profile_summary(rows))
    plots = [('Roll 절대 오차 (°) · 송신 목표 기준',math.degrees(LIMITS[1]),10),
             ('연속 유지 시간 (s)',5,6),('원통 하단과 바닥 사이 간격 (mm)',20,600)]
    if prepared:
        plots.append(('현재 유지 구간의 최대 상대 미끄러짐 (mm)',10,12))
    for run in sorted(groups, key=lambda n: n=='nominal'):
        html.append('<details open><summary>'+escape(run)+'</summary>')
        if prepared:
            row = next(r for r in rows if r['run'] == run)
            html.append(f"<p>마지막 목표 변경 {row['last_packet_s']:.4f}초　·　"
                        f"유지 시간 초기화 (초) {row['resets_s'] or '없음'}　·　"
                        f"마지막 유지 구간 양면 접촉률 {row['final_contact_fraction']:.1%}</p>")
        for i,(label,limit,minimum) in enumerate(plots):
            series = [groups[run][mode][i] for mode in modes]
            colors = [COLORS[MODES.index(mode)] for mode in modes]
            maximum = max(minimum, math.ceil(max(data.max() for data in series)))
            html.append(chart(label, series, limit, maximum, colors))
        html.append('</details>')
    html.append('</html>')
    (folder/'report.html').write_text(''.join(html))


def prepared_summary(rows):
    actual = [r for r in rows if not r['nominal']]
    standard = [r for r in actual if not r['pause_ms']]
    if standard:
        yield (f"<h2>일반 실행 {len(standard)}건 중 {sum(r['passed'] for r in standard)}건 통과</h2>")
    yield """<p>정지 기립 Go2 · 300 g 원통 · 20초 · 모터 자체 가감속 해제<br>
    Pilot이 보낸 전체 경로를 Jetson이 적재한 뒤 시작 명령을 적용한 시점을 0초로 뒀다.
    가상 직렬 포트에서 기록한 모터 목표 틱을 송신 직후 첫 물리 계산 시점에 반영했다.
    물리 계산 간격은 2.5 ms다. 정시 대조는 같은 목표를 10 ms 시간표로 실행했다.</p>"""
    if actual:
        yield (f"<p>기록당 목표 변경 {actual[0]['updates']:,}회 · "
               f"최대 반영 지연 {max(r['max_delay_ms'] for r in actual):.4f} ms</p>")
    yield """<div><table><thead><tr><th>기록</th><th>조건</th><th>추종</th><th>미끄럼 초기화</th>
    <th>최장 유지</th><th>5초 달성 시점</th><th>종료 시 높이</th><th>종합</th></tr></thead><tbody>"""
    for row in rows:
        label = '일반'
        if row['nominal']:
            label = '정시 대조'
        elif row['pause_ms']:
            label = f"Pilot {row['pause_ms']:.1f} ms 정지"
        reached = row['first_success_s']
        at = f'{reached:.3f} s' if reached is not None else '—'
        failures = [name for name, flag in (('추종', not row['tracking_pass']),
                    ('파지 유지', not row['hold_pass']), ('본체 정지', row['body_stop']),
                    ('물리 폴트', row['physical_fault'])) if flag]
        result = '<b class="ok">통과</b>' if row['passed'] else f'<b class="fail">실패 ({", ".join(failures)})</b>'
        yield f"""<tr><td>{escape(row['run'])}</td><td>{label}</td><td>{'통과' if row['tracking_pass'] else '실패'}</td>
        <td>{row['slip_resets']}회</td><td>{row['hold_s']:.3f} s</td><td>{at}</td>
        <td>{row['final_clearance_mm']:.1f} mm</td><td>{result}</td></tr>"""
    yield """</tbody></table></div><p>원통 하단이 바닥에서 20 mm 이상 들리고 양쪽 접촉률이
    80% 이상인 상태로 5초 유지를 달성했는지 확인했다. 손에 대한 원통의 상대 미끄러짐이
    10 mm를 넘으면 유지 시간을 다시 센다. 그 순간 미끄러짐 기록도 0으로 돌아간다.
    표에는 0.2초 이상 유지 후 발생한 초기화만 집계했다.</p>
    <h2>축별 최대 추종 오차</h2><p>각 칸은 모터 송신 틱 기준 / 해당 송신 시점의 원래 관절 목표 기준이다.
    두 기준 모두 Linear 8 mm, 회전축 0.12 rad (약 6.88°) 한도를 적용했다.
    한도를 넘은 뒤의 재생은 원인 분석에만 사용한다.</p>
    <div><table><thead><tr><th>기록</th><th>Linear (mm)</th><th>Roll (°)</th>
    <th>Bend 1 (°)</th><th>Bend 2 (°)</th></tr></thead><tbody>"""
    for row in rows:
        yield f"<tr><td>{escape(row['run'])}</td>"
        for key in ('linear_mm', 'roll_deg', 'bend1_deg', 'bend2_deg'):
            yield f"<td>{row[key]:.3f} / {row['applied_q_'+key]:.3f}</td>"
        yield '</tr>'
    yield '</tbody></table></div><p><b class="ok">━ Genesis 재생</b>　┄ 판정 기준</p>'


def profile_summary(rows):
    html = ['''<p>기립 Go2 · 300 g · 20초 · 시간 간격 2.5 ms. 가상 직렬 포트의 실제 송신 틱과 시각을 사용했다.
정시 대조(nominal)는 같은 틱을 계획 시각에 보낸 경우다. 오차 한도는 직선축 8 mm, 회전축 0.12 rad다.
원통이 20 mm 이상 들린 채로 양쪽 접촉률이 80% 이상이어야 한다. 상대 미끄러짐이 10 mm를 넘으면 5초 유지 시간을 다시 잰다. 초과 이후 구간은 원인 분석을 위해 계속 재생했다.</p>
<div><table><thead><tr><th>기록</th><th>가감속</th><th>Roll 최대 오차</th><th>Pilot 대비</th><th>미끄럼 초기화</th><th>최장 유지</th><th>5초 달성 시점</th><th>종합</th></tr></thead><tbody>''']
    for row in rows:
        i = MODES.index(row['mode'])
        result = '통과' if row['passed'] else '실패'
        reached = row['first_success_s']
        at = f'{reached:.3f}s' if reached is not None else '—'
        html.append(f"""<tr><td>{escape(row['run'])}</td><td style="color:{COLORS[i]}">{('사용','해제')[i]}</td>
            <td>{row['roll_deg']:.2f}°</td><td>{row['pilot_roll_deg']:.2f}°</td>
            <td>{row['slip_resets']}회</td><td>{row['hold_s']:.3f}s</td><td>{at}</td><td>{result}</td></tr>""")
    html.append('''</tbody></table></div><p><b style="color:#ac3f1f">━ 가감속 사용</b>　
        <b style="color:#006f71">━ 가감속 해제</b>　┄ 판정 기준</p>''')
    return html


if __name__ == '__main__':
    build(Path(sys.argv[1]))
