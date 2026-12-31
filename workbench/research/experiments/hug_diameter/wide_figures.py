"""Publish standalone support and tolerance maps from the frozen wide study.

Run with ROOT [--measurements PATH] [--output DIRECTORY]. Source defaults to
ROOT/measurements.json. Only rank-zero wide nominal and signed-error rows enter
the figures. A missing or unmatched measurement never acquires a verdict.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re

from .wide_design import DIAMETER_OFFSETS, DIRECTIONS, PROBES, RADII


DIAMETERS = tuple(range(50, 251, 5))
MODES = {'fixed': '고정 몸체', 'guarded': '자유 몸체 · 정지 피드백', 'admitted': '고정·자유 양쪽 통과'}
TITLES = {'nominal': '명목 위치별 파지 결과', 'xy': '방향별 위치 오차 허용 거리', 'diameter': '직경 오차와 위치 오차의 영향'}
# Status colour, label ink and glyph. The glyphs survive grayscale printing.
STATES = {
    'pass': ('#087669', '#ffffff', ''),
    'fail': ('#ffe0d4', '#a62e21', '×'),
    'stop': ('#ffcc76', '#633902', '!'),
    'overlap': ('#e3d6f4', '#5d3282', 'O'),
    'missing': ('#e5ebee', '#65727b', '?'),
    'outside': ('#f3f5f6', '#718189', '–'),
}
DISTANCES = {0: '#f4b38e', 1: '#f1dda0', 2: '#bedfd3', 5: '#7dc2b3', 10: '#147f77', 20: '#064e4b'}


def _status(row):
    if row['success'] is None:
        if row.get('capture') or not row.get('reason'):
            raise ValueError('Unmeasured lane needs an exclusion reason')
        return 'missing'
    if any(type(row[k]) is not bool for k in ('success', 'would_abort', 'initial_overlap', 'capture')):
        raise ValueError('Expected explicit outcome gates')
    accepted = row['success'] and not row['would_abort']
    if (row['success'] != (row['reason'] == 'success') or row.get('accepted', accepted) != accepted
            or row['capture'] != (accepted and not row['initial_overlap'])
            or ('initial_gap_mm' in row and (not math.isfinite(row['initial_gap_mm'])
                or row['initial_overlap'] != (row['initial_gap_mm'] < 0)))):
        raise ValueError('Inconsistent capture flags')
    if row['initial_overlap']:
        return 'overlap'
    if row['would_abort']:
        return 'stop'
    return 'pass' if row['capture'] else 'fail'


class Study:
    """Match by the estimate, original point, applied errors and replay condition."""

    def __init__(self, measurements):
        self.values = {}
        identities = {}
        for r in measurements:
            if (r['method'] != 'wide' or r['split'] not in ('nominal', 'tolerance')
                    or r['rank'] != 0 or (r['free'] and not r['planted'])):
                continue
            if type(r['free']) is not bool or type(r['planted']) is not bool or r['planted'] != r['free']:
                raise ValueError('Unexpected body condition')
            mode = 'guarded' if r['free'] else 'fixed'
            d, p = r['estimated_diameter_mm'], r['point']
            dd, radius, angle = r['dD'], r['radius'], r['direction']
            nominal = r['split'] == 'nominal'
            if (not 50 <= d <= 250 or p not in range(1, 46) or dd not in (0, *DIAMETER_OFFSETS)
                    or r['diameter_mm'] != d+dd or r['diameter_mm'] not in DIAMETERS
                    or nominal != (dd == 0 and radius == 0)
                    or (not nominal and p not in PROBES) or (not radius and angle != 0)
                    or angle not in DIRECTIONS or radius not in (0, *RADII)
                    or (radius and dd and (abs(dd) != 2 or radius != 2))):
                raise ValueError('Unexpected probe design or signed diameter error')
            theta = math.radians(angle)
            x, y = r['measured_xy_mm']
            actual = r['xy_mm']
            if (not math.dist((r['dx'], r['dy']), (radius*math.cos(theta), radius*math.sin(theta))) < 1e-6
                    or not math.dist(actual, (x+r['dx'], y+r['dy'])) < 1e-6):
                raise ValueError('Signed XY error differs from the planned probe')
            status = _status(r)
            if status != 'missing':
                checksum = r['commands_sha256']
                if not re.fullmatch('[0-9a-f]{64}', checksum):
                    raise ValueError('Expected a command checksum')
                identity = (x, y, checksum)
                if identities.setdefault((d, p), identity) != identity:
                    raise ValueError(f'Changed centre or command at D{d:g} point {p}')
            key = (mode, d, p, dd, radius, angle)
            if key in self.values:
                raise ValueError(f'Duplicate replay {key}')
            self.values[key] = status
        if not self.values:
            raise ValueError('No main-strategy measurements')

    def status(self, mode, d, point, dd=0, radius=0, angle=0):
        if not 50 <= d <= 250 or not 50 <= d+dd <= 250:
            return 'outside'
        if mode == 'admitted':
            pair = {self.status(m, d, point, dd, radius, angle) for m in ('fixed', 'guarded')}
            return next(k for k in ('missing', 'overlap', 'stop', 'fail', 'pass') if k in pair)
        if mode not in MODES:
            raise ValueError('Unknown condition')
        return self.values.get((mode, d, point, dd, radius, angle), 'missing')

    def reach(self, mode, d, point, angle):
        """Longest consecutive tested prefix. Stop at the first gap or failure."""
        start = self.status(mode, d, point)
        if start != 'pass':
            return 'missing' if start == 'missing' else 'fail'
        reached = 0
        for radius in RADII:
            state = self.status(mode, d, point, 0, radius, angle)
            if state == 'missing':
                return 'missing'
            if state != 'pass':
                break
            reached = radius
        return reached

    def combined(self, mode, d, point, dd):
        states = [self.status(mode, d, point, dd, 2, angle) for angle in DIRECTIONS]
        if 'outside' in states or 'missing' in states:
            return 'outside' if 'outside' in states else 'missing'
        return states.count('pass')


WIDTH, HEIGHT, LEFT, TOTAL = 1640, 1462, 84, 1577
INK, MUTED, PAPER, TEAL = '#112f3d', '#4c6272', '#f8faf9', '#006d65'


class Figure:
    def __init__(self, kind, mode, checksum):
        self.kind = kind
        self.markup = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title summary">',
            f'<title id="title">{TITLES[kind]} · {MODES[mode]}</title>',
            '<desc id="summary">실제 직경 50–250 mm, 5 mm 간격의 41개 행. ? 기호는 미측정입니다.</desc>',
            '<g font-family="DejaVu Sans, Malgun Gothic, Noto Sans CJK KR, sans-serif">',
        ]
        self.rect(0, 0, WIDTH, HEIGHT, PAPER)
        self.rect(0, 0, WIDTH, 97, INK)
        self.text(27, 28, 'ELESIM   /   GENESIS     •     CYLINDER WRAP    50–250 mm', 15, '#84e3ce', 'start', True)
        self.text(25, 72, TITLES[kind], 32, '#ffffff', 'start', True)
        self.text(WIDTH-28, 44, MODES[mode], 26, '#ffffff', 'end', True)
        self.text(WIDTH-28, 76, '명목 접촉해  ·  모의실험  ·  실제 직경 5 mm 간격', 16, '#ccdee5', 'end')
        self.headers()
        self.text(27, 1409, {
            'nominal': '각 행의 위치 번호는 관절 삼각형을 8분할한 45개 명목점입니다. 직경마다 실제 XY는 달라집니다.',
            'xy': '각도는 +X에서 +Y 방향으로 잽니다. 첫 실패 뒤의 성공은 제외하며, 시험한 거리 사이의 성공은 보장하지 않습니다.',
            'diameter': 'ΔD = 실제 직경 − 추정 직경. 열마다 추정 직경과 명령이 달라질 수 있습니다. XY 2 mm의 분수는 8방향 중 성공 수입니다.',
        }[kind], 17, INK, 'start', True)
        self.text(27, 1439, '성공은 5초 유지, 몸체 정지 기준 및 시작 자세의 XY 투영 간격 검사를 모두 통과한 경우입니다.',
                  16, MUTED, 'start')
        self.text(WIDTH-25, 1439, 'SHA-256  '+checksum[:16], 14, MUTED, 'end')

    def text(self, x, y, label, size=16, fill=INK, anchor='middle', bold=False):
        self.markup.append(f'<text x="{x:g}" y="{y:g}" fill="{fill}" text-anchor="{anchor}" '
                           f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(label))}</text>')

    def rect(self, x, y, w, h, fill):
        self.markup.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}"/>')

    def cell(self, x, y, width, value, *, combined=False):
        if value in STATES:
            bg, ink, label = STATES[value]
        elif combined:
            bg = '#087669' if value == 8 else '#ffe0d4' if value == 0 else '#d3e9e2'
            ink, label = ('white' if value == 8 else INK), f'{value}/8'
        else:
            bg, ink, label = DISTANCES[value], ('white' if value >= 10 else INK), value
        self.rect(x+1, y+1, width-2, 25, bg)
        if label != '':
            self.text(x+width/2, y+19, label, 15, ink, bold=True)

    def headers(self):
        kind = self.kind
        if kind == 'xy':
            for i, value in enumerate(DISTANCES):
                x = 27+i*115
                self.cell(x, 109, 45, value)
                self.text(x+51, 129, 'mm', 16, MUTED, 'start')
            self.cell(727, 109, 36, 'fail')
            self.text(771, 129, '기준점 실패', anchor='start')
            self.cell(920, 109, 36, 'missing')
            self.text(964, 129, '미측정', anchor='start')
            self.text(WIDTH-25, 129, 'ΔD = 0  ·  0 → 1 → 2 → 5 → 10 → 20 mm', 17, TEAL, 'end', True)
        else:
            items = [('pass', '성공'), ('fail', '실패'), ('stop', '몸체 한계 초과'),
                     ('overlap', '초기 투영 겹침'), ('missing', '미측정')]
            if kind == 'diameter':
                items.append(('outside', '추정 범위 밖'))
                self.text(WIDTH-25, 129, '열 기준   ΔD (mm)', 17, TEAL, 'end', True)
            for i, (key, label) in enumerate(items):
                x = 27+239*i
                self.cell(x, 109, 36, key)
                self.text(x+46, 129, label, 16, INK, 'start')
        self.text(42, 174, '실제 D', 15, MUTED, bold=True)
        self.text(42, 202, 'mm', 15, MUTED)
        self.text(TOTAL, 174, {'nominal': '성공', 'xy': '≥2 mm', 'diameter': '직경만'}[kind], 15, TEAL, bold=True)
        self.text(TOTAL, 202, '/ 측정', 14, MUTED)
        if kind == 'nominal':
            self.rect(LEFT, 151, 1440, 30, '#dfefea')
            self.text(LEFT+720, 173, '위치 번호    /    진한 배경의 1, 9, 21, 45번에서 위치와 직경 오차를 시험했습니다.',
                      16, TEAL, bold=True)
            for p in range(1, 46):
                x = LEFT+32*(p-1)
                if p in PROBES:
                    self.rect(x+1, 184, 30, 25, INK)
                self.text(x+16, 202, p, 15, 'white' if p in PROBES else MUTED, bold=p in PROBES)
        else:
            for i, p in enumerate(PROBES):
                x = LEFT+i*360
                self.rect(x, 151, 352, 30, '#dfefea')
                if kind == 'xy':
                    self.text(x+176, 173, f'위치 {p}    /    방향', 16, TEAL, bold=True)
                    for j, angle in enumerate(DIRECTIONS):
                        self.text(x+22+j*44, 202, f'{angle}°', 15, MUTED)
                else:
                    self.text(x+115, 173, f'위치 {p}   /   XY 오차 0 mm', 15, TEAL, bold=True)
                    self.text(x+294, 173, 'XY 2 mm', 15, TEAL, bold=True)
                    for j, dd in enumerate((-5, -2, 0, 2, 5)):
                        self.text(x+23+j*46, 202, f'{dd:+g}' if dd else '0', 15, MUTED)
                    for j, dd in enumerate((-2, 2)):
                        self.text(x+265+j*58, 202, f'{dd:+g}', 15, TEAL, bold=True)

    def row(self, study, mode, i, d):
        y = 215+i*27+6*(i//5)
        self.text(42, y+19, d, 16, INK if i % 5 == 0 else MUTED, bold=True)
        values = []
        if self.kind == 'nominal':
            for j in range(45):
                state = study.status(mode, d, j+1)
                values.append(state)
                self.cell(LEFT+j*32, y, 32, state)
        elif self.kind == 'xy':
            for group, p in enumerate(PROBES):
                for j, angle in enumerate(DIRECTIONS):
                    value = study.reach(mode, d, p, angle)
                    self.cell(LEFT+group*360+j*44, y, 44, value)
                    values.append('pass' if value in (2, 5, 10, 20) else value)
        else:
            for group, p in enumerate(PROBES):
                x = LEFT+group*360
                for j, dd in enumerate((-5, -2, 0, 2, 5)):
                    state = study.status(mode, d-dd, p, dd)
                    if dd:
                        values.append(state)
                    self.cell(x+j*46, y, 46, state)
                for j, dd in enumerate((-2, 2)):
                    self.cell(x+236+j*58, y, 58, study.combined(mode, d-dd, p, dd), combined=True)
        total = sum(v not in ('missing', 'outside') for v in values)
        passed = values.count('pass')
        self.text(TOTAL, y+19, f'{passed}/{total}' if total else '–', 15, TEAL if total else MUTED, bold=True)

    def svg(self):
        return ''.join(self.markup) + '</g></svg>\n'



def _write(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    with path.open('xb') as stream:
        stream.write(data)


def _rasterize(paths, directory):
    """Optional host-side ffmpeg/librsvg export with a process-local Korean font."""
    import os
    import subprocess
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=directory) as staging:
        scratch = Path(staging)
        env = dict(os.environ, XDG_CACHE_HOME=str(scratch.resolve()))
        windows = Path('/mnt/c/Windows/Fonts')
        if (windows/'malgun.ttf').is_file():
            fonts = scratch/'fonts'
            fonts.mkdir()
            for name in ('malgun.ttf', 'malgunbd.ttf'):
                if (windows/name).is_file():
                    (fonts/name).symlink_to(windows/name)
            config = scratch/'fonts.conf'
            config.write_text('<fontconfig><include>/etc/fonts/fonts.conf</include><dir>'
                              +escape(str(fonts.resolve()))+'</dir></fontconfig>')
            env['FONTCONFIG_FILE'] = str(config.resolve())
        if not subprocess.check_output(['fc-list', ':lang=ko'], env=env).strip():
            raise RuntimeError('PNG export needs a Korean font. SVGs are already available.')
        for path in paths:
            raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-c:v', 'librsvg', '-i', str(path),
                                           '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png',
                                           '-threads', '1', '-'], env=env)
            if not raw.startswith(b'\x89PNG'):
                raise RuntimeError('PNG conversion failed')
            _write(path.with_suffix('.png'), raw)


def legend(checksum):
    links = ['| 측정 조건 | 명목점 | XY 오차 | 직경 및 복합 오차 |', '|---|---|---|---|']
    for mode, name in MODES.items():
        links.append('| '+name+' | '+' | '.join(f'[{title}]({kind}-{mode}.svg)'
                                                  for kind, title in TITLES.items())+' |')
    return """# 원기둥 감싸기 시험 지도

""" + '\n'.join(links) + """

주 방법인 `wide`의 명목 접촉해만 표시한다. 개발, 대조, 블라인드, 정지 피드백을
끈 자유 몸체는 제외한다. 각 행은 실제 직경이다. 성공은 5초 유지 판정과
몸체 정지 한계 및 초기 XY 투영 간격 검사를 통과한 `capture=true`다.
양쪽 통과는 같은 추정 직경·위치와 같은 명령 해시의 고정 및 자유 몸체
시험이 각각 같은 오차에서 모두 성공한 경우다. 한쪽이 없으면 미측정이다.
기호가 겹치면 미측정, 초기 겹침, 몸체 한계 초과, 실패 순으로 표시한다.

- 명목점 열 1–45는 관절 삼각형 내의 원래 표본 번호다. 같은 번호의
  실제 XY는 직경에 따라 변한다. 오른쪽은 성공 수 / 실제 측정 수다.
- 위치 허용 거리는 ΔD=0에서 표본 1, 9, 21, 45의 8방향을 각각 계산한다.
  +X에서 +Y로 각도를 잰다. 기준점부터 1, 2, 5, 10, 20 mm 순서로
  처음 실패하기 직전의 거리를 표시한다. 기준점 실패는 ×, 기준점만
  통과하고 1 mm에서 실패하면 0, 그 전에 누락이 있으면 ?다.
  오른쪽은 2 mm 이상인 방향 수 / 판단 가능한 방향 수다.
  시험점 사이의 연속적인 성공을 보증하지 않는다.
- 직경 오차 ΔD는 실제값에서 추정값을 뺀 값이다. 각 위치의 앞 5칸은
  위치 오차가 없을 때 ΔD가 −5, −2, 0, +2, +5 mm인 직접 시험 결과다.
  뒤 2칸은 ΔD가 −2, +2 mm이고 위치 오차가 2 mm인 8방향 중 성공 수다.
  한 방향이라도 누락되면 ?다. 추정 직경이 50–250 mm를 벗어나면 –다.
  오른쪽은 위치 오차가 없고 ΔD가 0이 아닌 시험의 성공 수 / 측정 수다.
  서로 다른 추정 직경에는 서로 다른 명령이 생성될 수 있다.

자료 SHA-256은 `""" + checksum + """`이다.
"""


def generate(root, *, measurements=None, output=None, png=False):
    source = measurements or root/'measurements.json'
    output = output or root/'figures'
    data = source.read_bytes()
    checksum = sha256(data).hexdigest()
    study = Study(json.loads(data))
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in TITLES:
        for mode in MODES:
            fig = Figure(kind, mode, checksum)
            for i, d in enumerate(DIAMETERS):
                fig.row(study, mode, i, d)
            path = output/f'{kind}-{mode}.svg'
            _write(path, fig.svg().encode())
            paths.append(path)
    _write(output/'README.md', legend(checksum).encode())
    if png:
        _rasterize(paths, output)
    return paths


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--measurements', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--png', action='store_true', help='Also make PNGs with ffmpeg and librsvg')
    for path in generate(**vars(parser.parse_args())):
        print(path)

