"""Synchronize the two Genesis recordings with telemetry from the same runs."""
import json
import argparse
import csv
import math
import subprocess
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parents[4]/'workbench/evidence/generated/arm-exploration'
parser=argparse.ArgumentParser()
parser.add_argument("--geared",action="store_true")
geared=parser.parse_args().geared
base = 'geared-gravity' if geared else 'genesis-gravity'
subtitle=base+'.ass'
modes = ['fixed','tracking']
ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 720
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Head,DejaVu Sans,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Data,DejaVu Sans Mono,29,&H00F4E4CD,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

def stamp(i):
    return f"0:00:{i//25:02}.{4*(i%25):02}"


def label(start,end,style,x,y,text):
    global ass
    ass+=f'Dialogue: 0,{stamp(start)},{stamp(end)},{style},,0,0,0,,{{\\pos({x},{y})}}{text}\n'


for j,mode in enumerate(modes):
    scene=json.loads((out/f'{base}-{mode}.json').read_text())
    frames=scene['frames']
    idx=scene['names'].index('gripper_base')
    z=scene['initial'][idx][2]
    assert len(frames)==950 and all(f['N']==0 for f in frames if f['t']<=5 or f['t']>13.3)
    print(mode, 'first contact',next(f['t'] for f in frames if f['N']))
    for a,b in [(4,5),(13.28,13.3),(18,19)]:
        group=[f for f in frames if a<f['t']<=b]
        print(b,'sag mm',1000*(z-mean(f['pos'][idx][2] for f in group)),
              'angles', [mean(v) for v in zip(*(f['ab'] for f in group))],
              'N',group[-1]['N'],'ticks',group[-1]['offset_ticks'])
    print('return 5 deg', max(f['t'] for f in frames if abs(sum(f['ab'])-20)>5)-13.3+.02)
    if geared:
        spread=[max(math.degrees(max(f['q'][k:k+5])-min(f['q'][k:k+5])) for f in frames) for k in (2,7)]
        print('peak spread deg',spread,'mean wall N',mean(f['N'] for f in frames if 12.8<f['t']<=13.3))
        with (out/f'{base}-{mode}-effort.csv').open() as source:
            rows=[list(map(float,r)) for r in list(csv.reader(source))[1:]]
        assert len(rows)==4750
        for k,kt in [(3,10.6/4.4),(8,7.3/4.4)]:
            assert all(all(x==0 for x in r[k+1:k+5]) for r in rows)
            print('max mA, hold mA',max(abs(r[k]) for r in rows)*200/kt,
                  mean(abs(r[k]) for r in rows if 4<r[0]<=5)*200/kt)
        label(0,475,'Data',960*j+560,38,'1 DOF / bend')
    x=960*j+34
    label(0,475,'Head',x,38,['FIXED','TRACKING'][j])
    label(0,475,'Data',x+245,38,['Target pose','100 ms updates'][j])
    for i,f in enumerate(frames[1::2]):
        a,b=f['ab']
        u,v=(t*360/4096 for t in f['offset_ticks'])
        label(i,i+1,'Data',x,644,f'Bend 1 {a:6.1f}°     Bend 2 {b:6.1f}°     Wall {f["N"]:5.1f} N')
        label(i,i+1,'Data',x,685,f'Offset {u:6.1f}°     Offset {v:6.1f}°')
        if not j:
            label(i,i+1,'Data',1730,38,f'{f["t"]:5.2f} s / 19 s')
(out/subtitle).write_text(ass)
filters=('[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack,'
         'pad=1920:720:0:76:color=0x111D2C,drawbox=x=958:y=0:w=4:h=720:color=0x42576F:t=fill,ass='+subtitle)
subprocess.run(['ffmpeg','-v','error','-y','-i',base+'-fixed.mp4','-i',base+'-tracking.mp4',
                '-filter_complex',filters,'-c:v','libx264','-threads','4','-crf','16',
                '-pix_fmt','yuv420p','-movflags','+faststart',base+'-compare.mp4'],cwd=out,check=True)
