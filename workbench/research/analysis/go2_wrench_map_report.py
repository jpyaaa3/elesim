"""Generate a standalone 6D map viewer, printable overview and anchor table."""
from pathlib import Path
import csv
import json
import numpy as np
from .go2_wrench_map import COUNTS

LAYERS=['arm','fast','moving','impacts']
NAMES=['팔 기본 속도','팔 한계 속도','보행 중 상부','외부 충격 정점']
ORDER=list(map(str,COUNTS))
NAVY='#172e42'
ACCENT=['#20846e','#3779b7','#c85b32','#9c58ad']


def load(p):
    return json.loads(p.read_text())


def fold_layers(folder):
    shared=load(folder/'shared.json')
    folds=shared['folds']
    out={}
    for k in LAYERS+['phase']:
        if k in ('arm','fast'):
            doc=load(folder/(k+'-curve.json'))
            parts=[doc['curve']['test']]
        elif k=='moving':
            parts=[s['moving']['all'] for s in folds]
        elif k=='phase':
            parts=[p for s in folds for p in s['moving']['phases'].values()]
        else:
            parts=[s['impact'] for s in folds]
        out[k]={e:[min(t[n]['strict'] if e=='0' else t[n]['within'][e] for t in parts)
                     for n in ORDER] for e in ('0','1','2','4','8')}
    return out


def render(folder,dest):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    dest.mkdir(parents=True,exist_ok=True)
    curves=fold_layers(folder)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':NAVY,
                         'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,
                         'axes.edgecolor':'#d8e1eb','axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(14,8),layout=None)
    fig.text(.06,.936,'Go2   /   Wrench map',fontsize=23,weight='bold')
    fig.text(.06,.895,'Body frame    +X forward    +Y left    +Z up      •      Moments about the base origin',fontsize=11)
    data=[]
    for i,k in enumerate(LAYERS):
        with np.load(folder/(k+'-display.npz')) as src:
            x=src['x']
            groups,labels=np.unique(src['group'],return_inverse=True)
            data.append(dict(name=NAMES[i],x=x.round(4).tolist(),g=labels.tolist(),labels=groups.tolist(),
                             a=src['anchors'].round(4).tolist(),curves=curves[k]))
        if i==0:
            continue
        ax=fig.add_axes([.06+(i-1)*.321,.55,.275,.258])
        j,h=[(2,4),(0,4),(1,3)][i-1]
        ax.set_title(['Arm  /  fixed base, fast','Upper assembly  /  walking','External pulse  /  peak'][i-1],loc='left',pad=10,weight='bold',fontsize=12)
        for g,name in enumerate(groups):
            mask=labels==g
            ax.scatter(x[mask,j],x[mask,h],s=6,alpha=.48,lw=0,c=[ACCENT[0] if i==1 else ACCENT[i]],rasterized=True)
        ax.set_xlabel(['Fz  (N)','Fx  (N)','Fy  (N)'][i-1])
        ax.set_ylabel(['My  (N m)','My  (N m)','Mx  (N m)'][i-1])
        ax.grid(color='#dfe6eb',lw=.55)
        ax.set_axisbelow(True)
    ax=fig.add_axes([.06,.125,.675,.292])
    ax.set_title('Coverage on withheld samples   /   6D error ≤ 2 N equivalent',loc='left',pad=10,weight='bold',fontsize=12)
    for k,c,title in zip(['fast','moving','phase','impacts'],[ACCENT[0],ACCENT[2],NAVY,ACCENT[3]],
                          ['Arm, fast','Walking, overall','Walking, worst phase','External pulse']):
        ax.plot([int(n) for n in ORDER][5:],curves[k]['2'][5:],'.-',lw=2,c=c,label=title,markersize=7)
    ax.axhline(.95,ls='--',lw=1,c='#667885')
    ax.set_xscale('log',base=2)
    ax.set_xticks([13,16,24,32,40,64,96,128,170,256],labels=[13,16,24,32,40,64,96,128,170,256])
    ax.set_xlabel('Number of representative samples')
    ax.set_ylim(.50,1.015)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(loc='center left',bbox_to_anchor=(1.015,.5),frameon=False)
    ax.grid(color='#dfe6eb',lw=.6)
    fig.text(.06,.027,'2D projections show subsamples. Coverage uses all six components. Walking and pulse lines use the worst direction split. No locomotion success rate is implied.',fontsize=9)
    fig.savefig(dest/'overview.png',dpi=145)
    plt.close(fig)
    raw=json.dumps(dict(series=data,phase=curves['phase'],order=ORDER),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    template=Path(__file__).with_suffix('.html').read_text()
    (dest/'index.html').write_text(template.replace('/*DATA*/',raw))
    with (dest/'anchors.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['layer','rank','Fx_N','Fy_N','Fz_N','Mx_Nm','My_Nm','Mz_Nm','source','sample','group','extra_kg','evidence_sha256'])
        runs=load(folder/'runs.json')
        for k in LAYERS:
            if k in ('arm','fast'):
                tag=load(folder/(k+'.json'))
            for j,r in enumerate(load(folder/(k+'-anchors.json')),1):
                if k=='moving':
                    row=runs[r['run']]
                    ref=[row['name'],r['tick'],r['phase'],row['mass'],row['sha256']]
                elif k=='impacts':
                    ref=[r['link'],r['peak_tick'],r['region'],'',r['sha256']]
                else:
                    row=tag[r['run']]
                    ref=[row['group_id'],r['tick'],r['mode'],r['m'],row['path_sha256']]
                w.writerow([k,j,*r.get('wrench',r.get('peak')),*ref])
    with (dest/'coverage.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['layer','tolerance_N_equivalent',*ORDER])
        for key,block in curves.items():
            for budget,ratios in block.items():
                w.writerow([key,budget,*ratios])


if __name__=='__main__':
    import sys
    render(Path(sys.argv[1])/'v2-review1255', Path('workbench/evidence/curated/planning/go2_wrench_map'))
