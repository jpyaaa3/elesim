"""Export audited physical trials, sparse corrections and a self-contained map."""
import json
import csv
from pathlib import Path
import numpy as np
from .data import OUT, OLD, records, read, placements, FEATURES
from .risk import radii, arrays, margin
from .audit import fallback
from .evaluate import result, metrics
from ..mobile_manipulation.d100_offsets import RADII,ANGLES

HERE=Path(__file__).resolve().parent


def save(path,rows):
    with (OUT/path).open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics():
    rows=result('diagnosis')
    ids=json.loads((OUT/'diagnosis/subset.json').read_text())
    ref=records()
    pairs=[]
    for j,r in enumerate(rows):
        prior=ref[ids[j]]
        assert (int(prior['tick']),prior['reason'])==(r['tick'],r['reason'])
        bad=r.get('bad',[])
        first=r.get('first') or (bad[0] if bad else None)
        series=np.asarray(r['series'])[:1+r['tick']//10]
        pairs.append(dict(pair=j//2+1,point=r['point'],radius=r['radius_mm'],angle=r['angle_deg'],
                          reason=r['reason'],terminal_tick=r['tick'],first=first,
                          bad=bad,reset=r.get('reset'),grasp=r['grasp'],best=r['best_hold_s'],
                          max_xy_mm=round(np.linalg.norm(series[:,4:6],axis=1).max()*1000,3),
                          max_roll_error_deg=round(np.rad2deg(abs(series[:,1]).max()),3),
                          max_node_error_deg=round(np.rad2deg(abs(series[:,2:4]).max()),3)))
    save('pairs.csv',pairs)


def assemble():
    rows,cmd=read(OUT/'all')
    xyz=arrays(rows)
    features=np.load(OUT/'all.npy')
    first=json.loads((OUT/'frozen.json').read_text())
    second=json.loads((OUT/'second.json').read_text())
    score=margin(features,xyz).min(-1)-first['threshold']
    flagged=fallback(features,xyz,first["threshold"])
    pred=score<=0
    seen=np.full(pred.shape,-1,int)
    old=json.loads((OUT/'old_indices.json').read_text())
    seen[old]=np.array([r['reason']!='success' for r in records()]).reshape(-1,97)
    raw=[]
    for folder in ['validation','sparse']:
        source,paths=read(OUT/folder)
        for r,c in zip(source,paths):
            assert np.array_equal(c,cmd[r['point']-1])
        for r in result(folder):
            i=r['point']-1
            j=1+16*RADII.index(r['radius_mm'])+ANGLES.index(r['angle_deg']) if r['radius_mm'] else 0
            assert seen[i,j]==-1 and np.allclose(r['actual_xy_mm'],xyz[i,j])
            seen[i,j]=int(r['reason']!='success')
            raw.append(dict(batch=folder,**r))
    save('verification.csv',raw)
    audit=second['audit']
    query=np.zeros(pred.size,bool)
    query[second['queries']]=True
    query=query.reshape(pred.shape)
    assert (seen[query]>=0).all() and (seen[audit]>=0).all()
    assert pred[first['indices']].tolist()==first['predicted']
    scores=json.loads((OUT/'metrics.json').read_text())
    for label,mask in [('second',pred),('second_corrected',np.where(query,seen,pred).astype(bool))]:
        scores[label]=metrics(mask[audit],seen[audit].astype(bool))
        print(label,scores[label])
    scores['second_corrected']['queries']=int(query[audit].sum())
    (OUT/'metrics.json').write_text(json.dumps(scores,indent=2))
    mixed=np.where(seen<0,pred,seen).astype(bool)
    directions=radii(mixed)
    rawdirs=radii(pred)
    # Angular sector quadrature for a disk clipped at 30 mm, including disconnected islands.
    rings=np.array([0,*RADII])
    bounds=np.r_[0,(rings[1:]+rings[:-1])/2,30]
    areas=np.pi*(np.diff(bounds**2))
    count=np.column_stack([~mixed[:,0],(~mixed[:,1:]).reshape(-1,6,16).mean(2)])
    area=count@areas
    data=[]
    summary=[]
    for i,r in enumerate(rows):
        value=directions[i].tolist()
        flags=flagged[i]
        data.append(dict(id=i+1,xy=np.round(r['xy_mm'],5).tolist(),q=np.round(r['q_deg'],5).tolist(),
                         w=np.round(r['weights'],7).tolist(),mu=round(r['mu_min'],6),
                         p=pred[i].astype(int).tolist(),g=seen[i].tolist(),u=flags.astype(int).tolist(),
                         d=value,raw=rawdirs[i].tolist(),area=round(area[i]),root=r['root'],kind=r['feature']))
        summary.append(dict(id=i+1,x=r['xy_mm'][0],y=r['xy_mm'][1],q3=r['q_deg'][0],q4=r['q_deg'][1],
                            mu=r['mu_min'],weights=r['weights'],raw_radius=min(rawdirs[i]),radius=min(value),
                            area=area[i],verified=int((seen[i]>=0).sum()),disagree=int(((seen[i]>=0)&(seen[i]!=pred[i])).sum()),
                            **{f'deg_{a:g}':b for a,b in zip(ANGLES,value)}))
    save('map.csv',summary)
    np.savez_compressed(OUT/'capture.npz',features=features,columns=FEATURES,xy=xyz,margin=score,
                        prediction=pred,genesis=seen,needs_check=flagged&(seen<0),corrected=mixed,directions=directions)
    page=dict(points=data,aim=first['targets']['30']+1,extra=[])
    if (OUT/'aim_extra.csv').exists():
        with (OUT/'aim_extra.csv').open() as fp:
            page['extra']=[[float(r['radius_mm']),float(r['angle_deg']),r['reason']=='success']
                           for r in csv.DictReader(fp)]
    (OUT/'map.json').write_text(json.dumps(page,separators=(',',':')))
    html=(HERE/'view.html').read_text().replace('/*DATA*/',(OUT/'map.json').read_text()).replace(
        '/*DRAW*/',(HERE/'draw.js').read_text())
    (OUT/'HugCapture.html').write_text(html)
    print('total',len(data),'verified',np.sum(seen>=0),'disagree',np.sum((seen>=0)&(seen!=pred)))
    print('aim',summary[page['aim']-1])


if __name__=='__main__':
    diagnostics()
    assemble()
