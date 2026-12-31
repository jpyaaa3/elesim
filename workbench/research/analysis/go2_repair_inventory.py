"""Local rollup of downloaded artifacts. Do not infer remote liveness from this."""
import argparse
from collections import Counter
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import numpy as np


def record(root, stage, next_action):
    now=datetime.now(timezone(timedelta(hours=9)))
    progress=root/'progress.json'
    data=json.loads(progress.read_text())
    old={r['name']:r for r in data['completed']}
    done=[]
    results=root/'results'
    for f in sorted(results.rglob('*.npz')):
        name=f.relative_to(results).with_suffix('').as_posix()
        stamp=f.stat().st_mtime_ns
        if name in old and old[name]['stamp']==stamp:
            done.append(old[name])
            continue
        item=dict(name=name,stamp=stamp,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        with np.load(f,allow_pickle=False) as raw:
            if 'case' in raw:
                c=json.loads(str(raw['case']))
                if 'name' in c and c['name']!=f.stem:
                    raise ValueError(f)
                item.update(path=c.get('path',''),group=c.get('group',''),key=c.get('key',''))
            if 'rows' in raw:
                a=raw['rows']
                if not np.isfinite(a).all() or len(a)<1:
                    raise ValueError(f)
                item['ticks']=len(a)-1
            if 'fault' in raw:item['fault']=str(raw['fault'])
        done.append(item)
    counts=Counter(i['name'].split('/')[0].partition('-')[0] for i in done)
    data.update(stage=stage,completed=done,by_series=counts,next_action=next_action,
                update=now.isoformat(),queue=(root/'logs/queue').read_text().splitlines())
    update=progress.with_suffix('.tmp')
    update.write_text(json.dumps(data,indent=1,ensure_ascii=False))
    update.replace(progress)
    print(now.isoformat(), len(done), counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stage')
    p.add_argument('next_action')
    record(**vars(p.parse_args()))
