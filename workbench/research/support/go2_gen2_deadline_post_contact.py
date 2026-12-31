"""Reuse the bounded return previously studied on reverse stops for hind-first turns."""
from pathlib import Path
import inspect
from . import go2_gen2_deadline_late_hind as hind
from .go2_gen2_deadline_settle_span import Reach

d=hind.d
TRIAL=hind.TRIAL
APPLY='''
class _ConfirmedSpan:
    def __init__(self):
        self.rule=Reach()

    def apply(self,s,adjust):
        gap=float(np.ptp(s.feet[0,:,2]))
        raw=np.linalg.norm(adjust,axis=1)
        limit=self.rule.limit(float(s.loads[0].min()),gap,raw)
        active=limit<raw
        if not active.any():
            return adjust
        out=adjust.copy()
        out[active]*=(limit[active]/raw[active])[:,None]
        return out

'''
HOOK='''        if (self.guarded and self.phase=='settle' and len(self.done)==4
                and set(self.done[:2])=={2,3} and getattr(self,'floor_return',None) is None):
            self.floor_return=_ConfirmedSpan()
'''


def bind(base,sid):
    label,files=hind.bind(base,sid)
    source=files['trial.py']
    source=hind.replace(source,'class _GroundSpan:',inspect.getsource(Reach)+'\n'+APPLY+'class _GroundSpan:')
    line='        goal = super()._place(s)'
    files['trial.py']=hind.replace(source,line,HOOK+line)
    for key in ('rail_capture.py','go2_gen2_deadline_teacher_bench.py'):
        files[key]=files[key].replace('teacher1248','teacher1249').replace('v2-hind1248','v2-span1249')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-span1249{sid}',files


if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    for sid in (1,2):
        label,files=bind(base,sid)
        folder=base/label
        folder.mkdir()
        for path,body in files.items():
            (folder/path).write_text(body)
        (folder/'files.sha256').write_text(''.join(f'{d.pin(folder/p)}  {p}\n' for p in sorted(files)))
        print(label,d.pin(folder/'files.sha256'))
