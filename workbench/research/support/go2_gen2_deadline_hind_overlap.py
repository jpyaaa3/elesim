"""Preserve an active touchdown preload through the diagonal forefoot pickup."""
from pathlib import Path
from . import go2_gen2_deadline_post_contact as previous

d=previous.d
TRIAL=previous.TRIAL
OVERLAP="""        elif (getattr(self,'second_force',0.) > 0. and len(self.done)==2
                and self.leg in (0,1) and 3-self.leg==self.second_contact
                and self.step < self.swing_ticks//2 and s.loads[0,self.second_contact] < 15.):
            # Only retain existing support until mid-swing. Never increase it here.
            pass
"""


def bind(base,sid):
    _,files=previous.bind(base,sid)
    marker="        elif getattr(self, 'second_force', 0.) > 0.:"
    files['trial.py']=previous.hind.replace(files['trial.py'],marker,OVERLAP+marker)
    for key in ('rail_capture.py','go2_gen2_deadline_teacher_bench.py'):
        files[key]=files[key].replace('teacher1249','teacher1250').replace('v2-span1249','v2-overlap1250')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-overlap1250{sid}',files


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
