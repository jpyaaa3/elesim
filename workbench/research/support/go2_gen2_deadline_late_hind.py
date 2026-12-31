"""Isolate second hind touchdown assistance from the public mirror contrast."""
from pathlib import Path
from . import go2_gen2_deadline_restart_mirror as previous

d=previous.d
replace=previous.replace
TRIAL="common/workbench/research/experiments/go2_repair_finish.py"

# Same feedback sign, gradual ramp and total per-joint limit as third-foot search.
# Separate state so completing the second contact never enables third-foot floor_return.
HELPER = """
        if (self.leg in (2,3) and self.done == [self.leg ^ 1]
                and self.step >= self.swing_ticks+2 and s.loads[0,self.leg] < 15.):
            self.second_contact = self.leg
            self.second_force = min(12., getattr(self, 'second_force', 0.)+2.)
        elif getattr(self, 'second_force', 0.) > 0.:
            self.second_force = max(0., self.second_force-2.)
        if getattr(self, 'second_force', 0.) > 0.:
            force = np.zeros((4,3))
            force[self.second_contact,2] = -self.second_force
            delta = _reaction_torque(joints, s.rot[0].apply(force))/self.kp
            goal = goal+np.clip(delta,-.035,.035)
"""


def bind(base,sid):
    label,files=previous.bind(base,sid)
    root=base/'v2-scholar1235'/f'dr{226100+sid}'
    meta=d.metadata(root,d.spec(f'{sid}h0'))
    d.require(d.pin(root/TRIAL)==meta['files'][TRIAL],'different touchdown source')
    original=(root/TRIAL).read_text()
    marker='        # Ramp in support while the third foot is searching.'
    files['trial.py']=replace(original,marker,HELPER+marker)
    files['rail_capture.py']=files['rail_capture.py'].replace(previous.TRIAL,TRIAL).replace('teacher1247','teacher1248').replace('v2-mirror1247','v2-hind1248')
    driver='go2_gen2_deadline_teacher_bench.py'
    files[driver]=files[driver].replace('teacher1247','teacher1248')
    d.require(previous.TRIAL not in files['rail_capture.py'] and files['rail_capture.py'].count(TRIAL)==2,
              'expected exactly one alternate source')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-hind1248{sid}',files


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
