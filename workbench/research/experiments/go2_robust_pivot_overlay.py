"""Build an isolated D100 observer from the recorded installation source copy.

Neither motion authorization nor any Pilot code is replaced. The optional
Home factory is selected only behind the existing Sim assembly checks.
The side-channel measurements never enter a walking policy.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
from pathlib import Path
import struct
import subprocess
from uuid import UUID

import numpy as np

if __package__:
    from . import go2_repair_pivot_overlay as original
    from .go2_robust_pivot_trials import check_tags
else:
    import go2_repair_pivot_overlay as original
    from go2_robust_pivot_trials import check_tags


INSTALLED='92357487c3c028b6408d8cbf422f8efcc2be367fae6806376da26aa6024f3540'
PRIOR='90345d01aabd63e552a7877452033904986c99ba2dca7eb97b27c2aa987cee8b'
SOURCES=('go2_robust_pivot','go2_robust_pivot_overlay','go2_robust_pivot_trials',
         'go2_repair_pivot','go2_repair_pivot_control','go2_repair_pivot_residual',
         'go2_repair_pivot_cancel','go2_repair_pivot_overlay','go2_compound_finish','go2_repair_finish')
POSE_FORMAT='D100-links-xyz-wxyz-pre-step-v1'
POSE_HEADER=struct.Struct('<IIBB')  # controller tick, scene step, cylinder visible, scalar bytes
CYLINDER='cylinder_100mm'


def pose_sample(robot,scene,tick):
    """Read the full floating assembly and the dynamic target at the same boundary."""
    obj=scene.mock_object_entities[CYLINDER]
    arrays=(robot.get_links_pos(),robot.get_links_quat(),obj.get_pos(),obj.get_quat())
    if hasattr(arrays[0],'detach'):
        # Genesis uses torch in the pinned Sim. Collect all four device arrays
        # before the one host transfer. No camera calls or stepping here.
        import torch
        values=torch.cat([a.detach().reshape(-1) for a in arrays]).cpu().numpy()
    else:
        values=np.concatenate([np.asarray(a).reshape(-1) for a in arrays])
    if (values.size!=7*(len(robot.links)+1) or values.dtype.kind!='f'
            or values.itemsize not in (4,8)):
        raise ValueError('unexpected D100 assembly pose layout')
    active=scene._render_mock_snapshot.get('asset_id')==CYLINDER
    header=POSE_HEADER.pack(tick,int(scene.sim_step_count),int(active),values.itemsize)
    raw=values.astype(values.dtype.newbyteorder('<'),copy=False).tobytes()
    return base64.b64encode(header+raw).decode('ascii')


def transform(text):
    """Replace only the two imports and the observer arguments verified by AST."""
    tree=ast.parse(text)
    lines=text.splitlines(keepends=True)
    replaced=set()
    changes={
        'from go2_repair_pivot_control import automatic_pivot as HomeGait':
            'from go2_robust_pivot import automatic_pivot as HomeGait',
        'from go2_repair_pivot_overlay import observe_d100':
            'from go2_robust_pivot_overlay import observe_d100',
        'observe_d100(a.sim_scene.go2, a.go2_locomotion_config.home_gait_enabled)':
            'observe_d100(a)',
    }
    for node in ast.walk(tree):
        if not isinstance(node,(ast.ImportFrom,ast.Expr)):
            continue
        old=ast.unparse(node)
        if old not in changes:
            continue
        if old in replaced or lines[node.lineno-1].strip()!=old:
            raise ValueError('unexpected diagnostic overlay form')
        lines[node.lineno-1]=' '*node.col_offset+changes[old]+'\n'
        replaced.add(old)
    if replaced!=changes.keys():
        raise ValueError('missing automatic pivot gate or trace')
    overlay=''.join(lines)
    compile(overlay,'<D100-study>', 'exec')
    return overlay


def build(source,dest):
    from hashlib import sha256
    if original.sha(source)!=INSTALLED or source.resolve()==dest.resolve() or dest.exists():
        raise ValueError('require a pinned source copy and a fresh output path')
    observation=original.transform(source.read_text())
    if sha256(observation.encode()).hexdigest()!=PRIOR:
        raise ValueError('the original diagnostic gate changed')
    with dest.open('x') as f:
        f.write(transform(observation))
    return dict(installed=INSTALLED,observer=PRIOR,result=original.sha(dest))


def heading(q):
    w,x,y,z=np.asarray(q,dtype=float).reshape(4)
    if not abs(np.linalg.norm([w,x,y,z])-1.)<1.e-4:
        raise ValueError('invalid observed orientation')
    return float(np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z)))


def visible_gpu():
    """One existing Sim reservation. Never select or reconfigure a GPU."""
    output=subprocess.run(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],
                          check=True,capture_output=True,timeout=10,text=True)
    value,=output.stdout.strip().splitlines()
    return 'GPU-'+str(UUID(value.removeprefix('GPU-')))


class Trace(original.Trace):
    def __init__(self,app):
        self.app=app
        self.previous_step=None
        self.clock_reset=False
        self.pins=json.loads(Path('/trial/d100/evidence.json').read_text())
        check_tags(self.pins)
        enabled=bool(app.go2_locomotion_config.home_gait_enabled)
        if (self.pins['case_id']!='G-D100-installed'
                or self.pins['role']!=('candidate' if enabled else 'off')
                or not app.rgbd_boot_id or abs(float(app.params.dt)-.01)>1.e-9 or app.params.substeps!=4):
            raise ValueError('wrong automatic test owner, boot or physics')
        super().__init__(app.sim_scene.go2,enabled)

    def remember_contacts(self):
        step=int(self.app.sim_scene.sim_step_count)
        self.clock_reset=step==0 and self.previous_step is not None
        if self.clock_reset:
            self.contact_history.clear()
        self.previous_step=step
        super().remember_contacts()

    def emit(self,row):
        if 'setup' in row:
            files=[Path(__file__).with_name(module+'.py') for module in SOURCES]
            files.extend(Path('/trial/d100')/name for name in ('pivot_015_short.npz','evidence.json'))
            row['setup']['sha'].update({p.name:original.sha(p) for p in files})
            self.pose_links=[link.name for link in self.go2._entity.links]
            row['setup'].update(self.pins,seed=int(self.engine.seed),sim_boot_id=self.app.rgbd_boot_id,
                                gpu_uuid=visible_gpu(),pose_format=POSE_FORMAT,links=self.pose_links,
                                pose_object=CYLINDER)
        else:
            # The observer runs after the motor write, before scene.step. The
            # solver clock can pause while Home owns the legs; read Sim time.
            scene=self.app.sim_scene
            if self.clock_reset and self.pose_links!=[link.name for link in self.robot.links]:
                raise ValueError('D100 link order changed on reset')
            row.update(sim_time_s=scene.sim_time_s(float(self.app.params.dt)),
                       pose_sample=pose_sample(self.robot,scene,row['tick']),
                       scene_reset=self.clock_reset,base_yaw_rad=heading(original.vector(self.robot.get_quat())),
                       leg_target=np.asarray(original.vector(self.previous),dtype=float).reshape(12).tolist())
        super().emit(row)


def observe_d100(app):
    app.sim_scene.go2._d100_trace=Trace(app)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(build(args.runtime,args.output)))
