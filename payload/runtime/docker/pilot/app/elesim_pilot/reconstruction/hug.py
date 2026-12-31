"""Manual or reconstructed upright cylinder -> stationary Sim C-hug.

Only simulation is admitted. This is open-loop trajectory interpolation, not
an averaged neural policy or a claim of measured grasp success.
"""
from pathlib import Path
from .wide_hug import WideCapture, policy_diameter
import hashlib
import json
import subprocess
import numpy as np
from elesim_protocol.hug_linear import TRAVEL_BUDGET_M
from elesim_protocol.scene_artifact import SceneArtifact


def check_stationary_capture(reference, current, center):
    # Bound all projected XY changes by the full 3D change at the target.
    def local(frame):
        return frame[:3,:3].T @ (np.asarray(center)-frame[:3,3])
    shift = np.linalg.norm(local(reference)-local(current))
    if not np.isfinite(shift) or shift > .001:
        raise RuntimeError('Stationary hug exceeded the 1 mm target drift allowance')


def fit_cylinder(vertices):
    p=np.asarray(vertices,float)
    if p.ndim!=2 or p.shape[1]!=3 or not 24<=len(p)<=100000 or not np.isfinite(p).all():
        raise ValueError('Cylinder fitting needs finite reconstructed vertices')
    low,high=np.min(p[:,2]),np.max(p[:,2])
    if not 1.07<=high-low<=1.13 or abs(low)>.015:
        raise ValueError('This model requires an upright 1.1 m cylinder standing on world Z=0')
    # Ignore cap interiors; fit the side surface, never the mock object telemetry.
    side=p[(p[:,2]>low+.01)&(p[:,2]<high-.01)]
    if len(side)<24:
        # OBJ cylinders may have only rim vertices and two cap-centre vertices.
        midpoint=(p[:,:2].min(0)+p[:,:2].max(0))/2
        side=p[np.linalg.norm(p[:,:2]-midpoint,axis=1)>.01]
    if len(side)<24:raise ValueError('Insufficient cylinder side vertices')
    # The condition test measures angular coverage independently of the
    # translation from the observed cylinder to the world origin.
    origin=side[:,:2].mean(axis=0)
    xy=side[:,:2]-origin
    a=np.column_stack((2*xy,np.ones(len(xy))))
    if np.linalg.cond(a)>1e5:raise ValueError('Insufficient cylinder surface coverage')
    cx,cy,k=np.linalg.lstsq(a,np.sum(xy*xy,axis=1),rcond=None)[0]
    radius=np.sqrt(max(0,k+cx*cx+cy*cy));radial=np.linalg.norm(xy-[cx,cy],axis=1)
    residual=float(np.quantile(abs(radial-radius),.95))
    if residual>.002 or policy_diameter(radius*2000) is None:
        raise ValueError('Reconstruction is not a supported 50–200 mm cylinder (2 mm residual / diameter tolerance)')
    angles=np.sort(np.arctan2(xy[:,1]-cy,xy[:,0]-cx));gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
    if 2*np.pi-max(gaps)<np.pi/2:raise ValueError('Cylinder fit needs at least 90 degrees of observed surface')
    return dict(center_world_m=[float(origin[0]+cx),float(origin[1]+cy),float((low+high)/2)],
                diameter_mm=float(radius*2000),height_m=float(high-low),residual_m=residual)


def extract_target(manifest,target_id,expected_revision):
    artifact=SceneArtifact.load(manifest)
    if artifact.revision!=expected_revision:raise ValueError('Reconstruction changed; scan again')
    items=[o for o in artifact.objects if o.object_id==target_id and o.role=='target']
    if len(items)!=1:raise ValueError('Select the reconstructed target object')
    vertices=[list(map(float,line.split()[1:])) for line in items[0].mesh_file.read_text().splitlines() if line.startswith('v ')]
    return fit_cylinder(vertices)


def barycentric(vertices,target):
    v=np.asarray(vertices,float)
    return np.linalg.solve(np.vstack((v.T,np.ones(3))),np.r_[target,1.])


class HugModel:
    def __init__(self,root):
        self.root=Path(root)
        raw=(self.root/'manifest.json').read_bytes()
        self.profile_hash=hashlib.sha256(raw).hexdigest()
        self.meta=json.loads(raw)
        self._wide={}
        m=self.meta
        if m.get('schema')!='elesim-hug-interpolation' or m.get('version')!=1 or m.get('scope')!='sim-experimental':
            raise ValueError('Unsupported hug model')
        self.capture = None
        for name in ("anchors.npz", "kernel.js", "capture.json"):
            if name == "capture.json" and name not in m["files"]:
                continue
            data = (self.root/name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=m['files'][name]:
                raise ValueError('Hug model checksum mismatch')
            if name == 'kernel.js':
                self.kernel = data.decode('utf-8')
            elif name == 'capture.json':
                from .capture import CaptureTable
                self.capture = CaptureTable(json.loads(data), m)
        with np.load(self.root/'anchors.npz',allow_pickle=False) as d:self.paths=d['commands'].copy()
        if self.paths.ndim!=3 or self.paths.shape[0]!=3 or self.paths.shape[2]!=4 or not np.isfinite(self.paths).all():
            raise ValueError('Invalid anchor paths')
        if not np.allclose(self.paths[:,0],m['home'],atol=1e-8):raise ValueError('Anchors do not start at Home')
        if (np.any(self.paths<np.asarray(m['lower'])-1e-7) or np.any(self.paths>np.asarray(m['upper'])+1e-7)
                or np.any(abs(np.diff(self.paths,axis=1))>np.asarray(m['max_step'])+1e-6)):
            raise ValueError('Anchor path exceeds position / slew limits')
        if np.any(abs(np.diff(self.paths[:,:,0],axis=1)).sum(1)>TRAVEL_BUDGET_M+1e-9):
            raise ValueError('Anchor exceeds linear travel budget')

    def validate_robot(self, planning_urdf):
        # The old capture set collides with the upper ZED mount. A new
        # replay must be qualified before accepting its planning model.
        if hashlib.sha256(Path(planning_urdf).read_bytes()).hexdigest()!=self.meta['planning_urdf_sha256']:
            raise ValueError('Hug model does not match the configured arm model')

    def validate_physics(self,profile):
        required=self.meta.get('required_physics')
        if not required or not isinstance(profile,dict) or profile.get('mirroring') is not False:
            raise ValueError('A source-matched physical Sim profile is required')
        def check(wanted,actual):
            return isinstance(actual,dict) and all(
                check(v,actual.get(k)) if isinstance(v,dict) else actual.get(k)==v
                for k,v in wanted.items())
        if profile.get('arm_control_mode') == 'ideal' and self.meta.get('allow_ideal_arm') is True:
            required = dict(required, arm_control_mode='ideal')
        mismatches = [key for key, value in required.items() if not check({key: value}, profile)]
        if mismatches:
            raise ValueError('Sim physics differ from the hug model contract (' +
                             ', '.join(mismatches) + ')')

    def _kernel(self, payload, body):
        code='const INPUT='+json.dumps(payload)+';\n'+self.kernel+body
        try:r=subprocess.run(['node','--max-old-space-size=128'],input=code,text=True,capture_output=True,check=True,timeout=8)
        except FileNotFoundError as exc:raise RuntimeError('Pilot needs Node.js for the bundled exact hug solver') from exc
        return json.loads(r.stdout)

    def table_for(self, d):
        if d == 100:
            return self.capture
        if d not in range(50,201,5):
            raise ValueError('Unsupported cylinder diameter')
        if d not in self._wide:
            self._wide[d] = WideCapture(self, d)
        return self._wide[d]

    def entry_clearance_samples(self, diameter=100):
        """Free disk radii for approach ranking only, in solver millimetres."""
        # Probe beyond the outermost fan so the disks span several nearby
        # policies. Distance to any rigid envelope decreases by at most travel.
        table = self.table_for(diameter)
        points = table.centers + table.vertices.min(axis=1)
        left = float(points[:,0].min())
        y = table.centers[:,1]
        probes = np.array([[left,v] for v in np.arange(y.min()-30, y.max()+35, 5)])
        clearance = self._kernel(dict(points=probes.tolist(),D=diameter), r"""
console.log(JSON.stringify(INPUT.points.map(([x,y])=>{
 const prep=preparationReport({x,y},INPUT.D);
 return Math.min(prep.minimum_gap_mm-prep.required_clearance_mm,
                 ...collisionBodies.map(poly=>diskGap(poly,[-x,y-144.5],INPUT.D/2)-1));
})));
""")
        return probes, np.asarray(clearance, float)

    def capture_solution(self, xy, allowance_mm, *, diagnostic=None, diameter=100, planned_point=None):
        row = self.table_for(diameter).select(xy, allowance_mm, planned_point=planned_point)
        if row is None:
            if diagnostic is not None:
                diagnostic['reason'] = 'outside_capture'
            return None
        # Test the incoming object against the Home/Extend envelope and rigid
        # housing. Closing contacts are evaluated at the policy's nominal pose.
        rejection = self._kernel(dict(xy=list(map(float, xy)), D=diameter, radius=diameter/2+float(allowance_mm),
                                  nominal=row['xy_mm'], q=row['q_deg']), r"""
const [x,y]=INPUT.xy,[u,v]=INPUT.nominal;
const p=collisionGeometry(...INPUT.q);
console.log(JSON.stringify(preparationCollision({x,y},2*INPUT.radius) ? "extend_collision"
  : selfCollision(p) ? "self_collision" : objectCollision(p,{x:u,y:v},INPUT.D,-90) ? "object_collision"
  : collisionBodies.every(poly=>diskGap(poly,[-x,y-144.5],INPUT.radius)>1) ? null : "housing_collision"));
""")
        if rejection and diagnostic is not None:
            diagnostic.update(reason=rejection, rejected_point=row['point'],
                              capture_margin_mm=row['capture_margin_mm'])
        return row if rejection is None else None

    def solve_many(self,points):
        points=np.asarray(points,float)
        if points.ndim!=2 or points.shape[1]!=2 or not 1<=len(points)<=4096 or not np.isfinite(points).all():
            raise ValueError('Invalid solver point batch')
        m=self.meta
        rows=self._kernel(dict(points=points.tolist(),diameter=m['diameter_mm'],mu=m['mu_max'],
            seeds=[dict(q4=c['q_deg'][1],kind=c['feature'],branch=c['root']) for c in m['anchors']],
            vertices=[c['q_deg'] for c in m['anchors']]),r'''
const out=[],D=INPUT.diameter,roll=-90;
const [a,b,d]=INPUT.vertices,ux=b[0]-a[0],uy=b[1]-a[1],vx=d[0]-a[0],vy=d[1]-a[1];
const det=ux*vy-uy*vx;
for(const [x,y] of INPUT.points){let best=null;
 if(x<=0&&y>=0&&Math.hypot(x,y)<=500)for(const seed of INPUT.seeds){
 const h=inverseContactPose(x,y,D,roll,seed);if(!h||h.q3>=0||h.q4>=0)continue;
 const c=h.c;if(c.mu>INPUT.mu||(best&&c.mu>=best.mu_min))continue;
 const px=h.q3-a[0],py=h.q4-a[1];
 const wb=(px*vy-py*vx)/det,wc=(ux*py-uy*px)/det;
 if(Math.min(1-wb-wc,wb,wc)<-1e-9)continue;
 const p=collisionGeometry(h.q3,h.q4);
 if(selfCollision(p)||objectCollision(p,c,D,roll)||preparationReport(c,D).blocked)continue;
 const row={q_deg:[h.q3,h.q4],xy_mm:[x,y],mu_min:c.mu,feature:c.kind,root:c.branch};
 if(!best||c.mu<best.mu_min)best=row;
 }out.push(best);
}console.log(JSON.stringify(out));
''')
        vertices=[c['q_deg'] for c in m['anchors']];out=[]
        for row in rows:
            if row is None:out.append(None);continue
            w=barycentric(vertices,row['q_deg'])
            if min(w)<-1e-9 or max(w)>1+1e-9:out.append(None);continue
            w=np.maximum(w,0);w/=w.sum();out.append(dict(row,weights=w.tolist()))
        return out

    def sample_triangle(self,resolution=20):
        if not 2<=resolution<=64:raise ValueError('invalid triangle sampling budget')
        v=np.asarray([c['q_deg'] for c in self.meta['anchors']]);points=[]
        for i in range(resolution+1):
            for j in range(resolution+1-i):points.append((np.array([i,j,resolution-i-j])/resolution)@v)
        rows=self._kernel(dict(points=np.asarray(points).tolist(),D=self.meta['diameter_mm'],mu=self.meta['mu_max']),r'''
const out=[];for(const q of INPUT.points){const m=model(...q,INPUT.D,-90),p=collisionGeometry(...q);
 if(selfCollision(p))continue;
 for(const c of m.candidates){if(c.x>0||c.y<0||!Number.isFinite(c.mu)||c.mu>INPUT.mu||objectCollision(p,c,INPUT.D,-90)||preparationReport(c,INPUT.D).blocked)continue;
 out.push({q_deg:q,xy_mm:[c.x,c.y],mu_min:c.mu,feature:c.kind,root:c.branch});}}
 console.log(JSON.stringify(out));
''')
        return rows

    def commands(self,row):
        if 'commands_sha256' in row:
            return self.table_for(row['diameter_mm']).commands(row)
        if row.get('diameter_mm',100)!=100:
            raise ValueError('Missing wide hug path binding')
        commands=np.tensordot(row['weights'],self.paths,axes=1)
        ticks=round(self.meta['episode_s']/self.meta['dt_s'])+1
        if len(commands)>ticks:raise ValueError('Anchor path exceeds episode budget')
        return np.concatenate((commands,np.repeat(commands[-1:],ticks-len(commands),axis=0)))

    def resolve(self,xy,*,diameter_mm=100.,allowance_mm=0.):
        d=policy_diameter(diameter_mm)
        if d is None:
            raise ValueError('Diameter outside supported cylinder layers')
        if d!=100:
            row=self.capture_solution(xy,allowance_mm,diameter=d)
            if row is None:
                raise ValueError('No measured capture region covers this cylinder and uncertainty')
            return self.commands(row),dict(row,duration_s=self.meta['episode_s'],scope=self.meta['scope'],
                                           physical_success_verified=False)
        row=self.solve_many([xy])[0]
        if row is None:raise ValueError('Cylinder lies outside the supported C-hug triangle')
        return self.commands(row),dict(row,duration_s=self.meta['episode_s'],scope=self.meta['scope'],physical_success_verified=False)


DEMO_PRESET = "oct27-wrap-100"


# The frozen interpolation manifest is shared by Robot and all diameter layers.
# Admit the *stationary* #179 servo path separately, without changing the
# physics contract for mobile interpolation, other points or older Sim builds.
# Sim hashes the complete mounted 10 ms × 4 profile (including the normal XM540
# gains, current and rate limits, step_ticks_v1 and the coupled transmission).
D100_179_PHYSICS_SHA256 = '1dd74d8146466257f43add6820bc0f6f56bcb065bbbe01bc0e09ae609fb1b34c'


# Separate approval for the upper assembly. Never admit this replay through
# validate_robot(), which also protects physical and mobile interpolation.
UPPER_179_PLANNING = 'a09a28b1349516f82f88bfdce921c7e9518b992ba4305e9a519517900e0dd567'
UPPER_179_PHYSICS = '94b98818d73b95ad528122d8e9a74bad7c743bf1c13335d6d2fc45b90f181f5b'
UPPER_179_COMMANDS = '5668339eb1e5019f029a8df99179e58ec16d729f243e3275a796ebc7189d3322'
UPPER_179_SAMPLES = 2206


def upper_179_commands(root):
    with np.load(Path(root) / 'upper-179.npz', allow_pickle=False) as archive:
        path = archive['commands'].astype('<f8')
    if (path.shape != (UPPER_179_SAMPLES, 4) or not np.isfinite(path).all()
            or hashlib.sha256(path.tobytes()).hexdigest() != UPPER_179_COMMANDS):
        raise ValueError('Invalid upper-mount D100 #179 trajectory')
    return path


def _validate_d100_179_physics(profile, *, upper=False):
    if not isinstance(profile, dict) or profile.get('mirroring') is not False:
        raise ValueError('A source-matched physical Sim profile is required')
    data = {k: v for k, v in profile.items() if k not in ('mirroring', 'sha256')}
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    expected = UPPER_179_PHYSICS if upper else D100_179_PHYSICS_SHA256
    if digest != expected or profile.get('sha256') != digest:
        raise ValueError('Sim physics differ from D100 #179 (mounted normal XM540 step goals required)')


def _d100_179_commands(model, xy, allowance, *, upper=False):
    from ..robot_hug import bind_robot_d100, robot_d100_commands

    bind_robot_d100(model)
    # Use the same winner as Robot. Forcing planned_point=179 here could mask
    # another command with a larger measured margin in an overlapping fan.
    row = model.capture_solution(xy, allowance, diameter=100)
    if row is None or row['point'] != 179:
        raise ValueError('XM540 Sim Hug requires a D100 target selecting capture point 179')
    path = upper_179_commands(model.root) if upper else robot_d100_commands(model, row)
    if (np.any(abs(np.diff(path, axis=0)) > np.asarray(model.meta['max_step']) + 1e-7)
            or abs(np.diff(path[:, 0])).sum() > TRAVEL_BUDGET_M + 1e-9):
        raise ValueError('Invalid D100 #179 step or linear travel')
    return path, dict(row, duration_s=(len(path)-1)*model.meta['dt_s'], scope=model.meta['scope'],
                      physical_success_verified=False)


def prepare_stationary_hug(executor, model_root, base, fit, validate_scene, *, execute=False):
    """Resolve one upright cylinder with the same policy and checks for both input sources."""
    from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf, base_world_transform_from_context

    model = HugModel(model_root)
    planning = executor.model_dir / 'arm.urdf'
    profile = executor.connection.trajectory_telemetry.get('physics_profile')
    servo = isinstance(profile, dict) and 'arm_transmission' in profile
    upper = servo and hashlib.sha256(planning.read_bytes()).hexdigest() == UPPER_179_PLANNING
    if not upper:
        model.validate_robot(planning)

    def validate_physics(value):
        if servo:
            _validate_d100_179_physics(value, upper=upper)
        else:
            model.validate_physics(value)

    validate_physics(profile)
    host = executor._feedback(plan_kind="reconstructed-hug")
    context = executor._context(host)
    origin, rotation = _forward_link_tf(context, [0., 0., 0., 0.])['node0']
    if servo:
        # Use Robot's absolute mounted-frame test for the shared servo path.
        # The separate drift guard still binds motion to the measured start.
        from ..robot_hug import require_frame
        require_frame(base)
    elif not np.allclose(rotation[:,2], [0.,0.,1.], atol=.01):
        raise RuntimeError('Hug requires a level arm base')
    # Stationary capture has no walking or arrival budget. Reserve
    # a millimetre for base drift and monitor it in the original mesh frame.
    local = np.asarray(rotation).T @ (np.asarray(fit['center_world_m'])-origin)
    xy = [-local[1]*1000., local[0]*1000.+144.5]
    allowance = 1. + fit['residual_m']*1000
    if servo and (not np.isclose(fit['diameter_mm'], 100., atol=1e-8, rtol=0)
                  or abs(fit['center_world_m'][2] - model.meta['height_m'] / 2) > .015):
        raise ValueError('XM540 Sim Hug requires an upright D100 cylinder on the floor')

    def solve():
        if servo:
            commands, report = _d100_179_commands(model, xy, allowance, upper=upper)
        else:
            commands, report = model.resolve(xy, diameter_mm=fit['diameter_mm'], allowance_mm=allowance)
        # Both policies use float32 training limits. Apply the anchor loader's
        # roundoff bound before strict admission.
        low, high = list(model.meta['lower']), list(model.meta['upper'])
        if upper:
            low[1], high[1] = -np.pi, np.pi
        bounded = np.clip(commands, low, high)
        if np.any(np.abs(bounded - commands) > 1e-7):
            raise ValueError('Hug policy exceeds its joint limits')
        if servo or 'commands_sha256' in report:
            report['execution_sha256'] = hashlib.sha256(bounded.astype('<f8').tobytes()).hexdigest()
        return bounded, report

    check_drift = servo

    def unchanged():
        if check_drift:
            feedback = executor._feedback(plan_kind='reconstructed-hug')
            current_base = base_world_transform_from_context(executor._context(feedback))
            if servo:
                require_frame(current_base)
                # The original point must still cover the target after measured
                # base motion. Never blend or change commands after preparation.
                center = np.asarray(fit['center_world_m'])
                now = current_base[:3, :3].T @ (center - current_base[:3, 3])
                then = base[:3, :3].T @ (center - base[:3, 3])
                delta = rotation.T @ base[:3, :3] @ (now - then)
                moved = xy + 1000 * np.array([-delta[1], delta[0]])
                if model.capture.select(moved, allowance, planned_point=179) is None:
                    raise RuntimeError('Sim Hug left D100 capture region 179')
            else:
                check_stationary_capture(base, current_base, fit['center_world_m'])
        validate_physics(executor.connection.trajectory_telemetry.get('physics_profile'))
        validate_scene()

    if execute and servo:
        return executor.start_sim_hug(lambda: solve()[0], model.meta['dt_s'],
                                      fit['center_world_m'], base, unchanged, fit['diameter_mm'])
    commands, report = solve()
    check_drift = servo or 'commands_sha256' in report
    prepared = executor.prepare_hug_trajectory(
        commands, model.meta['dt_s'], fit['center_world_m'], unchanged,
        diameter_mm=fit['diameter_mm'])
    return dict(plan_id=prepared['plan_id'], fit=fit, **report)


def start_manual_hug(executor, scan, model_root, target_xyz, diameter_mm, *, robot_plan=False, preset=None):
    """A Robot request only plans. Never reinterpret it as immediate Sim execution."""
    if type(diameter_mm) is not int or diameter_mm not in range(50, 201, 5):
        raise ValueError('Hug requires a diameter of 50–200 mm in 5 mm steps')
    demo = preset == DEMO_PRESET
    if preset is not None and (not demo or diameter_mm != 100 or target_xyz is not None):
        raise ValueError("Invalid fixed D100 Hug request")
    if not demo and (not isinstance(target_xyz, (tuple, list)) or len(target_xyz) != 3
            or any(type(x) not in (int, float) or not np.isfinite(x) for x in target_xyz)):
        raise ValueError('Hug requires three finite world coordinates')
    if type(robot_plan) is not bool:
        raise ValueError("Invalid Hug mode")
    if executor is None or (not robot_plan and scan is None):
        raise RuntimeError('Hug requires a connected Sim')
    if executor.active or executor.status()['phase'] == 'ready':
        raise RuntimeError('Stop the current path before starting Hug')
    state = executor.state
    if not demo and not np.allclose(target_xyz, [state.target_x, state.target_y, state.target_z], atol=1e-7, rtol=0):
        raise RuntimeError('Target XYZ changed. Check the coordinates and retry Hug.')
    if robot_plan and demo:
        return executor.plan_robot_hug(model_root, None, 100, demo=True)
    if robot_plan:
        return executor.plan_robot_hug(model_root, target_xyz, diameter_mm)
    executor.route(plan_kind="reconstructed-hug")
    route = scan.route()
    _, base, sim = scan._checked_feedback()
    epoch = sim.epoch

    def unchanged():
        live = scan.simulation_status()
        if live is None or live.paused or live.epoch != epoch or scan.route() != route:
            raise RuntimeError('Sim changed or paused during Hug')

    if demo:
        return executor.plan_robot_hug(model_root, None, 100, demo=True, validate_scene=unchanged)
    fit = dict(center_world_m=list(target_xyz), diameter_mm=diameter_mm, residual_m=0.)
    prepared = prepare_stationary_hug(executor, model_root, base, fit, unchanged, execute=True)
    if prepared.get('phase') == 'planning':
        return {'plan_id': prepared['plan_id'], 'diameter_mm': diameter_mm}
    try:
        executor.execute_arm_trajectory(prepared['plan_id'])
    except Exception:
        executor.cancel_arm_trajectory()
        raise
    return {'plan_id': prepared['plan_id'], 'diameter_mm': diameter_mm}
