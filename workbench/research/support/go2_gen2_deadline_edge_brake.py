"""Public flat-ground test of a bounded contact correction during CTS braking."""
from pathlib import Path
import numpy as np


def contact(s, offset, deficit):
    """Allocate downward force on the fore edge, through the estimated center."""
    force = np.zeros((4,3))
    a, b = s.feet[0,:2]-s.pos[0]-np.r_[offset,0.]
    edge = b[:2]-a[:2]
    if edge@edge < 1.e-6 or max(a[2], b[2]) >= -.15 or deficit <= 0.:
        return force
    t = -(a[:2]@edge)/(edge@edge)
    if not 0. < t < 1.:
        return force
    line = (1.-t)*a+t*b
    # Stop pushing if the support line is already behind the estimate.
    outward = line[:2]@s.world_velocity[0,:2]
    if outward <= 0. or line[:2]@[-edge[1],edge[0]] <= 0.:
        return force
    weights = np.array([1.-t,t])
    # Horizontal force scales with the missing capture distance. Limit both
    # vertical and tangential increments against the weaker support.
    spare = np.maximum(0.,s.loads[0,:2]-5.)
    depth = -line[2]
    length = np.linalg.norm(line[:2])
    limit = min(spare/weights)
    magnitude = min(.12*limit/depth, .08*limit/length, 20.*9.81*deficit/(depth*length))
    force[:2] = weights[:,None]*line*magnitude
    return force


class EdgeBrake:
    def __init__(self):
        self.rows = []
        self.scale = 0.
        self.monitor = None

    def target(self, k, age, last, u, s, base):
        if k == 0:
            from go2_gen2_support_edges import ForeEdge
            self.monitor = ForeEdge(s.pos[0],s.rpy[0,2],s.feet[0],s.loads[0],
                                    s.world_velocity[0],s.omega[0])
        if age <= 0:
            self.scale = 0.
            self.monitor.previous = None
        if not 0 <= age < 24 or last[0] <= 0 or np.any(u):
            return base
        from go2_repair_finish import LEG_ORDER, _reaction_torque
        yaw = s.rpy[0,2]
        m = self.monitor
        margin = m.observe(k,s.pos[0],yaw,s.feet[0],s.loads[0],s.world_velocity[0])
        c,d = np.cos(yaw-m.yaw),np.sin(yaw-m.yaw)
        offset = np.array([[c,-d],[d,c]])@m.bias
        deficit = 0. if margin is None else -margin
        force = contact(s,offset,deficit)
        torque = _reaction_torque(s.q[0,LEG_ORDER].reshape(4,3),s.rot[0].apply(force)).ravel()
        self.scale = (min(self.scale+.125,(23-age)/8.,1.,.8/max(.8,abs(torque).max()))
                      if torque.any() else 0.)
        delta = np.zeros(12)
        delta[LEG_ORDER] = torque*self.scale/20.
        self.rows.append(np.r_[k,age,deficit,s.loads[0,:2],self.scale,delta])
        return base+delta if delta.any() else base


def overlay(expected, entries, donors):
    if not donors or any(r["scene"] not in donors for r in entries):
        raise ValueError("unexpected public input")
    from ..analysis import go2_gen2_support_edges as edges
    files = expected.copy()
    files[Path(edges.__file__).name] = Path(edges.__file__).read_bytes()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = expected[key].decode()
    for old,new in (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_edge_brake import EdgeBrake
    edge_brake = EdgeBrake()"""),
        ("            demand = 20*(gait.cts[0]-s.q[0])-.5*dq", """            brake_base = gait.cts[0]
            if event_stop and entry is None:
                brake_base = edge_brake.target(k,age,last,u,sensed,brake_base)
            demand = 20*(brake_base-s.q[0])-.5*dq"""),
        ("goal=robust.target(k,sensed,u,gait.cts[0],False,", "goal=robust.target(k,sensed,u,brake_base,False,"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["edge_brake"] = np.asarray(edge_brake.rows).reshape(-1,18)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(old) != 1:
            raise ValueError("unknown brake path")
        text = text.replace(old,new)
    compile(text,key,"exec")
    files[key] = text.encode()
    return files


def worker_sources(template,pins,rows,donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template,pins),rows,donors)


def score(case,z,donors,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["edge_brake"]
    if (case["scene"] not in donors or a.ndim!=2 or a.shape[1]!=18 or not np.isfinite(a).all()
            or np.any(np.diff(a[:,0])<=0) or np.any((a[:,1]<0)|(a[:,1]>=24))
            or np.any(abs(a[:,6:])>.0400001) or np.any(a[a[:,1]==23,6:]!=0)
            or np.any(a[(a[:,2]<=0)|(a[:,3]<=5)|(a[:,4]<=5),6:]!=0)):
        raise ValueError("unverified edge intervention")
    return bare.score(case,z,stand)
