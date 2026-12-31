"""Static Home arm support during independent D2 walking. No direct base force."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_gen2_support import StaticSupport
    from .go2_gen2_static import describe
    from .go2_gen2_arm_table import compile_table,joint_series
    from .go2_gen2_moving import passive_effort
else:
    from go2_gen2_support import StaticSupport
    from go2_gen2_static import describe
    from go2_gen2_arm_table import compile_table,joint_series
    from go2_gen2_moving import passive_effort


def local_basis(support, xyz, wxyz, base):
    """At a fixed pose the 14 gravity efforts are linear in body-frame up."""
    rot=Rotation.from_quat(wxyz[:,[1,2,3,0]]).as_matrix()
    origin=xyz[base].astype(float)
    centers=xyz.astype(float)-origin+np.einsum("ijk,ik->ij",rot,support.centers)
    axes=np.einsum("ijk,ik->ij",rot[support.pivots],support.axes)
    total=support.weights.sum(1)
    lever=support.weights@centers-total[:,None]*(xyz[support.pivots]-origin)
    return np.where(np.asarray(support.slides)[:,None],total[:,None]*axes,
                    np.cross(axes,lever))@rot[base]


def body_up(wxyz):
    w,x,y,z=wxyz
    norm=w*w+x*x+y*y+z*z
    if not abs(norm-1.)<1.e-4:
        raise ValueError("invalid base attitude")
    return np.array([2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z])/norm


class WalkSupport:
    def __init__(self,ab,robot,arms,names,mode):
        if mode not in ("restore","gravity") or len(arms)!=14:
            raise ValueError("invalid Home support mode")
        self.ab,self.robot,self.arms,self.mode=ab,robot,arms,mode
        info=describe(robot,ab)
        info["arm_names"]=names
        self.xml=(ab.MODEL/"robot.physics.urdf").read_bytes()
        self.info=info
        support=StaticSupport(self.xml,info)
        self.mass=info["mass"]
        self.limits=support.limits
        xyz=ab.array(robot.get_links_pos()).reshape(-1,3)
        quat=ab.array(robot.get_links_quat()).reshape(-1,4)
        self.basis=local_basis(support,xyz,quat,info["links"].index("base"))
        np.testing.assert_allclose(self.basis@body_up(ab.array(robot.get_quat()).astype(float)),
                                   support.effort(xyz,quat),atol=2.e-6,rtol=0.)
        self.log=[]

    def apply(self,mover,home):
        mover.set_4dof_instant(*home)
        up=body_up(self.ab.array(self.robot.get_quat()).astype(float))
        effort=self.basis@up if self.mode=="gravity" else np.zeros(14)
        if not np.all(abs(effort)<=self.limits):
            raise ValueError("out of bound arm effort")
        self.robot.control_dofs_force(effort,dofs_idx_local=self.arms)
        self.log.append(np.r_[up,effort])

    def export(self):
        return dict(g2_support=np.asarray(self.log),g2_basis=self.basis,g2_mass=self.mass)


class MovingSupport(WalkSupport):
    """Keep the same warm-up, then supply internal efforts for a prescribed path."""
    def __init__(self,ab,robot,arms,names,mode,q,home):
        if mode not in ("gravity","inverse","viscous","friction","carriage","proximal"):
            raise ValueError("invalid motion intervention")
        super().__init__(ab,robot,arms,names,"gravity")
        if not np.array_equal(q[0],home) or not np.array_equal(q[-1],home):
            raise ValueError("motion must start and finish at Home")
        self.commands=np.vstack([q,q[-1],q[-1]])
        self.maps,self.motion=compile_table(self.xml,self.info,self.commands)
        np.testing.assert_allclose(self.maps[0],self.basis,rtol=0.,atol=2.e-5)
        _,self.velocity,_=joint_series(self.commands)
        if mode=="gravity":
            self.motion.fill(0.)
        self.coeffs=np.stack([ab.array(getattr(robot,"get_dofs_"+kind)(
            dofs_idx_local=arms)).reshape(14).astype(float) for kind in ("damping","frictionloss")])
        if not np.all(np.isfinite(self.coeffs)&(self.coeffs>=0)):
            raise ValueError("invalid arm resistance")
        if mode in ("viscous","friction","carriage","proximal"):
            self.motion+=passive_effort(mode,self.velocity,*self.coeffs)
        self.ticks=0

    def step(self,mover,k,target,velocity):
        index=min(k,len(self.commands)-1)
        rate=self.velocity[index,[0,1,2,7]]
        if (k!=self.ticks or not np.array_equal(self.commands[index],target)
                or not np.array_equal(velocity,rate)):
            raise ValueError("unexpected arm request")
        moving=bool(rate.any())
        if moving:
            mover.control_4dof(*target,timed_velocity=velocity)
        else:
            mover.set_4dof_instant(*target)
        if (mover._ideal_step_start is not None)!=moving or mover._stationary_hold:
            raise ValueError("wrong prescribed arm phase")
        up=body_up(self.ab.array(self.robot.get_quat()).astype(float))
        effort=self.maps[index]@up+self.motion[index]
        if not np.all(abs(effort)<=self.limits):
            raise ValueError("out of bound moving arm effort")
        self.robot.control_dofs_force(effort,dofs_idx_local=self.arms)
        self.log.append(np.r_[up,effort])
        self.ticks+=1

    def export(self):
        return dict(**super().export(),g2_passive=self.coeffs)
