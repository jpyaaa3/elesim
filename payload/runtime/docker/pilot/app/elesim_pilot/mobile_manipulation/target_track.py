"""Observed-only upright-cylinder estimates with conservative association bounds."""
import numpy as np
from scipy.optimize import least_squares
from .contracts import TargetEstimate
from ..reconstruction.wide_hug import policy_diameter


def fit_observed_cylinder(points,*,minimum_arc_rad=np.pi/3):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not 60<=len(p)<=100000 or not np.isfinite(p).all():
        raise ValueError('insufficient finite target depth')
    if len(p)>6000:p=p[np.linspace(0,len(p)-1,6000,dtype=int)]
    z=float(np.median(p[:,2]));xy=p[:,:2]
    a=np.column_stack((2*xy,np.ones(len(xy))))
    if np.linalg.cond(a)>1e6:raise ValueError('target circle is poorly constrained')
    cx,cy,k=np.linalg.lstsq(a,np.sum(xy*xy,axis=1),rcond=None)[0]
    radius=np.sqrt(max(0,k+cx*cx+cy*cy))
    if not .02<radius<.105:raise ValueError('target diameter unsupported')
    def residual(v):
        center=np.array(v[:2])+(p[:,2:3]-z)*np.array(v[2:4])
        return np.linalg.norm(xy-center,axis=1)-v[4]
    fit=least_squares(residual,[cx,cy,0,0,radius],loss='soft_l1',f_scale=.002,
        bounds=([cx-.05,cy-.05,-.087,-.087,.02],[cx+.05,cy+.05,.087,.087,.105]),max_nfev=80)
    cx,cy,tx,ty,r=fit.x
    error=abs(residual(fit.x));angles=np.sort(np.arctan2(p[:,1]-cy,p[:,0]-cx))
    coverage=2*np.pi-max(np.diff(np.r_[angles,angles[0]+2*np.pi]))
    if not fit.success or coverage<minimum_arc_rad or np.quantile(error,.95)>.004:
        raise ValueError('target surface coverage / fit residual inadequate')
    axis=np.array([tx,ty,1.]);axis/=np.linalg.norm(axis)
    if np.linalg.norm(axis[:2])>np.sin(np.deg2rad(5)):raise ValueError('target cylinder tilted beyond profile')
    return np.array([cx,cy,z]),axis,float(2*r),float(np.quantile(error,.95)),float(coverage)


class TargetTrack:
    def __init__(self,target_id='target',minimum_error=.003):
        self.target_id=target_id;self.minimum_error=minimum_error;self.estimate=None
        self.reused_views=False

    def _allowance(self,residual,coverage,pose_error):
        # Limited angular support amplifies depth and camera-pose error.
        return max(self.minimum_error,(residual+pose_error)/max(np.sin(min(coverage,np.pi)/2),.25))

    @staticmethod
    def _surface_error(points,origin,axis,diameter):
        centers=origin[:2]+(points[:,2:3]-origin[2])*axis[:2]/axis[2]
        radial=np.linalg.norm(points[:,:2]-centers,axis=1)
        return np.quantile(abs(radial-diameter/2),.95)

    def fit(self, points):
        cached = getattr(self, '_last_fit', None)
        if cached is None or not np.array_equal(cached[0], points):
            self._last_fit = (np.array(points, copy=True), fit_observed_cylinder(points))
        return self._last_fit[1]

    def update(self,points,*,stamp,source,pose_error=.003,reuse_previous=False):
        points=np.asarray(points,float)
        fit = self.fit(points)
        origin,axis,diameter,residual,coverage=fit
        error=self._allowance(residual,coverage,pose_error)
        old=self.estimate
        self.reused_views=False
        if old is not None:
            if tuple(source)!=old.source:raise RuntimeError('target source/calibration changed')
            if stamp<=old.stamp:raise RuntimeError('replayed target observation')
            previous=old.at_height(origin[2])
            if np.linalg.norm(origin-previous)>.04+old.error_m:
                raise RuntimeError('target identity / stationary-object assumption changed')
            expected = None
            if reuse_previous and old.error_m <= .012:
                expected = policy_diameter(old.diameter*1000)
                if expected is None or policy_diameter(diameter*1000) != expected:
                    raise RuntimeError('target diameter layer changed after parking; scan again')
            # A fresh, independent sighting must agree with the old cylinder
            # before its wider coverage can contribute to the current fit.
            if (reuse_previous and old.error_m<=.012
                    and abs(diameter-old.diameter)<=.002
                    and np.linalg.norm(origin-previous)<=min(old.error_m,error)):
                fused=self._refit(old.observed,points,pose_error,error)
                if fused is not None and policy_diameter(fused[2]*1000) == expected:
                    origin,axis,diameter,error,points=fused
                    self.reused_views=True
        self.estimate=TargetEstimate(self.target_id,origin,axis,diameter,error,float(stamp),
            1 if old is None else old.revision+1,tuple(source),points)
        return self.estimate

    def _refit(self,previous,current,pose_error,fresh_error):
        count=min(len(previous),len(current),3000)
        old=previous[np.linspace(0,len(previous)-1,count,dtype=int)]
        new=current[np.linspace(0,len(current)-1,count,dtype=int)]
        points=np.concatenate((old,new))
        try:origin,axis,diameter,residual,coverage=fit_observed_cylinder(points)
        except ValueError:return None
        # Guard both input clouds separately so density cannot hide a mismatch.
        errors=[self._surface_error(cloud,origin,axis,diameter) for cloud in (previous,current)]
        if max(errors)>.004:return None
        error=self._allowance(max(residual,*errors),coverage,pose_error)
        if error>=fresh_error:return None
        return origin,axis,diameter,error,points
    def error_after_motion(self,distance,rotation,settings):
        if self.estimate is None:raise RuntimeError('no target estimate')
        return self.estimate.error_m+abs(distance)*settings.drift_per_m+abs(rotation)*settings.drift_per_rad
