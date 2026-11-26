"""Fast measured-surface view ranking for the general reconstruction scan."""
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .base_planner import FloorObservationRequired, body_frame
from .contracts import angle


def _frustum(probes, poses, intrinsics):
    local = np.einsum('vpi,vij->vpj', probes-poses[:,None,:3,3], poses[:,:3,:3])
    fx,fy,cx,cy,width,height = intrinsics
    z = local[:,:,2]
    uv = local[:,:,:2]/np.maximum(z[:,:,None],1e-9)*[fx,fy]+[cx,cy]
    return (z>.16) & (z<.95) & np.all((uv>=[12,12]) & (uv<[width-12,height-12]), axis=2)


def _directions(probes, poses):
    rays = poses[:,None,:3,3]-probes
    return rays/np.maximum(np.linalg.norm(rays,axis=2,keepdims=True),1e-9)

def _edge_room(probes,poses,intrinsics):
    local=np.einsum('vpi,vij->vpj',probes[[0,-1]]-poses[:,None,:3,3],poses[:,:3,:3])
    fx,fy,cx,cy,width,height=intrinsics
    uv=(local[:,:,:2]/np.maximum(local[:,:,2:],1e-9)*[fx,fy]+[cx,cy])/[width,height]
    outward=uv-uv[:,::-1]
    outward/=np.maximum(np.linalg.norm(outward,axis=2,keepdims=True),1e-9)
    advance=np.full_like(outward,np.inf)
    np.divide(np.where(outward>0,1-uv,-uv),outward,out=advance,where=abs(outward)>1e-9)
    return np.clip(advance.min(axis=2),0,.5)


def _body_offsets(current, center):
    yield np.zeros(3)
    radial = center[:2]-current[:2]
    distance = np.linalg.norm(radial)
    if distance<.1:
        return
    toward = radial/distance
    side = np.array([-toward[1],toward[0]])
    for lateral,forward in ((-.22,.10),(.22,.10),(-.16,0.),(.16,0.),
                            (-.16,.18),(.16,.18),(0.,.12),(0.,.20)):
        step = toward*forward+side*lateral
        bearing = radial-step
        yaw = angle(np.arctan2(bearing[1],bearing[0])-current[2])
        yield np.r_[step,np.clip(yaw,-.32,.32)]


def choose_survey_view(planner, observed, accepted, *, cancelled, base_motion=True):
    p = planner.ports
    snapshot = p.feedback.snapshot(p.route()[:2])
    mount = planner.update_base(snapshot)
    current, q0 = snapshot['pose'], snapshot['joint']['q']
    lo,hi = np.percentile(observed,[2,98],axis=0)
    center = (lo+hi)/2
    # Split the observed surface by height, so a dense front-facing patch
    # cannot drown out low/high edges. Points are real measurements.
    offsets = np.linalg.norm(observed[:,:2]-center[:2],axis=1)
    ids = [np.argmin(abs(observed[:,2]-z)+.12*offsets) for z in np.linspace(lo[2],hi[2],9)]
    probes = observed[ids]
    accepted = np.asarray(accepted)
    old_directions = _directions(probes,accepted)
    old_visibility = _frustum(probes,accepted,planner.intrinsics)
    frames = getattr(planner,'frames',())
    if len(frames)==len(accepted):
        old_visibility &= np.array([cKDTree(points).query(probes)[0]<=.015 for points,_ in frames])
    seen_room=np.max(_edge_room(probes,accepted,planner.intrinsics)*old_visibility[:,[0,-1]],axis=0)
    current_camera = planner.model.camera_pose(q0)
    poses_local = np.concatenate(((np.linalg.inv(mount)@current_camera)[None],planner.local_poses))
    q = np.vstack((q0,planner.q))
    rates = planner.mobility.rates
    ranked = []
    directions = accepted[:, :3, 3]-center
    bearings = np.arctan2(directions[:,1], directions[:,0])
    span = 2*np.pi-np.diff(np.r_[np.sort(bearings),np.min(bearings)+2*np.pi]).max()
    explore = getattr(planner, 'low_surface_gain', False) and span < np.pi
    diagnostics = dict(azimuth_span_deg=float(np.rad2deg(span)), explore=bool(explore),
                       footprint_rejections=0, groups={})
    for name in ('fixed','left','right'):
        diagnostics['groups'][name] = dict(sampled=0, framed=0, shortlisted=0, checked=0, certified=0, rejection_reasons={})
    for delta in (_body_offsets(current,center) if base_motion else [np.zeros(3)]):
        if cancelled():
            raise InterruptedError('mobile survey cancelled')
        body = current+delta
        moving = bool(np.any(delta))
        cross = (center[0]-current[0])*delta[1]-(center[1]-current[1])*delta[0]
        group = ('left' if cross>=0 else 'right') if moving else 'fixed'
        counts = diagnostics['groups'][group]
        if moving and not p.grid.footprint_free(body,p.footprint):
            diagnostics['footprint_rejections'] += 1
            continue
        base_model = body_frame(body,snapshot['base']['pos'][2],snapshot['base']['rpy'][:2])@p.arm_in_body
        poses = base_model[None]@poses_local
        joints = q
        if explore and moving:
            low, high = planner.operating_bounds.T
            free = high-low > 1e-9
            seed = np.clip(q0,low,high)
            def aim(values):
                candidate = seed.copy()
                candidate[free] = values
                cam = planner.camera_at(body,candidate,snapshot)
                ray = center-cam[:3,3]
                return cam[:3,2]-ray/max(np.linalg.norm(ray),1e-9)
            if free.any():
                seed[free] = least_squares(aim,seed[free],bounds=(low[free],high[free]),max_nfev=16).x
            joints = np.vstack((q,seed))
            poses = np.concatenate((poses,planner.camera_at(body,seed,snapshot)[None]))
        visible = _frustum(probes,poses,planner.intrinsics)
        directions = _directions(probes,poses)
        cosine = np.einsum('vpi,api->vap',directions,old_directions)
        nearest = np.where(old_visibility[None],cosine,-1.).max(axis=1)
        gains = np.clip((1-nearest)/(1-np.cos(np.deg2rad(40))),0,1)
        # If a scan is clipped on one vertical end, prefer a frame which
        # leaves room beyond that measured edge in the image.
        room = _edge_room(probes,poses,planner.intrinsics)
        framing = np.mean(np.maximum(room-seen_room,0)*visible[:,[0,-1]],axis=1)
        information = np.mean(gains*visible,axis=1)+.12*framing
        if explore:
            azimuth = np.arctan2(poses[:,1,3]-center[1],poses[:,0,3]-center[0])
            gap = np.abs(angle(azimuth[:,None]-bearings)).min(axis=1)
            information += np.minimum(gap/np.deg2rad(40),1.) * visible.mean(axis=1)
        counts['sampled'] += len(poses)
        counts['framed'] += int(np.sum(visible.sum(axis=1)>=3))
        eligible = (visible.sum(axis=1)>=3) & (information>=.10)
        for prior in [*accepted,*planner.mobility.attempted]:
            same = (np.linalg.norm(poses[:,:3,3]-prior[:3,3],axis=1)<.045) & (
                poses[:,:3,2]@prior[:3,2]>np.cos(np.deg2rad(7)))
            eligible &= ~same
        base_seconds = max(np.linalg.norm(delta[:2])/p.s.base_speed_mps,
                           abs(delta[2])/p.s.yaw_speed_radps)
        # Cheap upper bound. Exact swept contracts run only on the shortlist.
        arm_seconds = np.max(abs(joints-q0)/rates,axis=1)
        score = information/(2.+np.maximum(arm_seconds,base_seconds))
        available = np.flatnonzero(eligible)
        shortlist = available[np.argsort(-score[available])[:(2 if moving else 5)]].tolist()
        if moving and eligible[0] and 0 not in shortlist:
            shortlist.append(0)
        counts['shortlisted'] += len(shortlist)
        for index in shortlist:
            ranked.append((float(score[index]),group,body,joints[index],poses[index],float(information[index])))
    planner.last_search={'policy':'mobile_survey','shortlist':len(ranked),'rejected_paths':0}
    best = None
    started = time.monotonic()
    planner.last_search.update(diagnostics)
    ranked.sort(key=lambda row:-row[0])
    first = [next(i for i,row in enumerate(ranked) if row[1]==group)
             for group in dict.fromkeys(row[1] for row in ranked)]
    order = list(dict.fromkeys(first+list(range(len(ranked)))))[:14]
    for attempt, index in enumerate(order):
        upper,group,body,joints,pose,gain = ranked[index]
        if cancelled():
            raise InterruptedError('mobile survey cancelled')
        if attempt>=len(first) and (time.monotonic()-started>4. or (best is not None and upper<=best['score'])):
            break
        diagnostics['groups'][group]['checked'] += 1
        try:
            motion = planner.motion(body,joints,snapshot,cancelled=cancelled,direct_only=True)
        except FloorObservationRequired:
            motion = None
        if motion is None:
            reasons = diagnostics['groups'][group]['rejection_reasons']
            reason = getattr(planner,'last_motion_rejection',None) or 'floor_observation_required'
            reasons[reason] = reasons.get(reason,0)+1
            planner.last_search['rejected_paths'] += 1
            continue
        diagnostics['groups'][group]['certified'] += 1
        score = gain/(2.+motion.travel_s)
        if best is None or score>best['score']:
            best = dict(q=joints.copy(),base_pose=body.copy(),pose=pose.copy(),motion=motion,
                        path_certificate=motion.certificate,policy='mobile_survey',score=score,
                        expected_visibility_gain=gain)
    planner.last_search['reason'] = 'selected' if best else 'no_safe_survey_view'
    return best
