"""Feedback-based holonomic base control; no open-loop timed walk fallback."""
import numpy as np
from .contracts import angle

# Leave reserve inside the Sim stance limits of 50 mm and 0.1 rad.
PLANTED_TRIM_DISTANCE = .045
PLANTED_TRIM_YAW = .085
CAMERA_PARK_DISTANCE = .12
CAMERA_PARK_YAW = .26
_WALK_COMMAND_FLOOR = .055
_COAST_HORIZON_S = .30
_OVERLAP_YAW = np.deg2rad(8.)
_OVERLAP_HANDOFF_M = .111


class ParkingMiss(RuntimeError):
    """The body has stopped outside the range of planted adjustment."""


class RestartClearanceMiss(ParkingMiss):
    """The stopped stance cannot resume the old route with braking clearance."""


class BaseExecutor:
    def __init__(self,settings,clock):self.s=settings;self.clock=clock;self.active=False
    def start(self,goal,current_pose,map_revision,*,park=False,camera_alignment=False,turn_path_free=None):
        if self.active:raise RuntimeError('base motion already active')
        self.goal=goal;self.index=1 if len(goal.path)>1 else 0
        self.started=self.clock();self.last_progress=self.started;self.best=float('inf')
        self.deadline = self.started + self.s.base_timeout_s
        self.grasp_turn_admitted = False
        self.overlap_finished = False
        self.grasp_translation_started = None
        self.grasp_last_sim_sample = None
        self.grasp_last_sim_advance = None
        self.grasp_progress_sim = None
        self.settled=None;self.map_revision=map_revision;self.active=True
        self.stage='approach';self.precise=False;self.settle_pose=None
        self.grasp=self.goal.report.get('kind')=='grasp'
        self.parking=park or self.grasp
        self.camera_alignment=camera_alignment and park and self.goal.report.get("kind")=="observation"
        self.coast_reapproached=False
        self.walk_reserve_m=0.
        self.restart_started=None
        self.brake_event=None
        self.repositioned=False
        self.trim_interrupted=False
        direction=self.goal.path[-1,:2]-self.goal.path[max(0,len(self.goal.path)-2),:2]
        length=np.linalg.norm(direction)
        self.approach_axis=direction/length if length>1e-9 else None
        planned_pivot = goal.report.get('grasp_pivot_pose')
        if self.grasp and len(goal.path) == 2 and planned_pivot is not None and turn_path_free is not None:
            planned_pivot = np.asarray(planned_pivot, dtype=float)
            pose = np.asarray(current_pose, dtype=float)
            pivot = np.r_[pose[:2], goal.pose[2]]
            if (planned_pivot.shape == (3,) and np.isfinite(planned_pivot).all()
                    and np.linalg.norm(planned_pivot[:2]-goal.path[0,:2]) < 1e-8
                    and abs(angle(planned_pivot[2]-goal.pose[2])) < 1e-8
                    and np.linalg.norm(goal.pose[:2]-pose[:2]) > self.s.base_position_tolerance_m
                    and abs(angle(pivot[2]-pose[2])) > PLANTED_TRIM_YAW
                    and turn_path_free(pose, pivot) and turn_path_free(pivot, goal.pose)):
                self.grasp_turn_admitted = True
                self.stage = 'turn_before_translation'
        if self.camera_alignment and len(goal.path) == 2 and turn_path_free is not None:
            pose = np.asarray(current_pose, float)
            distance = np.linalg.norm(goal.pose[:2] - pose[:2])
            turn = abs(angle(goal.pose[2] - pose[2]))
            # A staged walk can run out of translation before its capped yaw
            # rate reaches the optical heading. Turn while there is still room.
            if (distance > PLANTED_TRIM_DISTANCE and turn > PLANTED_TRIM_YAW
                    and turn / min(.12, self.s.yaw_speed_radps) > distance / self.s.base_speed_mps):
                pivot = np.r_[pose[:2], goal.pose[2]]
                if turn_path_free(pose, pivot) and turn_path_free(pivot, goal.pose):
                    self.stage = 'turn_before_translation'
    def _close(self,delta,*,precise):
        close=np.linalg.norm(delta[:2])<self.s.base_position_tolerance_m and abs(delta[2])<self.s.base_yaw_tolerance_rad
        if precise and self.grasp:
            combined=np.linalg.norm(delta[:2])+self.goal.report['target_reach_m']*abs(delta[2])
            close=close and combined<=self.s.arrival_error_m
        return close

    def _held_still(self,now,pose,quiet):
        if not quiet:
            self.settled=self.settle_pose=None
            return False
        if (self.settle_pose is None or now<self.settled or np.linalg.norm(pose[:2]-self.settle_pose[:2])>.002
                or abs(angle(pose[2]-self.settle_pose[2]))>np.deg2rad(.25)):
            self.settled=now;self.settle_pose=pose.copy()
        return now-self.settled>=self.s.settle_s

    def step(self,pose,linear_speed,angular_speed,segment_free,*,posture_ready,
             body_velocity=None,measurement_time=None):
        if not self.active:return np.zeros(3),True
        now=self.clock();pose=np.asarray(pose,float)
        settled_at=now if measurement_time is None else float(measurement_time)
        if now>self.deadline:raise RuntimeError('base approach timeout')
        next_pose=self.goal.path[self.index]
        delta=next_pose-pose;delta[2]=angle(delta[2])
        if self.parking and self.index==len(self.goal.path)-1:
            return self._park(now,settled_at,pose,next_pose,delta,linear_speed,angular_speed,
                              segment_free,posture_ready,body_velocity,measurement_time)
        close=self._close(delta,precise=self.precise and self.index==len(self.goal.path)-1)
        if self.stage=='leveling':
            # Zero velocity lets Sim finish landing, then level through leg
            # position control. Do not restart walking during that transition.
            if self._held_still(settled_at,pose,posture_ready and linear_speed<.01 and angular_speed<.05):
                # Leveling may shift the body. Check the settled pose before
                # permitting a new, swept-checked position correction.
                if self._close(delta,precise=True):
                    self.active=False;self.stage='completed';return np.zeros(3),True
                self.stage='approach';self.precise=True
                self.best=float('inf');self.last_progress=now
                self.settled=self.settle_pose=None
            return np.zeros(3),False
        if close:
            if self.index<len(self.goal.path)-1:
                self.index+=1;self.best=float('inf');self.last_progress=now;return np.zeros(3),False
            self.stage='leveling';self.settled=None;self.settle_pose=None
            return np.zeros(3),False
        # A goal already reached needs zero velocity and measured settling,
        # not a submillimetre corrective move into a different grid cell.
        # Every nonzero command still requires a checked swept footprint.
        if not segment_free(pose,next_pose):raise RuntimeError('base path no longer observed free')
        self.settled=None
        distance=np.linalg.norm(delta[:2])+.2*abs(delta[2])
        if distance<self.best-.0002:self.best=distance;self.last_progress=now
        if now-self.last_progress>10.:raise RuntimeError('base made no measured progress')
        c,s=np.cos(pose[2]),np.sin(pose[2]);body=np.array([[c,s],[-s,c]])@delta[:2]
        v=body*.8;norm=np.linalg.norm(v)
        if norm>self.s.base_speed_mps:v*=self.s.base_speed_mps/norm
        return np.r_[v,np.clip(delta[2]*.8,-self.s.yaw_speed_radps,self.s.yaw_speed_radps)],False

    def _park(self,now,settled_at,pose,goal,delta,speed,angular_speed,segment_free,standing,body_velocity,measurement_time):
        stopped=standing and speed<.01 and angular_speed<.05
        distance=np.linalg.norm(delta[:2]);turn=abs(delta[2])
        arrived=self._close(delta,precise=True)
        trim_reachable=distance<=PLANTED_TRIM_DISTANCE and turn<=PLANTED_TRIM_YAW
        if self.goal.report.get('planted_only'):
            if len(self.goal.path) != 2:
                raise RuntimeError('planted camera correction needs one straight segment')
            if self.stage=='stopping_planted_trim' or not trim_reachable or not standing:
                if self.stage!='stopping_planted_trim':
                    self.stage='stopping_planted_trim'
                    self.settled=self.settle_pose=None
                if not segment_free(pose,pose):
                    raise RuntimeError('planted camera stop left observed free floor')
                # A rejected correction needs a stationary measurement for
                # replanning. Requiring level posture here deadlocks when
                # the feet settle on a tilted stance. This never marks arrival.
                if self._held_still(settled_at,pose,speed<.01 and angular_speed<.05):
                    raise ParkingMiss('planted camera correction left standing reach')
                return np.zeros(3),False
            self.stage = 'trim'
            if 'optical_room' in self.goal.report:
                room_m, room_rad, reach = self.goal.report['optical_room']
                arrived = arrived and turn <= room_rad and distance + 2*reach*np.sin(turn/2) <= room_m
        # The short correction is capped at 60 mm/s. Leave it enough room
        # to recover the reach lost during the stand transition.
        brake_radius=.018 if self.repositioned else (.035 if self.grasp else .04)
        c,s=np.cos(pose[2]),np.sin(pose[2])
        world_to_body=np.array([[c,s],[-s,c]])
        can_align_camera = self.camera_alignment and distance<=CAMERA_PARK_DISTANCE and turn<=CAMERA_PARK_YAW
        # A simultaneous grasp approach caps yaw at 0.04 rad/s. When the
        # translation would finish first, align in the observed free space
        # at the start, before the housing gets close to the target.
        if (self.grasp and self.stage == 'approach' and turn > PLANTED_TRIM_YAW
                and turn*min(.055, self.s.base_speed_mps) > distance*min(.04, self.s.yaw_speed_radps)):
            pivot = np.r_[pose[:2], goal[2]]
            if segment_free(pose, pivot) and segment_free(pivot, goal):
                self.stage = 'turn_before_translation'
                self.best = float('inf')
                self.last_progress = now
                return np.zeros(3), False
        if (self.grasp_turn_admitted and not self.overlap_finished
                and self.stage in {'turn_before_translation', 'turn_and_approach'}
                and turn <= _OVERLAP_YAW and distance > _OVERLAP_HANDOFF_M
                and (self.stage == 'turn_and_approach' or turn > PLANTED_TRIM_YAW)):
            travel = distance - _OVERLAP_HANDOFF_M
            join = pose + (travel/distance)*delta
            if segment_free(pose, join) and segment_free(join, goal):
                # Match XY and yaw progress to the same swept segment. A slower
                # axis limits both rates; new feedback reanchors both sweeps.
                duration = max(distance/self.s.base_speed_mps, turn/min(.04, self.s.yaw_speed_radps))
                coast = pose.copy()
                if body_velocity is not None:
                    coast[:2] += _COAST_HORIZON_S*(world_to_body.T @ np.asarray(body_velocity)[:2])
                if np.linalg.norm(coast[:2]-pose[:2]) > .001 and not segment_free(pose, coast):
                    self.brake_event = dict(reason='coast_blocked', distance_m=float(distance),
                                            pose=pose.tolist(), projected_coast=coast.tolist())
                    self.stage = 'braking'
                    self.overlap_finished = True
                else:
                    if self.stage != 'turn_and_approach':
                        self._start_grasp_translation(now)
                        self.stage = 'turn_and_approach'
                        self.best = float('inf')
                    progress_time = (self._grasp_measurement_time(now, measurement_time)
                                     if measurement_time is not None else now)
                    if distance+.2*turn < self.best-.0002:
                        self.best = distance+.2*turn
                        self.grasp_progress_sim = progress_time
                    if progress_time-self.grasp_progress_sim > 10.:
                        raise ParkingMiss('overlapping grasp approach made no measured progress')
                    return np.r_[world_to_body@delta[:2]/duration, delta[2]/duration],False
        if self.stage == 'turn_and_approach':
            # Never resume the shortcut after handing back to the ordinary
            # controller, even if a subsequent footfall increases range.
            self.overlap_finished = True
            self.best = float('inf')
            self.last_progress = now
            self.grasp_progress_sim = None
            self.approach_axis = delta[:2]/distance if distance>1e-9 else None
            self.stage = 'turn_before_translation' if turn > PLANTED_TRIM_YAW else 'approach'
        if self.stage == 'turn_before_translation':
            pivot = np.r_[pose[:2], goal[2]]
            if not segment_free(pose, pivot) or not segment_free(pivot, goal):
                raise RuntimeError('parking turn or following translation no longer observed free')
            if turn > PLANTED_TRIM_YAW:
                if turn < self.best-.001:
                    self.best = turn
                    self.last_progress = now
                if now-self.last_progress > 10.:
                    raise ParkingMiss('parking turn made no measured progress')
                rate = min(self.s.yaw_speed_radps, max(_WALK_COMMAND_FLOOR, .8*turn))
                return np.array([0., 0., np.sign(delta[2])*rate]), False
            if not segment_free(pose, goal):
                raise ParkingMiss('parking translation blocked after turn')
            # This handoff is earned once, by reaching the measured turn
            # tolerance and admitting the translation from the actual body.
            # A fallback pivot, brake or trim cannot renew either deadline.
            self._start_grasp_translation(now)
            self.approach_axis = delta[:2]/distance if distance>1e-9 else None
            self.best = float('inf')
            self.last_progress = now
            self.stage = 'approach'
        if self.stage in {'approach','reposition'}:
            axis=self.approach_axis
            if axis is None and distance>brake_radius:
                axis=delta[:2]/distance
            forward=float(axis@delta[:2]) if axis is not None else 0.
            lateral=delta[:2]-forward*axis if axis is not None else delta[:2]
            # The walking controller can coast through a support transition.
            # Only velocity toward the goal advances the longitudinal brake.
            velocity_world=(world_to_body.T @ np.asarray(body_velocity)[:2]
                            if body_velocity is not None else None)
            forward_speed=max(0.,float(velocity_world@axis)) if velocity_world is not None and axis is not None else speed
            # The controller now freezes new swings at brake entry. A swing's
            # velocity spike is not sustained over the entire settling phase.
            brake_distance=(.01 if self.repositioned else .02)+min(.025,.18*forward_speed)
            # Check a short continuation of the measured motion as well as
            # the nominal route. Stop feeding velocity if it leads off it.
            coast=pose.copy()
            if velocity_world is not None:
                coast[:2]+=_COAST_HORIZON_S*velocity_world
            coast_blocked=(velocity_world is not None and np.linalg.norm(coast[:2]-pose[:2])>.001
                           and not segment_free(pose,coast))
            inside_brake_radius=distance<=brake_radius and turn<=PLANTED_TRIM_YAW
            near_along_path=(axis is not None and forward<=brake_distance
                and np.linalg.norm(lateral)<=.03 and turn<=PLANTED_TRIM_YAW)
            # After overshooting, brake before solving camera alignment from
            # the actual stationary body. The arm still has to reach the SEE pose.
            passed_camera_stop = can_align_camera and axis is not None and forward <= 0.
            # Brake on the measured direction of travel when the projected
            # stance enters planted reach, including diagonal approaches.
            camera_coast = (can_align_camera and velocity_world is not None
                            and turn <= PLANTED_TRIM_YAW and distance > PLANTED_TRIM_DISTANCE
                            and np.linalg.norm(goal[:2]-coast[:2]) <= PLANTED_TRIM_DISTANCE)
            if (stopped and trim_reachable) or inside_brake_radius or coast_blocked or near_along_path or passed_camera_stop or camera_coast:
                # An unsafe projected footfall is an obstacle stop, not arrival.
                reason = ('coast_blocked' if coast_blocked else 'standing_in_reach' if stopped and trim_reachable
                          else 'inside_radius' if inside_brake_radius else 'passed_camera' if passed_camera_stop
                          else 'camera_coast' if camera_coast else 'along_path')
                self.brake_event = dict(reason=reason, distance_m=float(distance), pose=pose.tolist(),
                                        projected_coast=coast.tolist())
                self.stage='braking'
            else:
                if not segment_free(pose,goal):
                    pivot = np.r_[pose[:2], goal[2]]
                    if (self.grasp and turn > PLANTED_TRIM_YAW and segment_free(pose, pivot)
                            and segment_free(pivot, goal)):
                        self.stage = 'turn_before_translation'
                        self.best = float('inf')
                        self.last_progress = now
                        return np.zeros(3), False
                    raise RuntimeError('base path no longer observed free')
                error=distance+.2*turn
                plant_time = None
                if self.grasp_translation_started is not None and measurement_time is not None:
                    plant_time = self._grasp_measurement_time(now, measurement_time)
                if error<self.best-.0002:
                    self.best=error;self.last_progress=now
                    self.grasp_progress_sim=plant_time
                elapsed = now-self.last_progress
                if plant_time is not None:
                    if self.grasp_progress_sim is None:
                        self.grasp_progress_sim = plant_time
                    elapsed = plant_time-self.grasp_progress_sim
                if elapsed>10.:raise RuntimeError('parking made no measured progress')
                speed_limit=min(.06,self.s.base_speed_mps) if self.repositioned else self.s.base_speed_mps
                velocity=np.zeros(2)
                if axis is not None and distance>brake_radius:
                    along=np.clip(.8*forward,min(_WALK_COMMAND_FLOOR,speed_limit),speed_limit) if forward>brake_distance else 0.
                    # A weak lateral command can leave the settled stance
                    # outside trim reach even when forward braking is accurate.
                    # Correct measured cross-track motion throughout approach.
                    side=1.4*lateral
                    if velocity_world is not None:
                        side-=.20*(velocity_world-(velocity_world@axis)*axis)
                    side*=min(1.,.055/max(np.linalg.norm(side),1e-9))
                    velocity=along*axis+side
                if self.grasp_translation_started is not None and self.stage=='approach' and distance>.12:
                    # This actual-pose-to-goal sweep passed above. At long
                    # range follow it, without steering into each footfall's
                    # lateral sway. Blend into the close controller over the
                    # distance available to a planted correction.
                    weight = min(1., (distance-.12)/PLANTED_TRIM_DISTANCE)
                    velocity += weight*(speed_limit*delta[:2]/distance-velocity)
                velocity*=min(1.,speed_limit/max(np.linalg.norm(velocity),1e-9))
                yaw_limit=min(.04 if self.grasp else .12,self.s.yaw_speed_radps)
                yaw_speed=np.clip(.8*delta[2],-yaw_limit,yaw_limit)
                if turn>PLANTED_TRIM_YAW and np.linalg.norm(velocity)<_WALK_COMMAND_FLOOR:
                    # A pure turn outside planted reach must take a real step.
                    yaw_floor=min(_WALK_COMMAND_FLOOR,self.s.yaw_speed_radps)
                    yaw_speed=np.sign(delta[2])*max(yaw_floor,abs(yaw_speed))
                command = np.r_[world_to_body@velocity,yaw_speed]
                if self.restart_started is not None:
                    fraction = np.clip((settled_at-self.restart_started)/_COAST_HORIZON_S, 0., 1.)
                    command *= fraction
                    if fraction >= 1.:
                        self.restart_started = None
                return command,False
        if self.stage=='braking':
            if can_align_camera:
                if not segment_free(pose,pose):
                    raise RuntimeError('parked footprint no longer observed free')
                if self._held_still(settled_at,pose,stopped):
                    self.active=False;self.stage='completed'
                    return np.zeros(3),True
                return np.zeros(3),False
            if not stopped:return np.zeros(3),False
            if self.grasp and not trim_reachable and self.brake_event:
                # Inflate the complete swept footprint, including the end cap.
                # A zero speed sample after landing erases the preceding coast.
                coast = np.asarray(self.brake_event['projected_coast'])
                entry = np.asarray(self.brake_event['pose'])
                self.walk_reserve_m = max(self.walk_reserve_m, _COAST_HORIZON_S*min(.06,self.s.base_speed_mps),
                                          float(np.linalg.norm(coast[:2]-entry[:2])))
                if not segment_free(pose, goal):
                    raise RestartClearanceMiss('base path no longer free after braking with restart clearance')
            elif not segment_free(pose,pose if arrived else goal):
                raise RuntimeError('base path no longer observed free after braking')
            if self.grasp and not trim_reachable:
                self.restart_started = settled_at
            if (self.grasp and (distance > CAMERA_PARK_DISTANCE or (self.repositioned and not trim_reachable))
                    and not self.coast_reapproached and self.brake_event
                    and self.brake_event['reason'] == 'coast_blocked'):
                # The measured coast has ended. A fresh full approach from the
                # stopped stance passed segment_free above. Keep the original
                # deadline and leave the final reposition allowance untouched.
                self.approach_axis = delta[:2]/distance
                self.coast_reapproached = True
                self.best = float('inf')
                self.last_progress = now
                self.grasp_progress_sim = None
                self.stage = 'reposition' if self.repositioned else 'approach'
                return np.zeros(3),False
            if not trim_reachable:
                if self.repositioned or distance>CAMERA_PARK_DISTANCE or turn>CAMERA_PARK_YAW:
                    raise ParkingMiss('parking stopped outside planted trim reach')
                self.repositioned=True
                self.approach_axis=delta[:2]/distance if distance>1e-9 else None
                self.best=float('inf');self.last_progress=now
                self.stage='reposition'
                return np.zeros(3),False
            self.stage='trim'
        if not standing:
            # A planted correction can exhaust the leg workspace. Brake and
            # measure the next settled stance before issuing another command.
            if self.trim_interrupted or not segment_free(pose, pose):
                raise ParkingMiss('parking trim left standing posture')
            self.trim_interrupted = True
            self.settled = self.settle_pose = None
            self.stage = 'braking'
            return np.zeros(3), False
        if arrived:
            if not segment_free(pose,pose):
                raise RuntimeError('parked footprint no longer observed free')
            if self._held_still(settled_at,pose,stopped):
                self.active=False;self.stage='completed'
                return np.zeros(3),True
            return np.zeros(3),False
        self.settled=self.settle_pose=None
        if not segment_free(pose,goal):raise RuntimeError('base path no longer observed free')
        velocity=.7*(world_to_body@delta[:2])
        velocity*=min(1.,min(.025,self.s.base_speed_mps)/max(.7*distance,1e-9))
        yaw_limit=min(.025,self.s.yaw_speed_radps)
        return np.r_[velocity,np.clip(.7*delta[2],-yaw_limit,yaw_limit)],False
    def _start_grasp_translation(self, now):
        if self.grasp_turn_admitted and self.grasp_translation_started is None:
            self.grasp_translation_started = now
            self.deadline = min(now+self.s.base_timeout_s, self.started+2*self.s.base_timeout_s)

    def _grasp_measurement_time(self, now, sample):
        """Measure gait progress in plant seconds with an independent wall-clock guard."""
        sample = float(sample)
        if not np.isfinite(sample) or (self.grasp_last_sim_sample is not None
                                       and sample < self.grasp_last_sim_sample):
            raise RuntimeError('invalid grasp translation measurement clock')
        if sample != self.grasp_last_sim_sample:
            self.grasp_last_sim_sample = sample
            self.grasp_last_sim_advance = now
        elif now-self.grasp_last_sim_advance > self.s.feedback_timeout_s:
            raise RuntimeError('grasp translation measurement clock stalled')
        return sample

    def cancel(self):self.active=False;self.stage='cancelled';return np.zeros(3)
