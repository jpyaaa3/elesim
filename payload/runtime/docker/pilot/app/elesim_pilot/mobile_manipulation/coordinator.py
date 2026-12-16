"""Bounded parent workflow. Ports own sensors/planners; tick alone starts motion."""
import uuid
import logging
from .contracts import Settings
from .ownership import Ownership


class Coordinator:
    TERMINAL={'idle','ready','completed','unverified','failed','cancelled'}
    def __init__(self,ports,*,settings=None,clock):
        self.ports=ports;self.s=settings or Settings();self.clock=clock
        self.ownership=Ownership();self.phase='idle';self.reason='';self.plan_id=''
        self.current=None;self.grant=None;self.generation=0;self.events=[]
        self.reconstruction_only=False
        self.reobservations=0;self.corrections=0;self.searches=0;self.mapping_attempts=0
        self.cancel_reason=None
    @property
    def active(self):return self.phase not in self.TERMINAL
    def status(self):
        summary=self.ports.summary()
        # Scan and later grasp mapping share one floor-view budget. The port
        # reports the total reserved views, while the parent tracks its own
        # requests; avoid duplicate-key failures and expose the shared count.
        mapping_attempts=max(self.mapping_attempts,summary.get('mapping_attempts',0))
        summary.update(phase=self.phase,active=self.active,reason=self.reason,plan_id=self.plan_id,
            reobservations=self.reobservations,corrections=self.corrections,searches=self.searches,
            mapping_attempts=mapping_attempts,events=self.events[-24:],
            reconstruction_only=self.reconstruction_only)
        return summary
    def plan(self,target_id='target',task_profile='cylinder'):
        if self.active:raise RuntimeError('mobile task is active')
        if task_profile not in ('cylinder','cylinder-d100'):raise ValueError('unsupported mobile task profile')
        self.ports.preflight(target_id)
        self.reconstruction_only=False
        self.target_id=target_id;self.plan_id=uuid.uuid4().hex;self.phase='ready';self.reason=''
        self.route=self.ports.route();self.context=self.ports.context();self.prepared=self.clock()
        return self.status()
    def start_reconstruction(self,target_id,max_views):
        if self.active:raise RuntimeError('mobile task is active')
        self.ports.preflight(target_id,reconstruction_views=max_views)
        self.route=self.ports.route();self.context=self.ports.context()
        self.target_id=target_id;self.plan_id=uuid.uuid4().hex
        self.reconstruction_only=True
        self.cancel_reason=None
        self.ownership.acquire(self.route);self.generation+=1;self.started=self.clock()
        self.reobservations=self.corrections=self.searches=self.mapping_attempts=0;self.events=[]
        try:self._begin('prepare_scan',{'arm'})
        except Exception as exc:
            self._end('failed',str(exc));raise
        return self.status()
    def start(self,plan_id):
        if self.phase!='ready' or plan_id!=self.plan_id:raise RuntimeError('no matching mobile plan')
        if self.clock()-self.prepared>120 or self.route!=self.ports.route() or self.context!=self.ports.context():
            raise RuntimeError('mobile plan context expired')
        self.ports.preflight(self.target_id)
        self.cancel_reason=None
        self.ownership.acquire(self.route);self.generation+=1;self.started=self.clock()
        self.reobservations=self.corrections=self.searches=self.mapping_attempts=0;self.events=[]
        self._mapping_progress=None
        try:self._begin('acquire',{'arm'})
        except Exception as exc:
            self._end('failed',str(exc));raise
        return self.status()
    def _begin(self,phase,channels,**args):
        self.phase=phase;self.events.append(dict(phase=phase,time_s=self.clock()-self.started))
        self.grant=self.ownership.grant(phase,set(channels)|{'arm'})
        self.current=self.ports.begin(phase,self.grant,self.ownership,**args)
    def _request_mapping(self,return_phase):
        summary=self.ports.summary()
        status=summary.get('map_goal',{})
        remaining=status.get('unknown_cells')
        goal=summary.get('mapping_goal_xy')
        previous=getattr(self,'_mapping_progress',None)
        progress=(isinstance(remaining,int) and remaining>0 and goal is not None
            and previous is not None and previous[0]==tuple(goal) and remaining<previous[1])
        if isinstance(remaining,int) and goal is not None:
            self._mapping_progress=(tuple(goal),remaining)
        # The ordinary budget may extend only after measured progress on the
        # same footprint, with an absolute bound of twice the original budget.
        if (self.mapping_attempts>=2*self.s.search_limit or
                (self.mapping_attempts>=self.s.search_limit and not progress)):
            raise RuntimeError('no_observed_free_grasp_path' if return_phase=='post_scan_acquire'
                else 'no_observed_free_base_path')
        self.mapping_attempts+=1
        self._map_return=return_phase
        self._begin('map_search',{'arm'},index=self.mapping_attempts)
    def _next(self,result):
        phase=self.phase
        if phase in {'acquire','reacquire','post_scan_acquire'}:
            if phase!='reacquire' and result.get('needs_mapping'):
                # Mapping needs measured floor, not a target sighting between
                # every pair of arm views. Recover the target after this
                # pending request clears, before planning any base motion.
                self._request_mapping(phase)
            elif result.get('visible'):
                if phase=='acquire':self._begin_observation()
                elif phase=='post_scan_acquire':self._begin('plan_grasp',set())
                else:self._begin('check_grasp',set(), original=self.grasp,
                                 previous_body=self.previous_trim_body, trims=self.local_trims)
            elif phase=='reacquire':
                self.reobservations+=1
                if self.reobservations>self.s.max_reobservations:raise RuntimeError('final_target_reacquisition_failed')
                self._begin_observation()
            elif self.searches<self.s.search_limit:
                self.searches+=1;self._search_return=phase
                self._begin('search',{'arm'},index=self.searches)
            else:raise RuntimeError('target_not_found')
        elif phase=='search':self._begin(self._search_return,{'arm'})
        elif phase=='plan_observation':
            if result.get('needs_mapping'):
                self._request_mapping('acquire')
            else:
                self.observation=result['goal'];self._begin('transport',{'arm'},purpose='observation')
        elif phase=='map_search':self._begin(self._map_return,{'arm'})
        elif phase=='transport':
            purpose=result['purpose']
            if purpose=='observation':self._begin('move_observation',{'arm','base'},goal=self.observation)
            else:self._begin('move_grasp',{'arm','base'},goal=self.grasp)
        elif phase=='move_observation':self._begin('aim_observation',{'arm'},goal=self.observation)
        elif phase=='aim_observation':self._begin('scan',{'arm'})
        elif phase=='prepare_scan':
            self._begin('scan',{'arm','base'})
        elif phase=='scan':
            if self.reconstruction_only:
                self._end('completed','',stop_reason='finished')
            elif not result['quality_ok']:
                self.reobservations+=1
                if self.reobservations>self.s.max_reobservations:raise RuntimeError('observation_quality_insufficient')
                self._begin_observation()
            elif result.get('mapped_scan'):self._begin('plan_grasp',set())
            else:self._begin('post_scan_acquire',{'arm'})
        elif phase=='plan_grasp':
            if result.get('needs_mapping'):
                self._request_mapping('post_scan_acquire')
            else:
                self.local_trims=0;self.previous_trim_body=None
                self.grasp=result['goal'];self._begin('transport',{'arm'},purpose='grasp')
        elif phase=='move_grasp':
            if result.get('replan_transport'):
                self.corrections += 1
                if self.corrections > self.s.max_corrections:
                    raise RuntimeError('transport recovery budget exhausted')
                self._begin('post_scan_acquire', {'arm'})
            elif result.get('prepared') is not None:
                self._begin('hug',{'arm'},prepared=result['prepared'])
            else:
                self._begin('reacquire',{'arm'})
        elif phase=='check_grasp':
            if result['accepted']:self._begin('hug',{'arm'},prepared=result.get('prepared'))
            elif result.get('trim_goal') is not None:
                self.local_trims+=1
                self.previous_trim_body=result['measured_body']
                self._begin('move_grasp',{'arm','base'},goal=result['trim_goal'])
            elif result.get('reason') == 'target_expired':
                self.reobservations += 1
                if self.reobservations > self.s.max_reobservations:
                    raise RuntimeError('final_target_reacquisition_failed')
                self._begin('reacquire', {'arm'})
            elif result.get('reason') == 'arm_outside_home':
                raise RuntimeError('grasp handoff outside measured Home tolerance')
            else:
                self.corrections+=1
                if self.corrections>self.s.max_corrections:raise RuntimeError('grasp_localization_uncertain')
                self._begin('plan_grasp',set())
        elif phase=='hug':self._begin('verify',set(),result=result)
        elif phase=='verify':
            phase='completed' if result.get('verified') else 'failed' if result.get('evaluated_failure') else 'unverified'
            self._end(phase,result.get('reason',''),stop_reason='finished')
        else:raise RuntimeError('unknown mobile phase '+phase)
    def _begin_observation(self):
        if self.s.scan_view_policy=='see':
            self._begin('scan',{'arm','base'})
        else:
            self._begin('plan_observation',set())
    def tick(self):
        if not self.active:return
        if self.cancel_reason is not None:
            reason,self.cancel_reason=self.cancel_reason,None
            self._end('cancelled',reason);return
        try:
            if self.route!=self.ports.route() or self.context!=self.ports.context():raise RuntimeError('mobile route/scene changed')
            if self.clock()-self.started>self.s.total_timeout_s:raise RuntimeError('mobile task timeout')
            if self.ports.guard() is False:
                return
            self.ownership.require(self.grant,self.route,'arm')
            result=self.ports.poll(self.current)
            if result is None:return
            self.ownership.finish(self.grant);self.grant=None;self.current=None
            self._next(result)
        except Exception as exc:
            logging.getLogger(__name__).exception('Mobile manipulation failed during %s',self.phase)
            self._end('failed',str(exc))
    def _end(self,phase,reason,*,stop_reason=None):
        try:self.ports.stop(reason if stop_reason is None else stop_reason)
        except Exception as exc:
            reason=str(reason)+'; stop delivery: '+str(exc)
            if phase=='completed':phase='failed'
        finally:
            self.generation+=1;self.phase=phase;self.reason=str(reason)[:512];self.plan_id=''
            self.ownership.release();self.current=None;self.grant=None
        return self.status()
    def cancel(self,reason='operator_cancelled'):
        if not self.active and self.phase!='ready':return self.status()
        return self._end('cancelled',reason)
    def request_cancel(self, reason='operator_cancelled'):
        self.cancel_reason=str(reason)
    def guard_operator(self,operation,name):
        if not self.active or operation=='view_snapshot':return
        if operation=='service_call' and (name=='cancel_mobile_manipulation' or
                (self.reconstruction_only and name=='cancel_object_scan')):return
        if operation=='service_call' and name in {'torque_off','reset_simulation'}:
            self.cancel(name);return
        raise RuntimeError('mobile manipulation owns motion; stop it before other changes')
    def allow_motion(self,payload):
        if not self.active:return True
        if payload.get('command') in {'estop','torque_off'}:
            self.cancel(payload['command']);return True
        return False
