"""Evaluate installed UI -> Pilot -> Sim through public operator intents.

Only UI and protocol are imported. Fixture coordinates go to the Sim placement
intent; Pilot receives RGB-D and measured feedback, never this driver's fixture.
Use the registered UI's config/security/network and published image, with the
ordinary Pilot and Sim services running on the other installed host.
"""
import argparse
from dataclasses import asdict,is_dataclass,replace
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace


def plain(value):
    if is_dataclass(value):return plain(asdict(value))
    if isinstance(value,SimpleNamespace):return plain(vars(value))
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,float) and not __import__('math').isfinite(value):return None
    return value


def cancel_mobile_after_scan(report, cancel_and_wait):
    """A passing observation must also release its mobile task cleanly."""
    previous_stage=report.get('stage')
    try:
        cancel_and_wait()
    except Exception as exc:
        report.update(accepted=False,stage='failed',cancel_error=repr(exc))
        if not report.get('error'):
            report['error']='Mobile task cancellation could not be confirmed'
    else:
        report['stage']=previous_stage


def scan_result(scan, previous_job, *, require_see=False, require_adapointr=False):
    if (not scan.get('job_id') or scan.get('job_id')==previous_job or
            scan.get('phase')!='completed' or scan.get('accepted_views',0)<2):
        return False,'Fresh multi-view reconstruction did not complete'
    if require_see and 'see' not in (scan.get('selected_view_policies') or []):
        return False,'No executed next view was selected by SEE'
    execution=scan.get('model_execution') or {}
    completion=(execution.get('models') or {}).get('completion') or {}
    if require_adapointr and (not completion.get('loaded') or not completion.get('applied') or
            'adapointr' not in str(completion.get('backend','')).lower() or
            scan.get('predicted_points',0)<=0):
        return False,'AdaPoinTr completion was not verified'
    return True,''


def mobile_result(mobile):
    if mobile.get('phase') != 'completed':
        return False, mobile.get('reason') or 'Task did not verify the loaded hold'
    evidence = mobile.get('hold_evaluation') or {}
    seconds = evidence.get('hold_s')
    if (evidence.get('success') is not True or isinstance(seconds, bool)
            or not isinstance(seconds, (int, float)) or not 5. <= seconds < float('inf')):
        return False, 'Missing measured five-second hold evidence'
    return True, ''


def mobile_terminal(mobile, previous_events, phases):
    """Ignore a delayed snapshot of the previous run after Start is acknowledged."""
    events = mobile.get('events')
    return bool(events) and events != previous_events and mobile.get('phase') in phases


def is_transient_initial_home_error(message):
    return isinstance(message, str) and message.startswith((
        'Home base moved during execution', 'Home base moved during certification',
        'fresh measured joint telemetry required (<=350 ms)',
        'manual arm check needs fresh Go2 body pose',
    ))


def submit_gui_action(action, controller, gui, refresh, wait):
    """Retry missed input locally, with no retry after the controller acts."""
    serial=controller._serial
    for attempt in range(3):
        label=action+' available' if attempt==0 else action+' available after missed click'
        wait(label,lambda:not controller.reason(action),30.)
        gui.click(action,refresh)
        if controller._serial!=serial:
            return
    last=gui.clicks[-1]
    reason=last.get('before_release') or last.get('before_press')
    raise RuntimeError(action+': GUI click did not submit an action'+(' ('+reason+')' if reason else ''))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('/opt/elesim/config/installed.yaml'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--position',type=float,nargs=3,default=(.7,.15,.55))
    p.add_argument('--filming-approach',type=float,metavar='STANDOFF_M',
                   help='walk forward from Home to this measured standoff before the normal scan')
    p.add_argument('--timeout',type=float,default=1200.)
    p.add_argument('--home-timeout',type=float,default=120.)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--scan-only',action='store_true',help='stop after fresh multi-view reconstruction; does not verify grasp or hold')
    p.add_argument('--reconstruct-object',metavar='ASSET',
                   help='exercise the reconstruction-only UI action on this Sim asset')
    p.add_argument('--require-see',action='store_true',help='require a SEE-selected next view')
    p.add_argument('--require-adapointr',action='store_true',help='require applied AdaPoinTr')
    p.add_argument('--evaluation-mode',choices=('installed','development'),default='installed')
    p.add_argument('--reset-sim',action='store_true')
    p.add_argument('--video',action='store_true')
    p.add_argument('--live-observer',type=float,nargs=7,metavar='CALIBRATION',
                   help='composite live scan previews with fixed observer eye XYZ, look-at XYZ and vertical FOV')
    p.add_argument('--gui',action='store_true',help='render the published panel and click real ImGui buttons')
    p.add_argument('--gui-backend',choices=('glfw','egl'),default='glfw')
    a=p.parse_args()
    if (a.require_see or a.require_adapointr) and a.preflight_only:
        p.error('scan requirements need a scan or full mobile task')
    if a.filming_approach is not None and (
            not a.reset_sim or not .65 <= a.filming_approach <= .80
            or not 2. <= a.position[0] <= 3. or abs(a.position[1]) > .25):
        p.error('filming approach requires an isolated far-fixture reset')
    if a.live_observer and (not a.video or not a.gui or not a.reset_sim or a.preflight_only):
        p.error('live observer requires a reset scan/task with GUI and video')
    a.output.mkdir(parents=True,exist_ok=False)
    for sibling in ('elesim_pilot','elesim_sim'):
        if importlib.util.find_spec(sibling) is not None:raise RuntimeError('UI image sees sibling '+sibling)
    from elesim_ui.config import load_config
    from elesim_ui.peer_runtime import UiPeerHub
    from elesim_ui.operator_session import OperatorSession
    from elesim_ui.operator import RemoteControlService,RemotePanelState
    from elesim_ui.sim_session import UiSimSession,SIMULATION_STREAMS
    from elesim_ui.visual_servoing import ServoingController
    from elesim_protocol import ControlU,control_u_to_sim_q
    import numpy as np
    cfg=load_config(a.config)
    hub=UiPeerHub(endpoint_id=cfg.endpoint_id,settings=cfg.dds)
    operator=OperatorSession(ui_id=cfg.endpoint_id,pilot_id=cfg.pilot_id,peer=hub.channel('operator'))
    service=RemoteControlService(operator,RemotePanelState(operator))
    sim=UiSimSession(ui_id=cfg.endpoint_id,sim_id=cfg.sim_id,peer=hub.channel('sim'))
    if a.live_observer:
        if __package__:
            from .installed_gui import LiveObserver
        else:
            from installed_gui import LiveObserver
        sim=LiveObserver(sim,a.live_observer)
    controller=ServoingController(SimpleNamespace(service=service,state=service.state,
        _sim_view=SimpleNamespace(session=sim)))
    gui=None
    started_monotonic=time.monotonic()
    report=dict(accepted=False,complete=False,started=time.time(),stage='discovery',events=[],
        scope='published installed UI backends; actual cross-host DDS/WebRTC and production Pilot/Sim; no native GUI input',
        fixture_sim_placement_only=list(a.position),sibling_imports_absent=True,
        endpoint=cfg.endpoint_id,system_id=cfg.dds.system_id,security_profile=cfg.dds.security_profile,
        evaluation_mode=a.evaluation_mode,check_kind='home_preflight' if a.preflight_only else 'mobile_scan' if a.scan_only else 'full_mobile',
        reset_sim=a.reset_sim,fixture_asset=a.reconstruct_object or 'cylinder_100mm.obj')
    if a.gui:
        report['scope']='published installed UI rendering and ImGui mouse clicks; actual cross-host DDS/WebRTC and production Pilot/Sim'
        report['gui']=dict(backend=a.gui_backend,renderer=None,clicks=[])
    if a.evaluation_mode=='development':
        report['scope']='development diagnosis with patched runtime; not installed-release acceptance'
    trace=(a.output/'telemetry.jsonl').open('w');last_log=last_save=0.;last_phase='';encoders={};video_frames={}
    preview_frames=set()
    live_job=None
    video_start=None;last_video=0.;shown_scan_views=set()
    def save():
        tmp=a.output/'report.tmp';tmp.write_text(json.dumps(plain(report),indent=2,allow_nan=False)+'\n')
        tmp.replace(a.output/'report.json')
    def refresh():
        service.poll()
        if a.live_observer:
            scan=service.object_scan
            geometry = (scan.get('geometry_preview') or []) if (
                live_job is not None and scan.get('job_id') != live_job
                and service.active_endpoint==cfg.sim_id and sim.active_sim_id==cfg.sim_id
                and scan.get('phase') not in {'failed','cancelled','stopped'}) else []
            before=sim.revision
            previous=sim.geometry
            sim.set_geometry(geometry)
            if sim.revision!=before:
                old_points={obj['id']:obj.get('points',[]) for obj in previous}
                shapes=[]
                for obj in geometry:
                    points=obj.get('points',[])
                    old=old_points.get(obj['id'],[])
                    retained=len(old) if points[:len(old)]==old else 0
                    shapes.append(dict(id=obj['id'],points=len(points),retained_points=retained,
                                       triangles=len(obj.get('triangles',[]))))
                report.setdefault('live_observer_updates',[]).append(dict(
                    video_s=time.monotonic()-video_start, phase=scan.get('phase'),
                    job_id=scan.get('job_id'), accepted_views=scan.get('accepted_views'),
                    geometry=shapes))
        controller.refresh()

    def tick():
        nonlocal last_log,last_save,last_phase,last_video
        refresh();now=time.monotonic()
        if gui is not None:gui.draw()
        mobile=operator.service_value('mobile_manipulation',{})
        host=service.current_host_state()
        if now-last_save>.5:
            row=dict(wall=time.time(),mobile=mobile,scan=service.object_scan,host=plain(host),
                streams=list(sim.connected_streams),operator=plain(operator.status),sim_error=sim.last_error)
            trace.write(json.dumps(plain(row),allow_nan=False)+'\n');trace.flush()
            report.update(ik_status_msg=operator.state_value('ik_status_msg',''),mobile=mobile,scan=service.object_scan,host=plain(host),
                streams=list(sim.connected_streams),ui_error=controller.error,sim_error=sim.last_error,
                control_u=plain(service.current_control_u()),offsets=service.state.offset_values(),
                command_q=[operator.state_value(k,None) for k in ('linear','roll','theta1','theta2')])
            save();last_save=now
        if gui is not None and not controller.pending and mobile.get('active'):
            instances=service.object_scan.get('geometry_preview') or []
            if instances:
                name='reconstructed-mesh' if any('triangles' in instance for instance in instances) else 'fused-cloud'
                if name not in preview_frames:
                    step=controller.step
                    try:
                        controller.step=2 if name=='reconstructed-mesh' else 1
                        gui.draw(force=True)
                        gui.screenshot(name)
                    finally:
                        controller.step=step
                    preview_frames.add(name)
        scan=service.object_scan
        if video_start is not None and scan.get('job_id'):
            milestone=(scan['job_id'], scan.get('accepted_views',0), scan.get('phase')=='completed')
            if milestone not in shown_scan_views:
                report.setdefault('scan_video_marks',[]).append(dict(
                    job_id=milestone[0], views=milestone[1], completed=milestone[2],
                    video_s=now-video_start))
                shown_scan_views.add(milestone)
        phase=mobile.get('phase','idle')
        if phase!=last_phase or now-last_log>15.:
            print('MOBILE_INSTALLED',report['stage'],'phase',phase,'reason',mobile.get('reason',''),
                'scan',service.object_scan.get('phase'),'frames',sim.connected_streams,flush=True)
            last_phase=phase;last_log=now
        if encoders and now-last_video>=.1:
            import av
            from fractions import Fraction
            for name,(container,stream) in encoders.items():
                frame=sim.frame(name)
                if frame is None:continue
                video=av.VideoFrame.from_ndarray(frame.copy(),format='bgr24')
                video.pts=round((now-video_start)*1000);video.time_base=Fraction(1,1000)
                for packet in stream.encode(video):container.mux(packet)
                video_frames[name]+=1
            last_video=now
    def wait(label,condition,timeout):
        report['stage']=label;save();deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            tick()
            if condition():
                report['events'].append(dict(event=label,wall=time.time(),elapsed_s=time.monotonic()-started_monotonic));save();return
            time.sleep(.02)
        raise TimeoutError(label)
    def call(name,*args,**kwargs):
        reply={}
        operator.submit('service_call',name,*args,**kwargs,request_timeout_s=10.,
            on_result=lambda v:reply.update(ok=True,value=v),on_error=lambda v:reply.update(ok=False,error=v))
        wait(name,lambda:bool(reply),12.)
        if not reply['ok']:raise RuntimeError(name+': '+str(reply['error']))
        return reply.get('value')
    def perform(name):
        # Match the real button's availability instead of clicking while a
        # fresh snapshot / scene ACK is still in flight during startup.
        if gui is None:
            wait(name+' available',lambda:not controller.reason(name),30.)
            if not controller.perform(name):raise RuntimeError(name+': '+controller.error)
        else:
            submit_gui_action(name,controller,gui,refresh,wait)
        wait(name+' ACK',lambda:not controller.pending,65.)
        if controller.error:raise RuntimeError(name+': '+controller.error)

    def film_approach(standoff):
        goal_x=a.position[0]-standoff
        host=service.current_host_state()
        origin=np.array(host.go2_base_pos,dtype=float)
        if origin.shape!=(3,) or abs(origin[0])>.05:
            raise RuntimeError('filming approach requires the reset Go2 origin')
        report['filming_approach']=dict(reset_base_m=origin.tolist(),goal_x_m=goal_x)
        establish_until=time.monotonic()+2.
        wait('far fixture establishing shot',lambda:time.monotonic()>=establish_until,5.)
        report['stage']='filming approach'
        deadline=time.monotonic()+110.
        stable_since=None
        next_command=0.
        braking=False
        corrected=False
        try:
            while time.monotonic()<deadline:
                tick()
                host=service.current_host_state()
                now=time.monotonic()
                if (not host or not host.connected or host.host_state_age_s>.7
                        or host.safety_fault or host.go2_controller_fault):
                    raise RuntimeError('filming approach lost healthy Go2 feedback')
                x,y,z=host.go2_base_pos
                _,pitch,yaw=host.go2_base_rpy
                if abs(y-origin[1])>.20 or abs(pitch)>.35 or z<origin[2]-.13:
                    raise RuntimeError('Go2 left the flat filming approach corridor')
                error=goal_x-x
                speed=np.linalg.norm(host.go2_base_lin_vel_body[:2])
                if error<-.050:
                    raise RuntimeError('Go2 passed the filming approach standoff')
                # Account for forward travel while the current swing lands.
                vx_body,vy_body=host.go2_base_lin_vel_body[:2]
                forward=vx_body*np.cos(yaw)-vy_body*np.sin(yaw)
                brake_margin=(.015+.15*max(0.,forward) if corrected
                              else .025+float(np.clip(.25*forward,0.,.025)))
                braking=braking or error<=brake_margin
                if braking and speed<.035:
                    stable_since=now if stable_since is None else stable_since
                    if now-stable_since>=1.2:
                        if abs(error)>.065:
                            if .065<error<=.11 and not corrected:
                                report['filming_approach']['short_correction_from_m']=[x,y,z]
                                corrected=True
                                braking=False
                                stable_since=None
                                continue
                            raise RuntimeError('Go2 stopped outside the filming standoff')
                        report['filming_approach'].update(parked_base_m=[x,y,z],
                            parked_yaw_rad=yaw,remaining_x_m=a.position[0]-x)
                        save()
                        return
                else:
                    stable_since=None
                if now>=next_command:
                    if braking:
                        service.send_go2_velocity(vx=0.,vy=0.,wz=0.)
                    else:
                        world_vx=min(.16,max(.065,error*.42))
                        world_vy=float(np.clip(-.7*(y-origin[1]),-.055,.055))
                        service.send_go2_velocity(
                            vx=world_vx*np.cos(yaw)+world_vy*np.sin(yaw),
                            vy=world_vy*np.cos(yaw)-world_vx*np.sin(yaw),
                            wz=float(np.clip(-yaw,-.16,.16)))
                    next_command=now+.10
                time.sleep(.025)
            raise TimeoutError('filming approach did not reach a measured stop')
        finally:
            service.send_go2_velocity(vx=0.,vy=0.,wz=0.)
            refresh()
    try:
        if a.gui:
            if __package__:
                from .installed_gui import InstalledGui
            else:
                from installed_gui import InstalledGui
            gui=InstalledGui(service,sim,a.output,backend=a.gui_backend)
            controller=gui.controller
            report['gui'].update(renderer=gui.renderer_name,clicks=gui.clicks)
        wait('installed discovery and media',lambda:service.has_client() and sim.status is not None
            and all(sim.frame(s) is not None for s in SIMULATION_STREAMS),900.)
        report['peers']=service.available_endpoints
        if service.active_endpoint!=cfg.sim_id:call('select_endpoint',cfg.sim_id)
        wait('selected Sim authority',lambda:service.active_endpoint==cfg.sim_id and service.has_client(),30.)
        descriptor=next((d for d in service.available_endpoints if d.get('endpoint_id')==cfg.sim_id),{})
        if descriptor.get('role')!='sim' or sim.active_sim_id!=cfg.sim_id:
            raise RuntimeError('installed evaluation refuses non-Sim motion targets')
        if a.reset_sim:
            reset_session = reset_id = None
            previous_epoch = None
            report['reset_requests'] = []
            def reset_done():
                nonlocal reset_session, reset_id, previous_epoch
                state = sim.snapshot
                if (not state.session_id or state.active_sim_id != cfg.sim_id or state.status is None
                        or set(state.connected_streams) != set(SIMULATION_STREAMS)):
                    return False
                if state.session_id != reset_session:
                    # The old lease cannot submit commands to its successor.
                    # This is an isolated episode before any task is started.
                    if len(report['reset_requests']) >= 3:
                        raise RuntimeError('Sim session repeatedly replaced during reset')
                    previous_epoch = state.status.epoch
                    reset_id = sim.send_command('reset')
                    if not reset_id:
                        return False
                    reset_session = state.session_id
                    report['reset_requests'].append(dict(request_id=reset_id, before_epoch=previous_epoch))
                result = sim.last_reset_result
                if result is None or result.session_id != reset_session or result.request_id != reset_id:
                    return False
                if not result.ok:
                    raise RuntimeError('Sim reset: '+result.reason)
                if state.status.epoch <= previous_epoch:
                    return False
                report['reset_requests'][-1]['after_epoch'] = state.status.epoch
                return True
            wait('independent Sim episode reset',reset_done,30.)
        if sim.status.paused:
            sim.send_command('resume');wait('Sim resumed',lambda:not sim.status.paused,15.)
        # Operator ACK means Pilot accepted the intent. Best-effort motion must
        # be confirmed in target feedback before sending a later command.
        for attempt in range(3):
            call('torque_on')
            try:
                wait('measured torque ON',lambda:bool(getattr(service.current_host_state(),'torque_enabled',False)),5.)
                break
            except TimeoutError:
                if attempt==2:raise
        call('send_claw_command',closed=False)
        wait('measured claws open',lambda:getattr(service.current_host_state(),'claw_closed',None) is False,10.)
        if a.preflight_only and gui is not None:
            report['home_start_q'] = plain(service.current_host_state().q)
            home_begin = gui.click_home()
            report['home_click_monotonic_s'] = home_begin
        else:
            home_begin = None
            if a.preflight_only:
                call('home_controls')
        home_entered = None
        def at_home():
            nonlocal home_entered
            host=service.current_host_state();q=getattr(host,'q',None)
            # Home commands physical zero roll. Other axes use display calibration.
            offsets=service.state.offset_values()[:4]
            target=control_u_to_sim_q(ControlU(*(v+o for v,o in
                zip((240.,180.,10.,10.),offsets))),service.control_mapping())
            target=replace(target, roll_rad=0.)
            report['home_target_q']=plain(target)
            reached = (host is not None and host.torque_enabled and host.claw_closed is False and q is not None
                and np.all(np.abs(np.array([q.linear_m,q.roll_rad,q.theta1_rad,q.theta2_rad])-
                    [target.linear_m,target.roll_rad,target.theta1_rad,target.theta2_rad])<[.001,.015,.015,.015]))
            if not reached or home_begin is None:
                home_entered = None
                return reached
            now = time.monotonic()
            if home_entered is None:
                home_entered = now
            if now-home_entered < .3:
                return False
            report['home_measured_q'] = plain(q)
            report['button_to_first_home_s'] = home_entered-home_begin
            return True
        if a.video:
            import av
            from fractions import Fraction
            video_start=time.monotonic()
            report['video_wall_epoch_s']=time.time()
            for name in SIMULATION_STREAMS:
                frame=sim.frame(name);container=av.open(str(a.output/(name+'.mp4')),mode='w')
                stream=container.add_stream('libx264',rate=10)
                stream.height,stream.width=frame.shape[:2];stream.pix_fmt='yuv420p'
                stream.codec_context.thread_count=1;stream.codec_context.time_base=Fraction(1,1000)
                stream.options=dict(preset='veryfast',crf='25',tune='zerolatency')
                encoders[name]=container,stream;video_frames[name]=0
        if a.preflight_only:
            wait('measured Home', at_home, a.home_timeout)
        else:
            # Reissue only transient, pre-spawn Home failures. Every attempt
            # enters the normal operator service and needs a fresh certificate.
            stationary_since = None
            def ready_for_initial_home():
                nonlocal stationary_since
                host = service.current_host_state()
                stationary = (host is not None and host.go2_base_lin_vel_body is not None
                        and host.go2_base_ang_vel is not None and host.go2_vel is not None
                        and max(map(abs, host.go2_vel)) <= 1e-4
                        and np.linalg.norm(host.go2_base_lin_vel_body) <= .01
                        and np.linalg.norm(host.go2_base_ang_vel) <= .05)
                stamp = getattr(host, 'go2_base_timestamp_s', None)
                if not stationary or stamp is None:
                    stationary_since = None
                    return False
                if stationary_since is None or stamp < stationary_since:
                    stationary_since = stamp
                return stamp - stationary_since >= .5
            for attempt in range(3):
                wait('stationary before initial Home', ready_for_initial_home, a.home_timeout)
                issued_at = time.monotonic()
                try:
                    call('home_controls')
                except RuntimeError as exc:
                    if attempt == 2 or not is_transient_initial_home_error(str(exc).removeprefix('home_controls: ')):
                        raise
                else:
                    wait('initial Home outcome', lambda: at_home() or
                         (time.monotonic() - issued_at >= 3. and
                          is_transient_initial_home_error(operator.state_value('ik_status_msg', ''))), a.home_timeout)
                    if at_home():
                        break
                    if attempt == 2:
                        raise RuntimeError(operator.state_value('ik_status_msg', 'Home failed'))
                report.setdefault('preparation_home_retries', []).append(
                    operator.state_value('ik_status_msg', 'Home admission deferred'))
                old = getattr(service.current_host_state(), 'go2_base_timestamp_s', None)
                wait('fresh preparation feedback', lambda: getattr(service.current_host_state(),
                     'go2_base_timestamp_s', None) not in (old, None), 5.)
            wait('measured Home', at_home, a.home_timeout)
        if a.preflight_only:
            if home_begin is not None:
                report['button_to_measured_home_s'] = time.monotonic()-home_begin
            report.update(complete=True,accepted=True,stage='Home verified')
            return
        report['available_assets']=list(sim.status.mock_object.available_assets)
        controller.asset_id=report['fixture_asset'];controller.position=list(a.position)
        previous_revision=sim.status.mock_object.revision
        perform('spawn')
        label='object placed' if a.reconstruct_object else 'physical cylinder placed'
        wait(label,lambda:sim.status.mock_object.asset_id==controller.asset_id.removesuffix('.obj')
            and sim.status.mock_object.revision>previous_revision,30.)
        if a.filming_approach is not None:
            film_approach(a.filming_approach)
        previous_scan_job=service.object_scan.get('job_id')
        live_job=previous_scan_job or ''
        if a.reconstruct_object:
            initial_stamp=getattr(service.current_host_state(),'go2_base_timestamp_s',0.)
            wait('fresh post-placement Go2 feedback',lambda:(
                getattr(service.current_host_state(),'go2_base_timestamp_s',0.)>=initial_stamp+.6
                and service.object_scan.get('can_start')),15.)
            previous_events=operator.service_value('mobile_manipulation',{}).get('events',[])
            perform('scan')
            def reconstruction_terminal():
                scan=service.object_scan
                parent=operator.service_value('mobile_manipulation',{})
                if (parent.get('phase') in {'failed','cancelled'}
                        and parent.get('events',[])!=previous_events
                        and any(e['phase']=='prepare_scan' for e in parent.get('events',[]))):
                    return True
                return (scan.get('job_id') and scan['job_id']!=previous_scan_job
                        and scan.get('phase') in {'completed','failed','cancelled'}
                        and not parent.get('active'))
            wait('general reconstruction terminal',reconstruction_terminal,a.timeout)
            scan=service.object_scan
            mobile=operator.service_value('mobile_manipulation',{})
            accepted,error=scan_result(scan,previous_scan_job,require_see=a.require_see,
                                       require_adapointr=a.require_adapointr)
            if not accepted:
                error=mobile.get('reason') or scan.get('reason') or error
            if accepted and (scan.get('scan_profile')!='general-object' or
                    any(event['phase'] not in {'prepare_scan','scan'} for event in mobile.get('events',[]))):
                accepted,error=False,'general reconstruction entered an unrelated phase'
            report.update(complete=True,accepted=accepted,scan=scan,mobile=mobile,
                          stage='reconstruction verified' if accepted else 'failed')
            if not accepted:report['error']=error
            if accepted and gui is not None:
                controller.step=2
        elif a.scan_only:
            perform('plan_mobile');report['plan']=controller.mobile_plan.copy();save()
            previous_events = operator.service_value('mobile_manipulation', {}).get('events', [])
            perform('start_mobile')
            def scan_terminal():
                scan=service.object_scan
                fresh=scan.get('job_id') and scan.get('job_id')!=previous_scan_job
                return (fresh and scan.get('phase')=='completed') or mobile_terminal(
                    operator.service_value('mobile_manipulation', {}), previous_events,
                    {'failed', 'unverified', 'cancelled'})
            wait('mobile scan terminal',scan_terminal,a.timeout)
            scan=service.object_scan
            accepted,error=scan_result(scan,previous_scan_job,require_see=a.require_see,
                                       require_adapointr=a.require_adapointr)
            report.update(complete=True,accepted=accepted,scan=scan,stage='scan verified' if accepted else 'failed')
            if not accepted:report['error']=error
        else:
            perform('plan_mobile');report['plan']=controller.mobile_plan.copy();save()
            previous_events = operator.service_value('mobile_manipulation', {}).get('events', [])
            perform('start_mobile')
            wait('mobile task terminal', lambda: mobile_terminal(
                operator.service_value('mobile_manipulation', {}), previous_events,
                {'completed', 'failed', 'unverified', 'cancelled'}), a.timeout)
            mobile=operator.service_value('mobile_manipulation',{})
            scan=service.object_scan
            accepted,error=mobile_result(mobile)
            if accepted and (a.require_see or a.require_adapointr):
                accepted,error=scan_result(scan,previous_scan_job,require_see=a.require_see,
                                           require_adapointr=a.require_adapointr)
            report.update(complete=True,accepted=accepted,mobile=mobile,scan=scan,
                          stage='completed' if accepted else 'failed')
            if not accepted:report['error']=error
    except KeyboardInterrupt:
        report.update(error='evaluation interrupted',stage='interrupted')
    except Exception as exc:
        report.update(error=repr(exc),stage='failed')
        print('MOBILE_INSTALLED_ERROR',repr(exc),flush=True)
    finally:
        if operator.service_value('mobile_manipulation',{}).get('active'):
            def cancel_and_wait():
                call('cancel_mobile_manipulation')
                wait('mobile cancellation confirmed',lambda:operator.service_value(
                    'mobile_manipulation',{}).get('phase') in
                    {'idle','cancelled','failed','unverified','completed'},15.)
            cancel_mobile_after_scan(report,cancel_and_wait)
        for name,(container,stream) in encoders.items():
            try:
                for packet in stream.encode():container.mux(packet)
                container.close()
            except Exception as exc:report['video_error']=repr(exc)
        report.update(finished=time.time(),elapsed_s=time.monotonic()-started_monotonic,video_frames=video_frames)
        if gui is not None:
            try:
                gui.draw(force=True);gui.screenshot('final')
                report['gui'].update(frames=gui.frames,preview_frames=sorted(preview_frames))
            except Exception as exc:report['gui_error']=repr(exc)
            finally:
                try:gui.close()
                except Exception as exc:report['gui_close_error']=repr(exc)
        save();trace.close();sim.close();operator.close();hub.close()
    return 0 if report['accepted'] else 1


if __name__=='__main__':raise SystemExit(main())
