"""Installed Pilot diagnostic for one certified, closed-loop return segment.

Run as Pilot's entrypoint only in a scoped diagnostic instance. The ordinary
scan obtains the first point cloud. After certified staging to a subsegment of
the recorded return, the ordinary transport operation executes it, including
capability selection, certification, tracking errors, settling and freshness.
"""
from copy import copy
import json
from pathlib import Path
import runpy
import threading
import time

import numpy as np

from elesim_pilot.mobile_manipulation.contracts import BaseGoal
from elesim_pilot.mobile_manipulation.scan_motion import ScanMotion
from elesim_pilot.mobile_manipulation.see_planner import ViewMotion
from elesim_pilot.arm_trajectory import require_stable_arm_base


def install(fixture):
    original_make, original_tick = ScanMotion.make_planner, ScanMotion.tick

    def make(self, model, **options):
        planner = original_make(self, model, **options)
        via, capture = (np.asarray(fixture[key]) for key in ('via', 'capture'))
        start = via + 0.28 * (capture-via)
        self.probe = None

        def choose(observed, q, accepted, attempted, *, cancelled):
            for target in (via, start):
                snap = self.p.feedback.snapshot(self.p.route()[:2])
                planner.update_base(snap)
                cert = self.p.collision.certify_segment(snap['joint']['q'], target)
                if not cert['accepted']:
                    raise RuntimeError(f'staging collision: {cert}')
                base = BaseGoal(snap['pose'], snap['pose'][None], target, dict(kind='observation'))
                motion = ViewMotion(base, snap['joint']['q'], self.p.footprint, cert,
                                    self.p.collision.base.copy(), 0.)
                self._wait_certified(motion, cancelled, camera_alignment=False)
            ports = copy(self.p)
            ports._summary = dict(self.p._summary)
            ports.scan_return_via = via.copy()
            op = ports.begin('transport',self.op['grant'],self.op['ownership'])
            done = threading.Event()
            self.probe = (ports, op, done)
            print('SHORT_READY',len(observed),'negotiated',ports.return_linear_assist,flush=True)
            while not done.wait(.1):
                if cancelled() or self.error:
                    raise InterruptedError(str(self.error or 'cancelled'))
            raise InterruptedError('closed-loop return subsegment complete')
        planner.choose = choose
        return planner

    def tick(self):
        if not getattr(self,'probe',None):
            return original_tick(self)
        ports, op, done = self.probe
        if done.is_set():
            return
        tick_time = ports.clock()
        if tick_time-self.last_send>.5:
            raise TimeoutError('mobile scan control tick stalled')
        snap = ports.feedback.snapshot(ports.route()[:2])
        joint,body=snap['joint'],snap['base']
        live_base=ports.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
        require_stable_arm_base(self.last_settled['base'],live_base)
        previous=op.get('approach')
        previous_command=previous.command.copy() if previous else joint['q'].copy()
        ports.poll(op)
        if op.get('approach') and op['index']==1:
            sample=dict(sim=joint['sim_time'],wall=time.time(),q=joint['q'].tolist(),
                        command=op['approach'].command.tolist(),prior=previous_command.tolist(),
                        progress=op['approach'].fraction,assist=op.get('return_linear_assist',False))
            print('RETURN_SAMPLE',json.dumps(sample,separators=(',',':')),flush=True)
        self.last_send=ports.last_send
        self.last_q=ports.last_command.copy() if ports.last_command is not None else joint['q'].copy()
        if op.get('index')==2:
            print('SHORT_COMPLETE',time.time(),joint['q'].tolist(),flush=True)
            done.set()
    ScanMotion.make_planner=make
    ScanMotion.tick=tick


if __name__=='__main__':
    import sys
    setup=Path(sys.argv.pop(1))
    install(json.loads(setup.read_text()))
    runpy.run_path('/usr/local/bin/elesim-pilot',run_name='__main__')
