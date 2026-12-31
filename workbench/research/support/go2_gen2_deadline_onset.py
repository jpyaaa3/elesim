"""Shape only the first, steepest CTS speed decrease on firm diagonal support."""
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_gen2_deadline_load_ramp as prior
else:
    import go2_gen2_deadline_load_ramp as prior


def supported(before, now):
    """Same front and contralateral hind bearing load while the other hind is free."""
    return any(min(before[3-i],now[3-i],before[i],now[i]) > 7. and
               max(before[2+i],now[2+i]) <= 5. for i in (0,1))


def shape(previous_cts, previous_tick, tail):
    """Reuse the exact 1200 half-step minimax, changing only the triggering event."""
    if abs(previous_cts-1.)>1.e-8:
        return None
    normalized=np.asarray(tail,dtype=float)
    drops=-np.diff(np.r_[previous_cts,normalized[:-1:2],0.])
    if drops[0]<=0. or drops[0]<drops.max()-1.e-8:
        return None
    candidate=prior.reshape(previous_cts,previous_tick,normalized)
    if candidate is None or candidate[0]<=normalized[0]:
        return None
    return candidate


class Onset:
    def __init__(self):
        self.start=-1
        self.rows=[]
        self.last_load=None

    def apply(self,k,age,clock,brake,sample,last,actual):
        if k!=len(self.rows):
            raise ValueError("discontinuous onset samples")
        if age<=0:
            self.start=-1
        loads=sample.loads[0]
        if (self.start<0 and clock and 2<=age<=12 and k>=2
                and last[0]>0. and last[1]==0. and last[2]!=0.
                and getattr(brake,"departing",None) is None and hasattr(brake,"ramp_factor")
                and supported(self.last_load,loads)
                and abs(self.rows[-2][4]-last[0])<1.e-9 and actual[0]<last[0]):
            # Use only the time law already committed by the controller.
            # Later feedback or an arriving restart is not available here.
            tail=[brake.ramp_factor(i) for i in range(age,25)]
            plan=shape(self.rows[-2][4]/last[0],self.rows[-1][4]/last[0],tail)
            if plan is not None:
                self.start=k
                self.plan=np.outer(plan,last)
        output=self.plan[k-self.start] if self.start>=0 and age<24 else actual
        self.rows.append((k,age,int(clock),self.start,*actual,*output))
        self.last_load=loads.copy()
        return output


def overlay(expected, entries, config):
    mode,scenes=config
    if (mode!="onset-flat" or len(entries)!=16 or {r["scene"] for r in entries}!=scenes
            or any(r["split"]!="screen" or "ablate" in r or "physical" in r for r in entries)):
        raise ValueError("unregistered onset panel")
    files=prior.overlay(expected,entries,("load-ramp",scenes))
    trial="go2_compound_trial.py"
    name=Path(__file__).name
    pattern=b"import go2_gen2_deadline_load_ramp as cts_ramp_probe\n    cts_load_ramp = cts_ramp_probe.LoadRamp()"
    replacement=b"import go2_gen2_deadline_onset as cts_ramp_probe\n    cts_load_ramp = cts_ramp_probe.Onset()"
    if name in files or files[trial].count(pattern)!=1:
        raise ValueError("unexpected public ramp integration")
    files[trial]=files[trial].replace(pattern,replacement)
    compile(files[trial],trial,"exec")
    files[name]=Path(__file__).read_bytes()
    return files


def worker_sources(template,pins,rows,config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template,pins),rows,config)


def verify(case,z,config):
    mode,scenes=config
    if (mode!="onset-flat" or len(scenes)!=16 or case["scene"] not in scenes or case["split"]!="screen"
            or "ablate" in case or "physical" in case or "gen2_terrain" in case or case.get("gain",1.)!=1.):
        raise ValueError("unregistered onset trial")
    log=z["cts_load_ramp"]
    phase=z["robust_phase"]
    n=len(phase)
    obs=z["robust_feedback"]
    if (not n or log.shape!=(n,10) or obs.shape!=(n,52)
            or not np.isfinite(log).all() or not np.isfinite(obs).all()
            or not np.array_equal(log[:,0],np.arange(n)) or log[1::2,2].any()
            or not np.isin(log[:,2],[0,1]).all()
            or not np.allclose(log[:,7:10],z["trace"][:,:3],rtol=0.,atol=1.e-7)
            or "gen2_dispatch" in z and not np.array_equal(log[:,[0,1,2,7,8,9]],z["gen2_dispatch"])):
        raise ValueError("onset command provenance")
    before,after=log[:,4:7],log[:,7:10]
    covered=np.zeros(n,dtype=bool)
    stamps=np.full(n,-1)
    for k in np.flatnonzero(log[:,3]==log[:,0]):
        age=int(log[k,1])
        t=k-age
        if (k%2 or not 2<=age<=12 or t<0 or stamps[k]!=-1 or phase[k]!="decel" or
                not np.array_equal(log[t:k+1,1],np.arange(age+1))
                or not supported(obs[k-1,12:16],obs[k,12:16])):
            raise ValueError("unverified onset trigger")
        reset=np.flatnonzero(log[k:,1]<=0.)
        restart=k+reset[0] if reset.size else n
        end=min(t+24,restart)
        stamps[k:restart]=k
        covered[k:end]=True
        initial=before[t]
        if (initial[0]<=0. or initial[1]!=0. or initial[2]==0.
                or not np.array_equal(log[k:end,1],np.arange(age,end-t))
                or not np.all(log[k:end:2,2]==1.) or not np.all(phase[k:end]=="decel")
                or not np.allclose(before[k-2:t-1 if t else None:-2],initial,atol=1.e-8,rtol=0.)
                or before[k,0]>=after[k,0]):
            raise ValueError("onset was not the first speed drop")
        if end==t+24:
            old=np.r_[before[k:end,0]/initial[0],0.]
            plan=shape(before[k-2,0]/initial[0],before[k-1,0]/initial[0],old)
            if (plan is None or not np.allclose(after[k:end],np.outer(plan[:-1],initial),atol=1.e-7,rtol=0.)
                    or any(not np.allclose(before[k:end:i].sum(0),after[k:end:i].sum(0),rtol=0.,atol=1.e-7)
                           for i in (1,2))):
                raise ValueError("changed onset shape or sum")
    if not np.array_equal(log[:,3],stamps) or not np.array_equal(before[~covered],after[~covered]):
        raise ValueError("unregistered command change")


def score(case,z,config,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case,z,config)
    return bare.score(case,z,stand)
