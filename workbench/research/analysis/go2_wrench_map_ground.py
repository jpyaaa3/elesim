"""Public 1206 post-step ground reactions and offline friction-cone sensitivity.

Run with the bound320 directory. The six summed components are in body axes
about the measured base origin, in N and Nm. Reactions are applied at the
recorded foot centers, not exact contact points. Never add these to the
disturbance wrench as though they were an imposed external push.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_score import commanded
from .go2_gen2_deadline_transfer_pairs import require, source
from .go2_gen2_surface import _trace, LOAD_N

KEYS = ('WQ', 'WE', 'SQ', 'SE', 'AQ', 'AE', 'DQ', 'DE')
MU = (.3, .4, .5, .65, .8, .95, 1.05, 1.2)


def ground_wrench(rows, reaction):
    """Reaction k was read after stepping, i.e. at recorded state k + 1."""
    state = rows[1:]
    require(rows.shape == (len(reaction)+1, 59) and reaction.shape == (len(state), 4, 3)
            and np.allclose(state[:, 10:14], reaction[:, :, 2], atol=1.e-4, rtol=1.e-5),
            'unmatched loads or timeline')
    local = Rotation.from_euler('xyz', state[:, 4:7], degrees=True).inv()
    arm = state[:, 44:56].reshape(-1, 4, 3) - state[:, None, 1:4]
    return np.column_stack((local.apply(reaction.sum(axis=1)),
                            local.apply(np.cross(arm, reaction).sum(axis=1))))


def phases(case, n):
    """Label commanded segments only, including early-terminated records."""
    labels = np.full(n, 'first_move', dtype='<U16')
    stopped = False
    for t, u in case['switch']:
        if not any(u):
            labels[t:] = 'first_stop'
            stopped = True
        else:
            labels[t:] = 'restart' if stopped else 'switch'
            stopped = False
    labels[case['n']:] = 'final_stop'
    return labels


def collect(base):
    """Return per-step arrays and provenance, matching the public v10 replay."""
    from .go2_gen2_deadline_rehost_report import baseline
    columns = []
    cases = []
    for seed in (226101, 226102):
        review, records = baseline(base, seed)
        observed = set()
        for scene, row in sorted(records['parent'].items()):
            mode, key = row['arm']['mode'], row['key']
            require((mode,key) not in observed, 'duplicate public trajectory')
            observed.add((mode,key))
            with source(base/'v2-raw1206',row) as z:
                tr = _trace(z)
                c = tr.case
                n = len(tr.reaction)
                require(c['split']=='screen' and c['key']==key and c['scene']==scene
                        and 'gen2_terrain' not in c and not z['g2_applied'].size
                        and not z['domain_force'].size and not c.get('gen2_impacts')
                        and np.array_equal(commanded(c,n),tr.rows[:,56:]), 'different control')
                w = ground_wrench(tr.rows,tr.reaction)
                labels = phases(c,n)
                columns.append(dict(ground=w, reaction_world=tr.reaction,
                                    material=tr.material, phase=labels,
                                    key=np.repeat(key,n), mode=np.repeat(mode,n),
                                    index=np.repeat(len(cases),n), step=np.arange(n),
                                    cmd=tr.rows[:-1,56:]))
                cases.append(dict(seed=seed,key=key,mode=mode,scene=scene,review=review,
                                  sha256=row['evidence']['hash'],steps=n,stop=c['n'],
                                  switches=c['switch'],fault=tr.fault))
        require(observed == {(mode,k) for mode in ('G','H') for k in KEYS}, 'missing public case')
    return {k:np.concatenate([part[k] for part in columns]) for k in columns[0]}, cases


def cone_table(ratio):
    """Recheck a fixed measured force vector under different local normal angles.

    A normal tilted directly away from tangential force gives the least margin.
    This pointwise upper envelope combines incompatible foot normals, is not a
    terrain simulation, and predicts neither sliding nor trial pass rates.
    """
    angle = np.arctan(ratio)
    require(angle.size and np.isfinite(angle).all() and np.min(angle)>=0., 'invalid reaction ratio')
    def row(degrees, **fields):
        worst = angle + np.deg2rad(degrees)
        return dict(degrees=float(degrees), **fields,
                    outside=[int(np.sum(worst > np.arctan(mu)+1e-12)) for mu in MU])
    return dict(mu=list(MU), loaded_foot_steps=len(angle),
                condition='tangent/normal tested against ideal circular cone for fixed forces, Fz > 5 N',
                slope=[row(a) for a in range(4)],
                sinusoid_core=[row(np.rad2deg(np.arctan(2*np.pi*.001*h/length)),
                                    amplitude_mm=h,wavelength_m=length)
                               for h in (5,10,15) for length in (.25,.5,.8)])


def summary(data,cases):
    f=data['reaction_world']
    loaded=f[:,:,2]>LOAD_N
    ratio=np.divide(np.linalg.norm(f[:,:,:2],axis=2), f[:,:,2],
                    out=np.zeros(loaded.shape),where=loaded)
    def stats(mask):
        w=data['ground'][mask]
        valid=loaded & mask[:,None]
        return dict(steps=len(w), trajectories=int(np.unique(data['index'][mask]).size),
                    mean=w.mean(axis=0).tolist(),
                    abs95=np.quantile(abs(w),.95,axis=0).tolist(),
                    max_abs=abs(w).max(axis=0).tolist(),
                    ratio95=float(np.quantile(ratio[valid],.95)),
                    loaded_foot_steps=int(valid.sum()),
                    rear_unloaded_steps=int(np.sum(~loaded[mask,2:].any(axis=1))))
    return dict(source='public 1206 v10 simulation. Two seeds share the same 16 scenes.',
                convention='post-step ground reaction, foot centers about base in body axes, Fx Fy Fz N, Mx My Mz Nm',
                limits='phase labels follow commands. Faults included up to exit. Steps are time-weighted and correlated.',
                all=stats(np.ones(len(loaded),dtype=bool)),
                by_phase={p:stats(data['phase']==p) for p in np.unique(data['phase'])},
                first_by_key={k:stats((data['phase']=='first_move') & (data['key']==k)) for k in KEYS},
                material_loaded_steps={str(round(float(mu),3)):int((loaded & (data['material']==mu)).sum())
                                       for mu in np.unique(data['material'])},
                counterfactual='Pointwise adverse local normal, fixed reactions, not simulated. Cosine core peak grade 2*pi*A/lambda.',
                sensitivity=cone_table(ratio[loaded]),cases=cases)


if __name__=='__main__':
    import sys
    print(json.dumps(summary(*collect(Path(sys.argv[1]))), indent=2, allow_nan=False))
