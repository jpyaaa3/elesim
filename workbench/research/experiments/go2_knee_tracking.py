"""Construct fixed PD gait tables around measured, loaded standing joint angles."""
import numpy as np


def _left_pair(q):
    """Normalize leg order (FL,FR,RL,RR) to one mean left front/rear pair."""
    q = np.asarray(q, dtype=float)
    if q.ndim and q.shape[-1] in (6, 12):
        q = q.reshape(-1, q.shape[-1] // 3, 3)
    if q.ndim < 2 or q.shape[-2:] not in ((2, 3), (4, 3)) or not np.isfinite(q).all():
        raise ValueError('Expected finite leg-order FL, FR, RL, RR or normalized left pair')
    q = q.reshape(-1, *q.shape[-2:])
    if q.shape[1] == 4:
        q = .5 * (q[:, (0, 2)] + q[:, (1, 3)] * [-1., 1., 1.])
    return q.mean(0)


def tracking_seeds(measured_leg_q, target_leg_q):
    """Return (32,5,6) Fourier coefficients and one scalar kp/kd per table.

    Both inputs accept leg-ordered [env,12] or [env,4,3] arrays. Normalized
    left-pair [env,6] or [env,2,3] arrays and single poses work too. Measured
    angles define FK; a separate original CTS target supplies the load bias.
    The caller enforces the original speed-dependent 23.5 Nm torque envelope.
    """
    measured, target = _left_pair(measured_leg_q), _left_pair(target_leg_q)
    h, a, b = measured.T
    link = .213
    lateral_offset = .0955
    x0 = -link * (np.sin(a) + np.sin(a + b))
    sagittal_depth = link * (np.cos(a) + np.cos(a + b))
    y0 = lateral_offset * np.cos(h) + sagittal_depth * np.sin(h)
    depth0 = sagittal_depth * np.cos(h) - lateral_offset * np.sin(h)
    if (depth0 <= 0.).any():
        raise ValueError('Standing feet must be below the hip joints')
    phase = np.arange(240) / 240
    angle = 2 * np.pi * phase
    basis = np.column_stack((np.ones_like(phase), np.sin(angle), np.cos(angle),
                             np.sin(2*angle), np.cos(2*angle)))
    fit = np.linalg.pinv(basis)
    coeffs, gains = [], []
    for speed, lift in ((.46, .036), (.64, .047), (.76, .055), (.84, .06)):
        # The more forward placement adds extension to retain knee height when
        # the forward-loaded foreleg approaches liftoff. The two geometries
        # also vary stance overlap and static vs phase-dependent feedforward.
        for fore_x, rear_x, extension, duty, phase_load in (
            (.008, .012, .012, .61, 0.), (.030, .032, .025, .56, .75),
        ):
            u = (phase[:, None] + np.array([0., .5]) + .05) % 1.
            s = np.clip((u - duty) / (1. - duty), 0., 1.)
            sweep = speed * .48 * duty
            dx = -.5*sweep + speed*.48*(u - s**2*(3. - 2.*s))
            x = x0 + [fore_x, rear_x] + dx
            depth = depth0 + [extension, extension*.55] - lift*np.sin(np.pi*s)**2
            # Invert hip rotation including the lateral hip-to-thigh offset.
            sag = np.sqrt(np.maximum(0., y0**2 + depth**2 - lateral_offset**2))
            hip = np.arctan2(y0, depth) - np.arctan2(lateral_offset, sag)
            # Limit the front foot's forward sweep when a high swing would
            # lay the shin flat. At this depth, a fixed shin angle and the
            # flexed-knee IK branch define the most forward reachable point.
            safe_cos = (.17 - .022) / (link * np.cos(hip[:, 0]))
            shin_limit = np.arccos(np.clip(safe_cos, 0., 1.))
            thigh_limit = np.arccos(np.clip(sag[:, 0]/link - np.cos(shin_limit), -1., 1.))
            fore_xmax = link * (np.sin(shin_limit) - np.sin(thigh_limit))
            x[:, 0] = np.minimum(x[:, 0], fore_xmax)
            flex = np.arccos(np.minimum(1., np.hypot(x, sag) / (2*link)))
            thigh = np.arctan2(-x, sag) + flex
            desired = np.stack((hip, thigh, -2*flex), axis=2)
            # Filter the support edges before fitting. The mean over a cycle
            # stays one, so static standing torque retains its original scale.
            support = np.clip((duty/2 - abs((u - duty/2 + .5) % 1. - .5)) / .09 + .5, 0., 1.)
            load = 1. - phase_load + phase_load * support / support.mean(0)
            for kp in (35., 45., 55., 65.):
                bias = (20. / kp) * (target - measured)
                table = fit @ (desired + load[:, :, None] * bias).reshape(len(phase), 6)
                # Bring the fitted table inside both calf joint bounds without
                # modifying the mirrored ordering or the PD law at execution.
                for calf in (2, 5):
                    excursion = basis[::10, 1:] @ table[1:, calf]
                    scale = min(1., (2.7217 - .83876) / max(np.ptp(excursion), 1.e-9))
                    table[1:, calf] *= scale
                    table[0, calf] = np.clip(table[0, calf], -2.7217 - scale*excursion.min(),
                                             -.83876 - scale*excursion.max())
                coeffs.append(table)
                gains.append(kp)
    kp = np.asarray(gains)
    return np.stack(coeffs), kp, .5*np.sqrt(kp / 20.)
