"""Kinematic starting tables for a mirrored, backward Go2 stride."""
import numpy as np


def knee_seeds(coeff):
    """Return 32 two-harmonic tables in the trainer's left-front/left-rear order.

    These are proposals for a physical rollout. Loaded front joints in the
    previous table tracked the thigh about 0.21 rad below its target and the
    calf about 0.45 rad below. Compensation varies across proposals because
    load distribution changes when the feet move under the body.
    """
    coeff = np.asarray(coeff, dtype=float)
    if coeff.shape != (5, 6) or not np.isfinite(coeff).all():
        raise ValueError('Expected one finite (5, 6) Fourier table')
    phase = 2 * np.pi * np.arange(24) / 24
    basis = np.column_stack((np.ones_like(phase), np.sin(phase), np.cos(phase),
                             np.sin(2 * phase), np.cos(2 * phase)))
    q = basis @ coeff
    front = q[:, 1:3]
    rear = np.roll(q[:, 4:6], len(phase) // 2, axis=0)
    tables = []

    def add(sagittal, minimum_shank, hip_scale):
        # 0.213 m knee-to-foot offset, 0.022 m sole radius. A terrain-level
        # estimate of the *loaded* shank pitch is thigh + calf - 0.55 rad
        # (joint tracking error, including the prior body's forward pitch).
        # Constrain the target sum before fitting; retain the observed swing.
        sagittal = sagittal.copy()
        sagittal[:, 1] = np.clip(sagittal[:, 1], -2.7217, -.83876)
        sagittal[:, 0] = np.maximum(sagittal[:, 0], minimum_shank - sagittal[:, 1])
        table = coeff.copy()
        table[:, 0] *= hip_scale
        table[:, 1:3] = np.linalg.lstsq(basis, sagittal, rcond=None)[0]
        # Truncating the harmonics can overshoot a clipped target. Shift the
        # fitted commands just enough to preserve the bounds at all 24 ticks.
        fitted = basis @ table[:, 1:3]
        calf_adjust = max(0., fitted[:, 1].max() + .83876)
        table[0, 2] -= calf_adjust
        table[0, 1] += max(0., minimum_shank + calf_adjust - fitted.sum(axis=1).min())
        tables.append(table)

    for floor, hip_scale in ((.15, 1.), (.18, .90)):
        # Reserve ~8% of the vertical projection for lateral hip inclination.
        min_shank = .55 - np.arccos((floor - .022) / (.213 * .92))
        # Retain the source front phase, or transplant the diagonally
        # synchronous hind-leg motion. Blend the two to retain forelimb drive.
        for rear_fraction in (0., .35, .70, 1.):
            gait = (1. - rear_fraction) * front + rear_fraction * rear
            for thigh_offset, calf_offset in ((.15, .08), (.40, .16)):
                add(gait + [thigh_offset, calf_offset], min_shank, hip_scale)

        # Put the front foot closer to the shoulder or slightly aft. In the
        # recorded gait its stance swept +x over the first half-cycle. Linear
        # two-link IK gives the corresponding hip pitch and flexed-knee branch.
        for center_x in (-.035, -.085):
            for stance_depth in (.285, .315):
                for excursion in (.065, .095):
                    foot_x = center_x + excursion * np.cos(phase - 2 * np.pi * 9 / 24)
                    swing = np.maximum(0., np.cos(phase - 2 * np.pi * 16 / 24))
                    depth = stance_depth - .045 * swing**2
                    half_flexion = np.arccos(np.hypot(foot_x, depth) / (2 * .213))
                    thigh = np.arctan2(-foot_x, depth) + half_flexion
                    calf = -2 * half_flexion
                    add(np.column_stack((thigh + .21, calf + .45)), min_shank, hip_scale)
    return np.stack(tables)


def trot_seeds(coeff):
    """Construct 32 full-body backward trots at the trainer's 0.48 s period.

    Each diagonal pair shares its stance interval. Over that interval the
    foot moves forward relative to the hip by speed * stance time. Swing
    returns it to touchdown with the same horizontal endpoint velocity.
    """
    coeff = np.asarray(coeff, dtype=float)
    if coeff.shape != (5, 6) or not np.isfinite(coeff).all():
        raise ValueError('Expected one finite (5, 6) Fourier table')
    # Oversampling reduces phase bias when the stance boundary falls between ticks.
    t = np.arange(240) / 240
    phase = 2 * np.pi * t
    basis = np.column_stack((np.ones_like(t), np.sin(phase), np.cos(phase),
                             np.sin(2 * phase), np.cos(2 * phase)))
    fit = np.linalg.pinv(basis)
    stride_seconds = .48
    link_length = .213
    outputs = []
    # The nominal and longer-step alternatives bracket the 0.8 m/s task.
    for speed in (.76, .84):
        for duty in (.53, .60):
            for phase_lead in (0., 2 / 24):
                for front_x, rear_x, depth in ((-.065, .025, .312), (-.09, .04, .33)):
                    for compensation in (.65, 1.):
                        table = coeff.copy()
                        for start, phase_offset, center, thigh_bias, calf_bias in (
                            (0, 0., front_x, .21, .45), (3, .5, rear_x, -.08, .29),
                        ):
                            # The saved CTS transfer places FL in early stance
                            # at phase zero; RL is its opposite diagonal.
                            u = (t + 5 / 24 + phase_lead + phase_offset) % 1.
                            sweep = speed * stride_seconds * duty
                            swing = np.clip((u - duty) / (1. - duty), 0., 1.)
                            smooth = swing**2 * (3. - 2. * swing)
                            x = center + np.where(u < duty, -sweep / 2 + speed * stride_seconds * u,
                                                  sweep / 2 + speed * stride_seconds *
                                                  ((1. - duty) * swing - smooth))
                            z_down = depth - .060 * np.sin(np.pi * swing)**2
                            half_flexion = np.arccos(np.hypot(x, z_down) / (2 * link_length))
                            thigh = np.arctan2(-x, z_down) + half_flexion + compensation * thigh_bias
                            calf = -2 * half_flexion + compensation * calf_bias
                            table[:, start] *= .40
                            table[:, start + 1:start + 3] = fit @ np.column_stack((thigh, calf))
                            fitted = basis[::10] @ table[:, start + 1:start + 3]
                            calf_shift = max(0., fitted[:, 1].max() + .83876)
                            table[0, start + 2] -= calf_shift
                            if start == 0:
                                min_shank = .55 - np.arccos((.15 - .022) / (.92 * link_length))
                                table[0, 1] += max(0., min_shank + calf_shift - fitted.sum(1).min())
                        outputs.append(table)
    return np.stack(outputs)


def idle_seeds(source, old_coeff):
    """Fit symmetric starts around the loaded CTS stand in the training window.

    Index zero is an explicitly stationary diagnostic. Every other row adds a
    periodic stride; selection must use physical displacement and clearance.
    """
    from go2_flat_ab import LEG_ORDER, REF

    old_coeff = np.asarray(old_coeff, dtype=float)
    actions = np.asarray(source['actions'])
    if (old_coeff.shape != (5, 6) or actions.ndim != 3 or actions.shape[2] != 12
            or actions.shape[1] < 2 or min(len(actions), int(source['warmup'])) < 71):
        raise ValueError('Expected a (5, 6) table and CTS standing actions through tick 70')
    # Both heading lanes are Home. Average left and reflected right goals, in
    # the same leg order that feeds the torque controller, while still loaded.
    idle = (REF[LEG_ORDER] + .25 * actions[62:71, :2]).reshape(-1, 4, 3)
    left = idle[:, (0, 2)]
    reflected_right = idle[:, (1, 3)] * np.array([-1., 1., 1.])
    stand = ((left + reflected_right) / 2).mean(axis=0).reshape(6)
    if not np.isfinite(stand).all() or not np.isfinite(old_coeff).all():
        raise ValueError('Nonfinite CTS idle or gait target')
    t = np.arange(24) / 24
    phase = 2 * np.pi * t
    basis = np.column_stack((np.ones_like(t), np.sin(phase), np.cos(phase),
                             np.sin(2 * phase), np.cos(2 * phase)))
    fit = np.linalg.pinv(basis)
    dc = np.zeros_like(old_coeff)
    dc[0] = stand
    seeds = [dc.copy()]

    def append(table):
        # Preserve the selected preload at DC. This matters near the upper
        # calf limit; contracting the calf waveform avoids shifting the mean.
        for calf_index in (2, 5):
            deviations = basis[:, 1:] @ table[1:, calf_index]
            upper_excursion = deviations.max()
            if upper_excursion > 0:
                table[1:, calf_index] *= min(1., (-.83876 - table[0, calf_index]) / upper_excursion)
        seeds.append(table)

    for amplitude in (.08, .20, .38, .58, .82):
        for preload_blend in (0., .35, .70):
            table = dc.copy()
            table[1:] = amplitude * old_coeff[1:]
            table[0] += amplitude * preload_blend * (old_coeff[0] - stand)
            append(table)

    for sweep, lift in ((.024, .010), (.050, .019), (.085, .030), (.125, .045)):
        for phase_lead in (0., 2 / 24):
            for hip_scale in (.12, .40):
                table = dc.copy()
                for index, offset in ((0, 0.), (3, .5)):
                    u = (t + 2 / 24 + phase_lead + offset) % 1.
                    duty = .60
                    s = np.clip((u - duty) / (1. - duty), 0., 1.)
                    step = sweep / duty
                    # Positive body-relative x in stance drives the body back.
                    dx = -.5 * sweep + step * u - step * s**2 * (3. - 2. * s)
                    a, b = stand[index + 1:index + 3]
                    x = -.213 * (np.sin(a) + np.sin(a + b)) + dx
                    z = .213 * (np.cos(a) + np.cos(a + b)) - lift * np.sin(np.pi * s)**2
                    half_flex = np.arccos(np.minimum(1., np.hypot(x, z) / .426))
                    angles = np.column_stack((np.arctan2(-x, z) + half_flex, -2 * half_flex))
                    table[1:, index + 1:index + 3] = (fit @ angles)[1:]
                    table[1:, index] = hip_scale * (sweep / .125) * old_coeff[1:, index]
                append(table)
    return np.stack(seeds)


def moving_seeds(source, old_coeff):
    """Small-to-moderate changes to a *moving* backward CTS gait, in radians.

    Two recorded training cycles define a load-timed alternative to uniform
    front-leg extension. The Fourier table remains open-loop at execution.
    """
    old_coeff = np.asarray(old_coeff, dtype=float)
    if old_coeff.shape != (5, 6) or not np.isfinite(old_coeff).all():
        raise ValueError('Expected one finite (5, 6) Fourier table')
    phase = 2 * np.pi * np.arange(24) / 24
    basis = np.column_stack((np.ones(24), np.sin(phase), np.cos(phase),
                             np.sin(2 * phase), np.cos(2 * phase)))
    fit = np.linalg.pinv(basis)
    base = basis @ old_coeff
    profiles = []
    for lane, (first, middle, last) in enumerate(source['windows'][:2]):
        if not 0 <= first < middle < last <= len(source['loads']) // 2:
            raise ValueError('Expected the first moving training cycle per Home heading')
        # The source stores two force samples per control tick. Align the
        # opposite foreleg by half a cycle before averaging both sides.
        samples = (2 * first + np.arange(24) * (last - first) / 12).astype(int)
        loads = source['loads'][samples, lane]
        profiles.append((loads[:, 0] + np.roll(loads[:, 1], 12)) / 2)
    load = np.mean(profiles, axis=0)
    if load.max() <= 1. or not np.isfinite(load).all():
        raise ValueError('Missing front foot support in recorded moving training cycle')
    support = np.roll(load / load.max(), -2)
    rear_a, rear_c = base[:, 4], base[:, 5]
    rear_x = -.213 * (np.sin(rear_a) + np.sin(rear_a + rear_c))
    rear_z = .213 * (np.cos(rear_a) + np.cos(rear_a + rear_c))

    seeds = []
    for strength in (.12, .27, .48, .72):
        for rear_shift_m in (0., .055):
            for load_timed, calf_share in ((False, .35), (False, .75),
                                           (True, .35), (True, .75)):
                q = base.copy()
                weight = .52 + .85 * support if load_timed else np.ones(24)
                # Size calf extension by the available headroom at this tick,
                # leaving the original waveform almost intact at the mild end.
                q[:, 2] += strength * calf_share * weight * (-.83876 - base[:, 2])
                q[:, 1] += strength * (1. - .6 * calf_share) * weight
                if rear_shift_m:
                    # Bring the rear foot forward under the payload, reducing
                    # the front share of static support. Keep hind stride and
                    # stance depth by retargeting the same foot path via IK.
                    x = rear_x + rear_shift_m * strength
                    d = np.hypot(x, rear_z)
                    half_flex = np.arccos(np.minimum(1., d / .426))
                    q[:, 4] = np.arctan2(-x, rear_z) + half_flex
                    q[:, 5] = -2 * half_flex
                table = fit @ q
                table[:, (0, 3)] = old_coeff[:, (0, 3)]
                if not rear_shift_m:
                    table[:, 4:6] = old_coeff[:, 4:6]
                for calf in (2, 5):
                    table[0, calf] -= max(0., (basis @ table[:, calf]).max() + .83876)
                seeds.append(table)
    return np.stack(seeds)
