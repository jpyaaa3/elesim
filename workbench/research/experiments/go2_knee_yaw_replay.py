"""Replay both reward formulations from identical CTS selection starts for comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from go2_cts_half_stride_ppo import PERIOD, tables
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import TRACKING_FIELDS, passes_gait, passes_yaw
from go2_knee_yaw_center import CENTER_DEG, measure_centered, passes_centered
from go2_loop_gait_metrics import MAX_CYCLE_NET_DEG


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(source_path, run, previous, diagnostic_index=None):
    decision = json.loads((run / 'decision.json').read_text())
    old_decision = json.loads((previous / 'decision.json').read_text())
    output = run
    which = [('before', decision['reference_index']), ('after', decision['best_index'])]
    if diagnostic_index is not None:
        if not 0 <= diagnostic_index < len(decision['origins']):
            raise ValueError('Unknown selection candidate')
        output = run / f'diagnostic-{diagnostic_index}'
        output.mkdir()
        which[1] = (f'diagnostic-{diagnostic_index}', diagnostic_index)
        (output / 'provenance.json').write_text(json.dumps(dict(
            purpose='Post-hoc visual comparison on the four selection starts',
            selection_file=str(run / 'selection.npz'), rule_selected_index=decision['best_index'],
            comparison_index=diagnostic_index, origin=decision['origins'][diagnostic_index],
            reference_index=which[0][1], original_selection_passed=decision['selection_passed'],
        ), indent=2))
    with np.load(source_path) as archive:
        source = dict(archive)
    with np.load(run / 'selection.npz') as archive:
        selected = dict(archive)
    with np.load(previous / 'selection.npz') as archive:
        old_idx = old_decision['best_index']
        for field in ('coeff', 'kp', 'kd'):
            np.testing.assert_array_equal(archive[field][old_idx], selected[field][which[0][1]])
        old_rows = archive['rows'][old_idx]
        old_net = archive['cycle_net_deg'][:, old_idx]

    coeff, kp, kd = (selected[field] for field in ('coeff', 'kp', 'kd'))
    cycles, candidates, lanes = selected['cycle_net_deg'].shape
    entries = standing_entries(source, 'select')
    if cycles != 30 or candidates != len(coeff) or lanes != len(entries):
        raise ValueError('Expected the complete 30-cycle selection from all four standing starts')
    trial = build_knee_trial(source, entries, candidates)
    starts = check_standing_entries(trial)
    logged_starts = json.loads((run / 'select-entries.json').read_text())
    for now, original in zip(starts, logged_starts, strict=True):
        for key in ('source_lane', 'idle_tick', 'actual_yaw_deg', 'knee_sole_m', 'knee_ground_m',
                    'tilt_deg', 'body_speed_m_s', 'angular_speed_rad_s'):
            np.testing.assert_allclose(now[key], original[key], rtol=0., atol=1e-6)

    # Preserve the packing of the original GPU simulation. Only record link streams
    # up to the last compared table; the physical batch still contains every candidate.
    last_lane = (1 + max(index for _, index in which)) * lanes
    rows, _, net, center = measure_centered(trial, coeff, kp, kd, cycles,
                                            record=True, record_lanes=last_lane)
    indexes = [index for _, index in which]
    for observed, archived in ((rows[indexes], selected['rows'][indexes]),
                               (net[:, indexes], selected['cycle_net_deg'][:, indexes]),
                               (center[:, indexes], selected['cycle_center_deg'][:, indexes])):
        np.testing.assert_allclose(observed, archived, rtol=0., atol=1e-6)
    base = indexes[0]
    np.testing.assert_allclose(rows[base, :, :len(TRACKING_FIELDS)], old_rows, rtol=0., atol=1e-6)
    np.testing.assert_allclose(net[:, base], old_net, rtol=0., atol=1e-6)

    summary, per_cycle = [], []
    for label, index in which:
        window = slice(index * lanes, (index + 1) * lanes)
        streams = {key: np.asarray(value)[:, window] for key, value in trial.recording.items()}
        np.savez_compressed(output / f'selection-{label}-trace.npz', state=trial.history[:, window],
                            heading=trial.h[window], entries=trial.entries, idle_ticks=[e['idle_tick'] for e in starts],
                            links=[link.name for link in trial.plant.robot.links],
                            half_goal_rad=tables(coeff[index:index+1])[0, :PERIOD//2], **streams)
        for lane, start in enumerate(starts):
            key = dict(reward=label, table_index=index, source_lane=start['source_lane'],
                       idle_tick=start['idle_tick'])
            row = rows[index, lane]
            done = int(row[0])
            angle = net[:done, index, lane]
            heading = center[:done, index, lane]
            signed_drift = np.cumsum(angle)
            world_lane = index*lanes + lane
            xy = trial.history[:done*PERIOD+1:PERIOD, world_lane, :2]
            dx, dy = (xy-xy[0]).T
            direction = trial.h[world_lane]
            side = dy*np.cos(direction) - dx*np.sin(direction)
            back = -dx*np.cos(direction) - dy*np.sin(direction)
            np.testing.assert_allclose(side[-1], row[11], rtol=0., atol=1e-6)
            summary.append(dict(
                **key, completed_cycles=done, first_net_deg=angle[0] if done else np.nan,
                max_abs_net_deg=max(abs(angle), default=np.nan),
                max_abs_cumulative_net_deg=max(abs(signed_drift), default=np.nan),
                mean_abs_cycle_center_deg=abs(heading).mean() if done else np.nan,
                max_abs_cycle_center_deg=max(abs(heading), default=np.nan),
                last5_signed_cycle_center_deg=heading[-5:].mean() if done >= 5 else np.nan,
                backward_speed_m_s=-row[1], backward_distance_m=back[-1],
                minimum_knee_m=row[12:16].min(),
                nonfoot_contact_samples=int(row[4]), front_swing_cycle_fraction=row[20],
                final_signed_lateral_m=row[11], passes_gait=bool(passes_gait(row, cycles)),
                passes_first_net=bool(done and abs(angle[0]) <= MAX_CYCLE_NET_DEG),
                passes_net_and_accumulated_yaw=bool(passes_yaw(row, cycles)),
                passes_cycle_center=bool(done == cycles and (abs(heading) <= CENTER_DEG).all()),
                passes_all=bool(passes_centered(row, cycles))))
            for k in range(done):
                per_cycle.append(dict(**key, cycle=k+1, net_deg=angle[k],
                                      boundary_yaw_from_launch_deg=signed_drift[k], mean_yaw_deg=heading[k],
                                      backward_distance_m=back[k+1], signed_lateral_m=side[k+1]))
    write_csv(output / 'selection-comparison.csv', summary)
    write_csv(output / 'selection-cycles.csv', per_cycle)
    print('verified selection rows and per-cycle net/mean yaw for', which,
          'and reference against previous 30-cycle PPO', old_idx, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'run', 'previous'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--diagnostic-index', type=int,
                        help='Replay an additional candidate into its own post-hoc comparison directory')
    args = parser.parse_args()
    compare(args.source, args.run, args.previous, args.diagnostic_index)
