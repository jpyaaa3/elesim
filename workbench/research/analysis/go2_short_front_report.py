"""Summarise matched double-landing brake trials using measured contact quantities."""
import argparse
import csv
from pathlib import Path
import statistics


def paired_summary(directories):
    before=[];after=[]
    for directory in directories:
        with (directory/'scores.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        old=[r for r in rows if r['candidate']=='0']
        new=[r for r in rows if r['candidate']=='1']
        def start(row):
            return row['source'],row['idle_tick'],row.get('idle_offset_seconds','0')
        if not old or list(map(start,old))!=list(map(start,new)):
            raise ValueError('Unmatched start conditions')
        before.extend(old);after.extend(new)
    return before,after


def summarize(rows):
    def values(key):
        return [float(row[key]) for row in rows]
    hold=[bool(row['hold_s']) for row in rows]
    distance=[held and max(abs(float(row['stop_error_m'])),abs(float(row['error_m'])))<=.05
              for row,held in zip(rows,hold)]
    slip=[x<=.01 for x in values('slip_m')]
    knee=[x>=.15 for x in values('min_knee_m')]
    return dict(starts=len(rows),distance_pass=sum(distance),hold_pass=sum(hold),slip_pass=sum(slip),
                knee_pass=sum(knee),joint_pass=sum(all(t) for t in zip(distance,hold,slip,knee)),
                peak_foot_cm=100*statistics.median(values('front_peak_m')),
                touchdown_foot_cm=100*statistics.median(values('front_at_second_m')),
                final_foot_cm=100*statistics.median(values('front_at_hold_m')),
                first_braking_Ns=statistics.median(values('first_pair_braking_ns')),
                minimum_knee_cm=100*min(values('min_knee_m')),
                worst_slip_mm=1000*max(values('slip_m')),
                max_cycle_yaw_deg=max(values('net_deg')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path);cli.add_argument('banks',nargs='+',type=Path)
    cli.add_argument('--after-banks',nargs='+',type=Path,
                     help='Independent single-policy replays in the same start order')
    args=cli.parse_args()
    before,after=paired_summary(args.banks)
    if args.after_banks:
        after=[]
        for bank in args.after_banks:
            with (bank/'scores.csv').open() as stream:
                after.extend(csv.DictReader(stream))
        def start(row):
            return row['source'],row['idle_tick'],row.get('idle_offset_seconds','0')
        if list(map(start,before))!=list(map(start,after)):
            raise ValueError('Different starts between recorded and independent runs')
    with args.out.open('w',newline='') as fp:
        records=[{'controller':label,**summarize(data)} for label,data in [('before',before),('after',after)]]
        writer=csv.DictWriter(fp,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
        for record in records:print(record)
