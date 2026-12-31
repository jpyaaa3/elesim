"""Evaluate the two left-trained brake banks with unchanged four-direction departures."""
import argparse
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy


class AugmentedCatch(imp.CatchImpulse):
    def __init__(self, original, augmented, n):
        def curves(bank):
            return np.concatenate((bank['coefficients'],bank['geometry'][:,:,None]),axis=2)
        primary=curves(original)
        super().__init__(np.zeros((n,*primary.shape[-3:])),(original['centers'],primary),
                         original['support_radius'])
        self.centers=augmented['centers']
        self.curves=curves(augmented)
        self.auxiliary_distance=np.full(n,np.nan)

    def observe(self,time,q,dq,load,goal):
        super().observe(time,q,dq,load,goal)
        for i in np.flatnonzero(time==0.):
            direction=int(goal[i,0]<0.)
            row=self.nearest_center[i]
            if self.nearest_distance[i]<=self.support_radius[row,direction]:
                continue
            gap=np.linalg.norm(self.centers[:,direction]-self.onset[i],axis=1)
            nearest=gap.argmin()
            self.auxiliary_distance[i]=gap[nearest]
            self.coefficients[i]=self.curves[nearest,direction]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','augmentation','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--video-start',type=int,default=5)
    parser.add_argument('--encoder')
    args=parser.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as original,np.load(args.augmentation) as augmented:
        pulse=AugmentedCatch(original,augmented,4*len(imp.STARTS))
    replay(args.actor,args.out,imp.STARTS,args.encoder,
           BrakeStudy(args.reference,True,load_brake=True,impulse=pulse),args.video_start)
    np.savetxt(args.out/'onset-distances.csv',np.c_[pulse.nearest_distance,pulse.auxiliary_distance],
               delimiter=',',header='original_distance,augmented_distance',comments='')


if __name__=='__main__':
    main()
