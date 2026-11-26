"""Depth-only selection of one operator-aimed object on the flat Sim floor."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .contracts import InstanceMask


class FlatFloorForeground:
    api_version, stage, version = 1, 'segmenter', 'flat-floor-foreground-v1'

    def __init__(self, *, options, assets):
        if options or assets:
            raise ValueError('flat-floor foreground takes no parameters')
        self.reference = np.empty((0, 3))

    def segment(self, measurement, task):
        raise RuntimeError('flat-floor foreground requires a world camera pose')

    def segment_with_pose(self, measurement, pose, task):
        if pose.frame_id != 'world':
            raise ValueError('flat-floor foreground requires the Sim world frame')
        sensor = measurement.sensor
        intr = sensor.intrinsics
        depth = sensor.depth_raw.astype(float)*sensor.depth_scale
        v,u = np.indices(depth.shape, sparse=True)
        x=(u-intr.cx)/intr.fx
        y=(v-intr.cy)/intr.fy
        transform=pose.world_from_camera
        height=depth*(transform[2,0]*x+transform[2,1]*y+transform[2,2])+transform[2,3]
        valid=np.isfinite(depth)&(depth>=.16)&(depth<=5.)&(height>.015)
        count,labels,stats,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8), connectivity=4)
        tree=cKDTree(self.reference) if len(self.reference) else None
        candidates=[]
        for index in range(1,count):
            left,top,width,height,area=stats[index]
            if area<60:
                continue
            rows,cols=np.nonzero(labels[top:top+height,left:left+width]==index)
            rows,cols=rows+top,cols+left
            if tree is None:
                # The operator seeds the object by aiming the camera.
                distance=np.min(np.hypot(x[0,cols],y[rows,0]))
                if distance<=.16:
                    candidates.append((float(distance),index))
            else:
                sample=np.linspace(0,len(rows)-1,min(512,len(rows)),dtype=int)
                r,c=rows[sample],cols[sample]
                camera=np.column_stack((x[0,c],y[r,0],np.ones(len(r))))*depth[r,c,None]
                world=camera@transform[:3,:3].T+transform[:3,3]
                matches=int(np.count_nonzero(tree.query(world)[0]<=.045))
                if matches>=max(3,.04*len(world)):
                    candidates.append((-matches,index))
        if not candidates:
            return ()
        _,index=min(candidates)
        return (InstanceMask(task.target_id,'object',labels==index,1.),)

    def remember(self, points):
        combined=np.concatenate((self.reference,points))
        self.reference=combined[np.linspace(0,len(combined)-1,min(2048,len(combined)),dtype=int)]
