import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from unittest.mock import patch

with patch.object(sys,'path',[str(Path(__file__).resolve().parents[3]/'research/analysis'),*sys.path]):
    from go2_stand_return import compare_stand


class StandReturnTests(unittest.TestCase):
    def setUp(self):
        yaw=.37
        feet=np.array([[.19,.18,-.28],[.19,-.18,-.28],[-.27,.18,-.28],[-.27,-.18,-.28]])
        self.ref=dict(feet=feet,body=np.array([0.,0.,.3]),joints=np.zeros(12),rpy=np.zeros(3))
        body=np.zeros((221,1,10));body[:,:,2]=.3
        rot=Rotation.from_euler('z',yaw)
        body[:,:,3:7]=rot.as_quat()[[3,0,1,2]]
        self.data=dict(body=body,feet=body[:,:,:3][:,:,None]+rot.apply(feet),joints=np.zeros((221,1,12)),
                       loads=np.full((221,1,4),20.),heading=[yaw],command_phase=[0],travel_sign=1.,
                       stand_owner=np.zeros((221,1),bool),aligning=np.zeros((221,1),bool))

    def result(self):
        rows=[dict(passed=True,target_m=0.)]
        compare_stand(self.data,self.ref,rows)
        return rows[0]

    def test_handoff_at_deadline_in_rotated_world(self):
        self.data['stand_owner'][120:]=True
        self.assertTrue(self.result()['stand_and_brake_pass'])
        self.data['stand_owner'][120]=False
        self.assertFalse(self.result()['stand_and_brake_pass'])

    def test_joint_excursion_during_final_hold(self):
        self.data['stand_owner'][120:]=True
        self.data['joints'][175,0,11]=np.deg2rad(3.1)
        self.assertEqual(self.result()['stand_s'],'')
