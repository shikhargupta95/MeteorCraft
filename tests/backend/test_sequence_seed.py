"""Capture-pattern inference must be bounded and reject contradicted/irregular input."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from meteor_align import sequence_seed
from meteor_align.sequence_seed import hypotheses,RATE
from meteor_align.catalog_solver import vectors

def record(i,step=23.):
    matrix=Rotation.from_rotvec(np.deg2rad([0,step*i,0])).as_matrix()
    matrix=matrix@Rotation.from_rotvec([0,0,-RATE*20*i]).as_matrix()
    return {'payload':{'frame_pose':{'icrs_to_camera':matrix.tolist()}}}

class SequenceSeedTest(unittest.TestCase):
    def test_sequence_guards(self):
        items=[{'id':str(i)} for i in range(20)]
        meta={i:{'time_seconds':10000+20*i} for i in range(20)}
        known={i:record(i) for i in [4,5,6]}
        guesses=hypotheses(items,known,meta,2)
        self.assertEqual(len(guesses),1)
        np.testing.assert_allclose(guesses[0][2],record(2)['payload']['frame_pose']['icrs_to_camera'],atol=1e-8)
        self.assertFalse(hypotheses(items,{4:known[4],5:known[5]},meta,2))
        self.assertFalse(hypotheses(items,known,meta,19))
        bad=dict(known);bad[6]=record(6,30)
        self.assertFalse(hypotheses(items,bad,meta,2))
        bad=dict(known);bad[3]=record(3,30)
        self.assertFalse(hypotheses(items,bad,meta,2))
        missing={**meta,2:{'time_seconds':None}}
        self.assertFalse(hypotheses(items,known,missing,2))
        backwards={**meta,5:{'time_seconds':meta[4]['time_seconds']-1}}
        self.assertFalse(hypotheses(items,known,backwards,2))

class SequenceRefineTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(4)
        directions=np.column_stack((rng.uniform(-.35,.35,(400,2)),np.ones(400)))
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        self.radec=np.column_stack((np.degrees(np.arctan2(directions[:,1],directions[:,0]))%360,
                                    np.degrees(np.arcsin(directions[:,2]))))
        project=lambda rays:rays[:,:2]/rays[:,2:]*1400+[500,400]
        self.true=project(vectors(self.radec))
        profile=type('P',(),dict(camera_ray_to_pixel_points=staticmethod(project)))
        self.model=type('M',(),dict(camera_calibration_profile=profile))
        self.solver=type('S',(),dict(sky_mask=None,catalog_vectors=vectors(self.radec),
                                     catalog=np.column_stack((np.arange(400),self.radec)),
                                     check_cancel=lambda self:None))()

    def refine(self,points):
        with patch.object(sequence_seed,'read_image',return_value=np.zeros((800,1000,3))), \
             patch.object(sequence_seed,'processed_star_points',return_value=points), \
             patch.object(sequence_seed,'bound_model',return_value=self.model):
            return sequence_seed.refine(self.solver,'frame',np.eye(3),{},'reference')

    def test_translation_vote_turns_a_drifted_guess_into_a_catalogue_homography(self):
        shift=np.array([37.,-22.])
        inside=np.all((self.true>0)&(self.true<[1000,800]),axis=1)
        points=self.true[inside]+shift
        center,matrix=self.refine(points)
        self.assertAlmostEqual(center[1],90)
        from meteor_align.catalog_solver import plane
        xy=np.c_[plane(self.radec[inside],center),np.ones(inside.sum())]@matrix.T
        np.testing.assert_allclose(xy[:,:2]/xy[:,2:],points,atol=.5)

    def test_weak_evidence_is_refused(self):
        with self.assertRaisesRegex(ValueError,'可用星点'):
            self.refine(self.true[:10])
        with self.assertRaisesRegex(ValueError,'可靠星表对应'):
            self.refine(np.random.default_rng(9).uniform(0,800,(80,2)))
        self.solver.catalog_vectors=-self.solver.catalog_vectors
        with self.assertRaisesRegex(ValueError,'星表点不足'):
            self.refine(self.true)


if __name__=='__main__':
    unittest.main()
