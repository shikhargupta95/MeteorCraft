"""Candidate recovery must never bypass held-out geometry or stellar validation."""
import copy
import unittest
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from meteor_align import terrain_seed as t

def check_fallback(case,reject):
    model={'payload':{'camera_calibration_profile':{'intrinsics':{'scale_x_px':500.,'principal_point_x_px':300.,'principal_point_y_px':200.}}}}
    p={'sources':[dict(id='anchor',path='a',content_role='mixed',astrometry=model),dict(id='unknown',path='b',content_role='mixed')]}
    before=copy.deepcopy(p);saved={};seen=[]
    def feature(path,mask,**kw):return (path,kw.get('denoise',False))
    def pairs(a,b,**kw):
        if not a[1]:raise ValueError('no standard match')
        return {'check_a':np.zeros((6,2)),'check_b':np.zeros((6,2))}
    def rotation(*a):
        seen.append('rotation')
        if reject:raise ValueError('held-out rejection')
        return np.eye(3),{'p95_deg':.01}
    def ground(project,graph,output):
        case.assertEqual(len(graph['edges']),1)
        case.assertEqual(graph['edges'][0]['method'],'denoised')
        return dict(anchor_id='anchor',poses={},intrinsics=[500,300,200])
    with ExitStack() as stack:
        for name,value in dict(search_rotation=lambda *a: (_ for _ in ()).throw(ValueError('no coarse candidate')),model_current=lambda m,p:bool(m),segment_probability=lambda p:np.zeros((8,8)),image_features=feature,pair_matches=pairs,rotation_edge=rotation,solve_ground=ground,frame_metadata=lambda p:{'time_seconds':100},save_project=lambda p,d:saved.update({p.name:d})).items():
            stack.enter_context(patch.object(t,name,value))
        case.assertEqual(t.terrain_states(p,'unused',lambda s:None,lambda:False),{})
    case.assertEqual(p,before)  # Generating candidates cannot publish or mutate astrometry.
    case.assertTrue(seen)
    case.assertEqual(bool(saved.get('terrain-graph.json')),not reject)
    case.assertEqual('unknown' in saved['terrain-candidates.json']['unconnected'],reject)

class TerrainSeedTest(unittest.TestCase):
    def test_verified_edge_connects_without_mutating_the_project(self):
        check_fallback(self,False)

    def test_held_out_rejection_leaves_the_frame_unconnected(self):
        check_fallback(self,True)

    def test_connectivity(self):
        self.assertEqual(t.connected_to({0},[dict(source=2,target=1),dict(source=1,target=0),dict(source=3,target=4)]),{0,1,2})

    def test_algorithm_identity(self):
        from meteor_align.flow_state import identity
        project={'sources':[]}
        before=identity(project)
        with patch.object(t,'VERSION','future-terrain-version'):
            self.assertNotEqual(identity(project),before)
        self.assertEqual(identity(project),before)

    def test_search_guard(self):
        grid=np.array([(x,y) for x in range(60,550,90) for y in range(40,360,60)],float)
        pair=dict(train_a=grid,train_b=grid.copy(),check_a=grid[:8],check_b=grid[:8].copy())
        r,score=t.search_rotation(pair,[500,300,200])
        np.testing.assert_allclose(r,np.eye(3),atol=1e-8)
        self.assertLess(score,.001)
        pair['check_b']+=80
        with self.assertRaises(ValueError):
            t.search_rotation(pair,[500,300,200])


class TerrainPoseTest(unittest.TestCase):
    def test_solved_ground_and_search_hypotheses_become_star_search_states(self):
        model={'payload':{'camera_calibration_profile':{'intrinsics':{'scale_x_px':500.,'principal_point_x_px':300.,'principal_point_y_px':200.}},
                          'frame_pose':{'icrs_to_camera':np.eye(3).tolist()}}}
        items=[dict(id='anchor',path='a',content_role='mixed',astrometry=model),dict(id='posed',path='b',content_role='mixed'),
               dict(id='searched',path='c',content_role='mixed'),dict(id='land',path='d',content_role='ground'),
               dict(id='off',path='e',content_role='mixed',enabled=False)]
        times=dict(a=100,b=130,c=160,d=None)
        pair=dict(check_a=np.zeros((6,2)),check_b=np.zeros((6,2)))
        def pairs(a,b,**kw):
            if 'd' in (a,b):raise ValueError('terrain only')
            return dict(pair,names={a,b})
        def rotation(p,intr):
            if 'c' in p['names']:raise ValueError('held out')
            return np.eye(3),{}
        ground=dict(anchor_id='anchor',poses=dict(anchor=np.eye(3).tolist(),posed=np.eye(3).tolist(),land=np.eye(3).tolist()),intrinsics=[500,300,200])
        def features(path,mask,**kw):
            if kw and path=='d':raise ValueError('no features')
            return path
        with ExitStack() as stack:
            for name,value in dict(model_current=lambda m,p:bool(m),segment_probability=lambda p:np.zeros((8,8)),image_features=features,
                                   pair_matches=pairs,rotation_edge=rotation,solve_ground=lambda *a:ground,
                                   search_rotation=lambda p,i:(np.eye(3),.5),frame_metadata=lambda p:{'time_seconds':times[p]},
                                   save_project=lambda p,d:None).items():
                stack.enter_context(patch.object(t,name,value))
            states=t.terrain_states({'sources':items},'unused',lambda s:None,lambda:False)
            with self.assertRaises(InterruptedError):
                t.terrain_states({'sources':items},'unused',lambda s:None,lambda:True)
            self.assertEqual(t.terrain_states({'sources':items[:1]},'unused',lambda s:None,lambda:False),{})
        self.assertEqual(sorted(states),['anchor','posed','searched'])
        center,matrix=states['anchor']
        self.assertAlmostEqual(center[1],90)
        self.assertEqual(matrix.shape,(3,3))
        # Thirty seconds later the sky has turned; the two states must differ.
        self.assertFalse(np.allclose(matrix,states['posed'][1]))


if __name__=='__main__':
    unittest.main()
