import json
import unittest

import numpy as np
import trimesh

from mix.demo.smooth_trajectory import DATA, HZ, Stroke, make_path, read_mesh, speed_reference
from mix.demo.ground_route import ground_xy


class TestSmoothPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = trimesh.creation.box(extents=(.3, .5, .7))
        cls.mesh.apply_translation([.8, .4, -.6])
        cls.ref = speed_reference()

    def test_sketch_ground_direction_and_pace(self):
        # Synthetic pen stroke, initially east-northeast, then nearly south.
        angles = np.radians(np.linspace(75., 170., 16))
        points = np.cumsum(np.column_stack((np.sin(angles), -np.cos(angles))), axis=0)
        ref=speed_reference('Board020')
        _,c,h,m=make_path(self.mesh,ref,distance=2.,shape='sketch',sketch_points=points,pace_window=(4.,5.))
        xy=c[:,[0,2]]-c[0,[0,2]]
        landmarks=(np.asarray(points)-points[0])*[1,-1]*m['sketch']['metres_per_pixel']
        d=np.diff(xy,axis=0)
        keep=np.linalg.norm(d,axis=1)>1e-5
        seg=d[keep]
        # Distance from each reference point to the sampled ground polyline.
        rel=landmarks[:,None,:]-xy[:-1][keep]
        t=np.clip((rel*seg).sum(-1)/(seg**2).sum(-1),0,1)
        self.assertLess(np.linalg.norm(rel-t[:,:,None]*seg,axis=-1).min(1).max(),.001)
        bearings=np.degrees(np.arctan2(seg[:,0],seg[:,1]))
        self.assertTrue(70<bearings[0]<85 and 165<bearings[-1]<180)
        self.assertTrue(4<=len(c)/HZ<=5 and m['sketch']['peak_lateral_mps2']<=.65)
        np.testing.assert_allclose([np.linalg.norm(seg,axis=1).sum(),h[0],h[-1]], [2,0,0],atol=.0005)

    def test_procedural_corner_exports_open_turn_and_tangent_exit(self):
        ref=speed_reference('Board020')
        paths=[]
        for side,sign in [('right',1),('left',-1)]:
            _,c,h,m=make_path(self.mesh,ref,distance=2.,shape='corner',entry_heading='east',
                              bend_start=.25,bend_span=.3,bend_angle=80.,turn=side,pace_window=(5.,5.))
            xy=c[:,[0,2]]-c[0,[0,2]]
            paths.append(xy)
            d=np.diff(xy,axis=0)
            size=np.linalg.norm(d,axis=1)
            moving=size>.0001
            angles=np.rad2deg(np.unwrap(np.arctan2(*d[moving].T)))
            self.assertTrue((sign*np.diff(angles)>-.04).all())
            np.testing.assert_allclose(angles[[0,-1]],[90.,90.+sign*80.],atol=.06)
            # Test the exported coordinates, not only generator metadata.
            tail=xy[np.r_[0.,size.cumsum()]>=1.101]
            tangent=np.deg2rad(90+sign*80.)
            np.testing.assert_allclose((tail-tail[0])@[np.cos(tangent),-np.sin(tangent)],0,atol=2e-7)
            self.assertTrue((d[:,0]>=-1e-7).all())
            self.assertLessEqual(m['corner']['peak_lateral_mps2'],.65)
            np.testing.assert_allclose([len(c),size.sum(),h[0],h[-1]],[75,2,0,0],atol=.001)
        np.testing.assert_allclose(paths[0]*[1,-1],paths[1],atol=2e-7)
        _,c,_,_=make_path(self.mesh,ref,shape='corner',heading='southeast',pace_window=(5.,5.))
        self.assertAlmostEqual(np.rad2deg(np.arctan2(*(c[-1]-c[0])[[0,2]])),135.,places=4)
        for opts in [dict(bend_start=.8,bend_span=.2),dict(bend_angle=180.),dict(entry_heading='east',heading='north')]:
            with self.assertRaises(ValueError):
                make_path(self.mesh,ref,shape='corner',**opts)

    def test_mixed_ground_routes(self):
        for shape in ('arc-line','line-arc'):
            for turn in ('left','right'):
                opts=dict(distance=2,shape=shape,turn=turn,curve_fraction=.65,planar_bow=.35,
                          heading='southeast',speed=.64,duration=6.)
                _,c,_,m=make_path(self.mesh,self.ref,**opts)
                xy=c[:,[0,2]]-c[0,[0,2]]
                self.assertAlmostEqual(np.degrees(np.arctan2(*xy[-1])),135,places=5)
                self.assertAlmostEqual(m['sampled_horizontal_length_m'],2,places=3)
                self.assertAlmostEqual(m['sampled_planar_bow_m'],.35,places=3)
                j=m['segments']['join_frame']
                straight=xy[j:] if shape=='arc-line' else xy[:j]
                along=straight[-1]-straight[0]
                norm=np.array([-along[1],along[0]])/np.linalg.norm(along)
                np.testing.assert_allclose((straight-straight[0])@norm,0,atol=2e-7)
                k=m['curvature_per_m']*(-1 if turn=='left' else 1)
                join=m['segments']['join_m']; eps=1e-4
                a=ground_xy(join+eps*np.arange(-2,3),2,135,shape,k,.65)
                velocity=np.diff(a,axis=0)/eps
                np.testing.assert_allclose(np.linalg.norm(velocity,axis=1),1,atol=1e-6)
                self.assertLess(abs(np.diff(velocity,axis=0)).max()/eps,1e-4)
                headings=np.unwrap(np.arctan2(*np.diff(xy,axis=0)[np.linalg.norm(np.diff(xy,axis=0),axis=1)>.002].T))
                self.assertGreater((headings[-1]-headings[0])*np.sign(k),1)
        with self.assertRaisesRegex(ValueError,'fraction'):
            make_path(self.mesh,self.ref,shape='arc-line',curve_fraction=1)

    def test_heading_and_distance_preserved_on_opposite_arcs(self):
        for turn in ['left', 'right']:
            pose, c, h, m = make_path(self.mesh, self.ref, distance=2, speed=.7, heading=37,
                                      shape='arc', curvature=.6, turn=turn, ground=-.31)
            d = c[-1] - c[0]
            self.assertAlmostEqual(np.degrees(np.arctan2(d[0], d[2])), 37., places=4)
            self.assertAlmostEqual(m['sampled_horizontal_length_m'], 2., places=3)
            self.assertAlmostEqual(np.linalg.norm(d), 2*np.sin(.6)/.6, places=5)
            self.assertGreaterEqual(h.min(), -1e-6)
            np.testing.assert_allclose(h[[0, -1]], 0., atol=1e-6)
            np.testing.assert_array_equal(pose[0], pose[3])
            np.testing.assert_array_equal(pose[-1], pose[-4])
            unit = d[[0, 2]] / np.linalg.norm(d[[0, 2]])
            cross = (c[:, 0]-c[0, 0])*unit[1] - (c[:, 2]-c[0, 2])*unit[0]
            self.assertGreater(cross.max() if turn == 'left' else -cross.min(), .2)

    def test_limited_speed_and_smooth_ramps(self):
        for args, limit in [
                (dict(distance=10, speed=99), self.ref['sustained_cap_mps']),
                (dict(distance=1.5, speed=99, shape='arc', curvature=2), np.sqrt(.65/2)),
                (dict(distance=.08, speed=.06, lift=.01, hold=0), .06)]:
            _, c, _, m = make_path(self.mesh, self.ref, **args)
            v = np.diff(c, axis=0)*HZ
            self.assertLessEqual(np.linalg.norm(v, axis=1).max(), limit + 1e-6)
            self.assertLessEqual(m['peak_acceleration_mps2'], 1.5)
            self.assertLess(np.linalg.norm(v[[0, -1]], axis=1).max(), .004)
        stroke = Stroke.design(4, .7, .95)
        dt = .001
        for t in (0, stroke.ramp, stroke.duration-stroke.ramp, stroke.duration):
            x = stroke.position(t+np.arange(-2, 3)*dt)
            vel = np.diff(x)/dt
            self.assertLess(np.ptp(vel), 1e-6)
            self.assertLess(np.max(np.abs(np.diff(vel)/dt)), .001)

    def test_invalid_arc_and_reference(self):
        with self.assertRaises(ValueError):
            make_path(self.mesh, self.ref, distance=4, shape='arc', curvature=1.)
        with self.assertRaises(ValueError):
            make_path(self.mesh, self.ref, speed=float('nan'))
        with self.assertRaises(ValueError):
            speed_reference('not_in_training')

    def test_planar_bow_independent_of_lift(self):
        opts=dict(distance=2, heading=35, speed=.7, shape='arc', turn='left', planar_bow=.22, duration=6)
        _, low, h0, _ = make_path(self.mesh,self.ref,lift=0,**opts)
        _, high, h1, _ = make_path(self.mesh,self.ref,lift=.35,**opts)
        np.testing.assert_allclose(low[:,[0,2]],high[:,[0,2]],atol=1e-7)
        self.assertAlmostEqual(h1.max()-h0.max(),.35,places=5)
        xy=high[:,[0,2]]-high[0,[0,2]]
        chord=xy[-1]/np.linalg.norm(xy[-1])
        self.assertAlmostEqual(np.max(abs(xy@[-chord[1],chord[0]])),.22,places=3)
        with self.assertRaisesRegex(ValueError,'at most'):
            make_path(self.mesh,self.ref,**dict(opts,planar_bow=.7))

    def test_recorded_pace_uses_training_motion_and_preserves_route(self):
        name = 'Board020'
        mesh = read_mesh(DATA/'mesh'/f'{name}.obj')
        ref = speed_reference(name)
        _, center, clearance, info = make_path(mesh, ref, distance=3.5, shape='arc', turn='left',
                                               curvature=.45, pace_window=(4., 5.), pace_profile='window')
        record = info['recorded_pace']
        records = json.loads((DATA/'conversion_manifest.json').read_text())['records']
        self.assertIn((name, record['sequence'], 'train'), {
            (row['object'], row['source_id'], row['split']) for row in records})
        with np.load(DATA/'sequences'/(record['sequence']+'.npz')) as z:
            sl = slice(record['start_frame'], record['end_frame_inclusive']+1)
            pose = z['obj_pose'][sl].astype(float)
            self.assertGreaterEqual(z['contact_valid'][sl].any((1, 2)).mean(), .85)
        source = pose[:, :3, :3] @ mesh.bounds.mean(0) + pose[:, :3, 3]
        raw_speed = np.linalg.norm(np.diff(source[:, [0, 2]], axis=0), axis=1)*HZ
        np.testing.assert_allclose(record['raw_horizontal_mps'], raw_speed)
        sampled = np.linalg.norm(np.diff(center[:, [0, 2]], axis=0), axis=1)*HZ
        self.assertAlmostEqual(sampled.sum()/HZ, 3.5, places=3)
        self.assertLess(abs(sampled.mean()/record['smooth_mean_mps']-1), .03)
        self.assertLessEqual(sampled.max(), ref['sustained_cap_mps'])
        self.assertTrue(4. <= len(center)/HZ <= 5.)
        np.testing.assert_allclose(clearance[[0,-1]], 0, atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'controls speed'):
            make_path(mesh, ref, duration=4., pace_window=(4., 5.))

    def test_timed_clip_moves_during_lift_and_landing(self):
        pose, c, h, m = make_path(self.mesh, self.ref, distance=3.5, duration=4.8, speed=1.4,
                                  shape='arc', curvature=.45, turn='left')
        self.assertEqual((len(pose), m['clip_duration_s']), (72,4.8))
        np.testing.assert_allclose(h[[0,-1]],0.,atol=1e-6)
        self.assertAlmostEqual(m['sampled_horizontal_length_m'],3.5,places=3)
        self.assertLess(m['peak_3d_mps'],1.4)
        self.assertLessEqual(m['peak_horizontal_mps'],np.sqrt(.65/.45))
        moving = np.linalg.norm(np.diff(c[:,[0,2]],axis=0),axis=1)>.02
        self.assertTrue((moving & (np.diff(h)>.005)).any())
        self.assertTrue((moving & (np.diff(h)<-.005)).any())
        with self.assertRaisesRegex(ValueError,'speed'):
            make_path(self.mesh,self.ref,distance=3.5,duration=1.,speed=.7)

    def test_phase_pace_changes_physical_pose_and_stays_within_measured_limits(self):
        from mix.demo.audit_recorded_phase_speeds import measure
        for name, length, window, options in [('Box023', .75, (4.06, 4.07), {}),
                                              ('Board020', 3.5, (5., 5.), dict(shape='arc', curvature=.45, turn='left'))]:
            ref = speed_reference(name)
            mesh = read_mesh(DATA/'mesh'/f'{name}.obj')
            pose, c, floor, spec = make_path(mesh, ref, distance=length, pace_window=window, **options)
            v = np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1)*HZ
            k = int(v.argmax())
            self.assertTrue((np.diff(v[:k+1]) >= -2e-5).all() and (np.diff(v[k:]) <= 2e-5).all())
            self.assertGreaterEqual((np.diff(v[:k+1]) > .01).sum(), 4)
            self.assertGreaterEqual((np.diff(v[k:]) < -.01).sum(), 4)
            self.assertTrue(window[0] <= len(pose)/HZ <= window[1])
            self.assertAlmostEqual(v.sum()/HZ, length, places=3)
            self.assertLess(np.abs(floor[[0,-1]]).max(), 1e-6)
            np.testing.assert_allclose(floor.max(), .45, atol=1e-5)
            m = measure(c, .1, .8)['mps']
            self.assertGreater(m[1], .95)
            self.assertTrue(np.all(np.asarray(m) <= spec['phase_pace']['train_phase_mean_max_mps']))
            self.assertLessEqual(np.lib.stride_tricks.sliding_window_view(v, HZ).min(1).max(),
                                 ref['sustained_cap_mps']+1e-5)
            v3 = np.linalg.norm(np.diff(c, axis=0), axis=1)*HZ
            self.assertLessEqual(v3.max(), ref['peak_3d_mps'])
            with self.assertRaisesRegex(ValueError, 'No smooth'):
                make_path(mesh, ref, distance=length, pace_window=(.4, .6), **options)

    def test_long_line_fits_five_seconds_without_sustained_overspeed(self):
        name = 'Box023'
        ref = speed_reference(name)
        _, c, h, _ = make_path(read_mesh(DATA/'mesh'/f'{name}.obj'), ref, distance=3.5, heading=35,
                               pace_window=(5., 5.))
        delta = np.diff(c[:, [0, 2]], axis=0)
        heading = np.radians(35)
        np.testing.assert_allclose(delta @ [np.cos(heading), -np.sin(heading)], 0, atol=3e-7)
        v = delta @ [np.sin(heading), np.cos(heading)]*HZ
        k = v.argmax()
        self.assertTrue((np.diff(v[:k+1]) >= -1e-5).all() and (np.diff(v[k:]) <= 1e-5).all())
        self.assertLessEqual(np.lib.stride_tricks.sliding_window_view(v, HZ).min(1).max(),
                             ref['sustained_cap_mps']+1e-5)
        np.testing.assert_allclose([len(c)/HZ, v.sum()/HZ, h.max(), v[0], v[-1]], [5., 3.5, .45, 0., 0.],
                                   atol=1e-5)


if __name__ == '__main__':
    unittest.main()
